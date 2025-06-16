from pettingzoo.utils import AECEnv
from RMSEnvironment.components.Machine import Machine
from RMSEnvironment.components.Job import Job
from RMSEnvironment.components.deviceLayer import DeviceLayer
from RMSEnvironment.components.jobBuffers import JobBuffers
from RMSEnvironment.components.RMS import RMS
from .Utils import MachineStatus
from itertools import cycle
from collections import defaultdict

import matplotlib.pyplot as plt
import os
import numpy as np
import random
from  gymnasium.spaces import Box, Discrete, Dict  
import numpy as np
import pandas as pd
import logging

# Configure logging to write to a file
logging.basicConfig(
    filename='step_function_log.txt',  # Name of the log file
    filemode='w',                      # Write mode, 'w' overwrites each time; use 'a' to append
    format='%(message)s',              # Message format
    level=logging.INFO                  # Log level (use INFO to capture all logging.infos)
)

def env(**kwargs):
    env = RMSEnv(**kwargs)
    # env = padding_wrappers.pad_action_space_v0(env)
    # env = padding_wrappers.pad_observations_v0(env)
    return env


class RMSEnv(AECEnv):
    """
    A RMS multi-agent environment inheriting from AECEnv.
    percentage : float
        The fraction of MAX_TIME_HORIZON to be covered by breakdowns (e.g., 0.25 for 25%).
    nprc : int
        Minimum number of jobs that must be processed before reconfiguration.
    nrm : int
        Expected number of reconfigurations per mode.
    factor : float
        Safety factor to multiply the total time (e.g., 1.2 for 20% buffer).
    """

    metadata = {'render.modes': ['human'],
                 "name": "RMS_env",
                 "is_parallelizable": False,
                 }

    def __init__(self, instances_data_path: str, setupTime: int,  job_list_path: str, breakdown_on: bool, delay_percentage: int, delta_percentage: int, fraction: int,  csv_file_name_of_final_system_time: str = None):
        super().__init__()
        self.nprc =3
        self.nrm = 3
        self.factor = 1.5
        self.beta_breakdown = 1
        self.delay_percentage = delay_percentage 
        self.delta_percentage = delta_percentage
        self.fraction = fraction
        self.alpha_breakdown = 1
        self.DELTA_FOR_BREAKDOWN = 600
        self.breakdown_on = breakdown_on
        self.total_tardiness_cost = 0
        self.list_of_SCD_rewards = []
        self.list_of_RCF_rewards = []
        self.modes_selected = []
        self.accumulated_RCF_reward = 0
        self.accumulated_SCD_reward = 0
        self.instances_data_path = instances_data_path
        self.setupTime = setupTime
        self.reconfigure = True
        self.job_list_path = job_list_path
        self.instances_data = pd.read_csv(instances_data_path)
        self.executed_instances = 0 
        self.system_time = 0
        self.current_mode = 0
        self.jobs_processed_in_current_mode = 0
        self.final_system_time_df = pd.read_csv(csv_file_name_of_final_system_time)
        # List of agents
        self.possible_agents = ['RCF', 'SCD']
        self.agents = self.possible_agents[:]  # Active agents at the start of the episode
        self._obs_space_in_preferred_format = True
        self.percentage_breakdowns = 0

        self.observation_spaces = {
            'RCF': Dict(
                {
                "observation": Box(low=0.0, high=1.0, shape=(20,), dtype=np.float64),
                "action_mask": Box(low=0, high=1, shape=(4,), dtype=np.int8)  # Action mask for RCF with 4 possible actions
                }),
            'SCD':  Dict(
                {
                "observation":Box(low=0.0, high=1.0, shape=(31,), dtype=np.float64),
                "action_mask": Box(low=0, high=1, shape=(8,), dtype=np.int8)  # Action mask for SCD with 8 possible actions

                })

        }
        self._action_space_in_preferred_format = True
        self.action_spaces = {
            'RCF': Discrete(4),
            'SCD': Discrete(8)
        }

    def reset(self, seed=None, options=None):
        """
        Resets the environment to an initial state and resets variables for all agents.
        """
        if (self.executed_instances == len(self.instances_data)):
            self.executed_instances = 0
        self.first_step = True
        instance_features = self.instances_data.iloc[self.executed_instances]
        self.instance_id = instance_features["instance_id"]
        # self.final_system_time = 
        self.final_system_time = self.final_system_time_df[self.final_system_time_df["instance_id"] == self.instance_id]["final_system_time"].values[0]
        self.list_jobs_processed_idx = []
        self.half_time = 0
        self.modes_selected = []
        self.number_of_jobs_before_breakdown = []

        number_of_machines = instance_features["m"]
        number_of_modes = instance_features["X"]
        number_of_jobs = instance_features["n"]
        self.lambda_arrival_rate = instance_features["arrival_rate"]
        self.nb_f = instance_features['nb_f']
        self.nb_e = instance_features['nb_e']

        if instance_features['nb_f'] != '-':
            self.unavailability_type = 'nb_f'
            self.unavailability_value = int(instance_features['nb_f'])
        else:
            self.unavailability_type = 'nb_e'
            self.unavailability_value = int(instance_features['nb_e'])

        self.executed_instances = self.executed_instances + 1
        self.total_tardiness_cost = 0
        self.completed_jobs = 0
        self.number_of_machines = number_of_machines
        self.number_of_modes = number_of_modes
        self.number_of_jobs = number_of_jobs
        self.jobs_processed_for_each_mode = {mode: [] for mode in range(self.number_of_modes)}
        device_layer = DeviceLayer(machines=[Machine(i, MachineStatus.IDLE, 0, 60) for i in range(self.number_of_machines)])
        job_buffers = JobBuffers(job_buffers=[[] for _ in range(self.number_of_modes)])
        self.RMS = RMS(job_buffers=job_buffers, device_layer=device_layer)
        self.RMS.work_in_progress_jobs = []
        self.RMS.finished_jobs = []
        self.jobs_dataframe = pd.read_csv(self.job_list_path)[instance_features['start']:instance_features['end']]
        self.jobs_dataframe["arrived"] = 0
        self.system_time = 0
        self.reconfigure = True
        self.number_of_changing_mode = 0
        

        # Generate breakdown events based on a specified percentage

        if self.breakdown_on:
            # 1) On définit des triggers
            if self.unavailability_type == 'nb_f':
                self.breakdown_events = self.panne_par_mode_600(self.number_of_modes, self.final_system_time/2, delay_percentage=10, delta=5, fraction=20, seed=None, n_breakdowns_per_mode=self.unavailability_value)
            elif self.unavailability_type == 'nb_e':
                self.breakdown_events = self.panne_par_mode_600(self.number_of_modes, self.final_system_time, delay_percentage=5, delta=5, fraction=2, seed=None, n_breakdowns_per_mode=self.unavailability_value)
        else:
            self.breakdown_events = []

        # 2) On génère les breakdown events

        self.current_mode = 0
        self.jobs_processed_in_current_mode = 0


        new_jobs = self.jobs_dataframe[(self.jobs_dataframe['arrival time'] <= self.system_time) & (self.jobs_dataframe['arrived'] == 0)]
        # Update the 'arrived' column where the condition is met
        self.jobs_dataframe.loc[(self.jobs_dataframe['arrival time'] <= self.system_time) & (self.jobs_dataframe['arrived'] == 0), 'arrived'] = 1
        # Iterate through new_jobs using iterrows()
        for index, row in new_jobs.iterrows():
            self.RMS.job_buffers.job_buffers[int(row["X"])].append(Job(id=float(row["j"]), arrivingTime=float(row['arrival time']), 
                                                                    dueDate=float(row['due date']),unitTardinessPenalty=float(row['unit tardiness penalty']),
                                                                    mode=int(row['X']), operationTimes=[float(row[f'tij_M{i+1}']) for i in range(self.number_of_machines)],
                                                                    completion_times= [None for _ in range(self.number_of_machines)]))


        self.agents = self.possible_agents[:]  # Reset agents to their original state
        self.rewards = {agent: 0.0 for agent in self.possible_agents}
        self._cumulative_rewards = {agent: 0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.possible_agents}
        self.truncations = {agent: False for agent in self.possible_agents}
        self.infos = {agent: {} for agent in self.possible_agents}
        self.agent_selection = 'RCF'  # Start with reconfiguration
        

    def observe(self, agent):
        """
        Returns the observation for the given agent.
        """
        time_to_breakdown_list = self.get_time_to_next_breakdown()
        observation = np.clip(self.RMS.get_observation(agent, self.system_time, self.current_mode, time_to_breakdown_list), 0, 1)
        # Retrieve the action mask for the current agent
        action_mask = self.get_action_mask(agent)


        # Return both the observation and the action mask
        return {"observation": observation, "action_mask": action_mask}
    
    def get_action_mask(self, agent):
        # Initialize action mask with all values set to 1 (allowed by default)
        if agent == 'RCF':
            action_mask = np.ones(4, dtype=np.int8)  # RCF has 4 possible actions (strategies)

        elif agent == 'SCD':
            action_mask = np.ones(8, dtype=np.int8)  # SCD has 8 possible actions
        else:
            raise ValueError(f"Unknown agent: {agent}")
        return action_mask
    
    def step(self, action):
        """
        Takes an action for the currently selected agent and applies environment dynamics.
        """
        agent = self.agent_selection
        # self.infos[agent] = agent
        if (
            self.terminations[agent]
            or self.truncations[agent]
        ):
            # handles stepping an agent which is already dead
            # accepts a None action for the one agent, and moves the agent_selection to
            # the next dead agent,  or if there are no more dead agents, to the next live agent
            self._was_dead_step(action)
            return
        
        # the agen which stepped last had its _cumulative_rewards accounted for
        # (because it was returned by last()), so the _cumulative_rewards for this
        # agent should start again at 0
        self._cumulative_rewards[agent] = 0

        # Perform the action and update the environment state based on it

        # fisrt the system should start by configure the machine on a mode
        if self.first_step:
            # Initialize an empty list to store buffer indices affected by breakdowns
            buffer_off_index_list = []

            # # Iterate through the list of breakdown events
            # for start_time, end_time, buffer_index in self.breakdown_events:

            #     # Check if the system time falls within the breakdown period
            #     if start_time <= self.system_time <= end_time:
            #         # Add the buffer index to the list
            #         buffer_off_index_list.append(buffer_index)
          
            for buffer_idx in range(len(self.RMS.job_buffers.job_buffers)):
                if len(self.RMS.job_buffers.job_buffers[buffer_idx]) == 0:
                    buffer_off_index_list.append(buffer_idx)

            # generate the configuration based on the action (strategy)
            generated_configutration = self.RMS.generate_reconfiguration(action, self.system_time,  list(set(buffer_off_index_list)))
            self.modes_selected.append((generated_configutration, self.system_time))
            # change the configuration of all machines to the selected configuration
            for i in range(len(self.RMS.device_layer.machines)):
                self.RMS.device_layer.machines[i].currentMode = generated_configutration
            
            # change the current configuration of the system to the selected configuration
            self.current_mode = generated_configutration
            self.first_step = False

            # push the system time to the setup time, because the system takes setup time to change the configuration 
            self.system_time = self.setupTime

            # compute the reward of the reconfiguration agent  
            reconfiguration_agent_reward = 0
            self.list_of_RCF_rewards.append(reconfiguration_agent_reward)
            self.accumulated_RCF_reward = self.accumulated_RCF_reward  + reconfiguration_agent_reward
            logging.info(f"Reconfiguration agent reward: {reconfiguration_agent_reward}")
            # affect the reward to the list of the agents rewards
            self.rewards[agent] = reconfiguration_agent_reward

        # if the selected agent is the SCD
        elif agent =='SCD':

            # save the start scheduling time in order to used it in the reward computation
            start_scheduling_time = self.system_time
            # select the job to be processed based on the action taken(strategy)
            generated_scheduling_id = self.RMS.generate_scheduling(action, self.current_mode, self.system_time)
            self.list_jobs_processed_idx.append(self.RMS.job_buffers.job_buffers[self.current_mode][generated_scheduling_id].id)

            # save the scheduling time for each job processed in the current mode
            self.jobs_processed_for_each_mode[self.current_mode].append((self.RMS.job_buffers.job_buffers[self.current_mode][generated_scheduling_id].id, self.system_time))
            # compute the completion times across all machines of the selected job
            completion_times = self.RMS.compute_completion_times(self.RMS.job_buffers.job_buffers[self.current_mode][generated_scheduling_id], self.system_time)
            
            unitTardinessPenalty = self.RMS.job_buffers.job_buffers[self.current_mode][generated_scheduling_id].unitTardinessPenalty
            dueDate = self.RMS.job_buffers.job_buffers[self.current_mode][generated_scheduling_id].dueDate
            self.total_tardiness_cost = self.total_tardiness_cost + (unitTardinessPenalty*max(0, (completion_times[-1] - dueDate))/1000)
            # change the available time of all machines to the completion time of the selected job
            for i in range(len(self.RMS.device_layer.machines)):
                self.RMS.device_layer.machines[i].available_time = completion_times[i]
                      
            # Affect the completion time of this job to its attribute completion_times
            self.RMS.job_buffers.job_buffers[self.current_mode][generated_scheduling_id].completion_times = completion_times

            # add the selected job to jobs working in progress 
            self.RMS.work_in_progress_jobs.append(self.RMS.job_buffers.job_buffers[self.current_mode][generated_scheduling_id])
            # remove the selected job from its buffer
            self.RMS.job_buffers.job_buffers[self.current_mode].pop(generated_scheduling_id)

            # push forward the system time to the completion time of the selected job on the machine 1 (C0)
            self.system_time = completion_times[0]
            # save the end scheduling time in order to used it in the reward computation
            end_scheduling_time = self.system_time
            # compute reward of the scheduling agent
            scheduling_agent_reward = self.compute_scheduling_agent_reward(start_scheduling_time, end_scheduling_time)
            self.list_of_SCD_rewards.append(scheduling_agent_reward)
            self.accumulated_SCD_reward = self.accumulated_SCD_reward  + scheduling_agent_reward
            # affect the reward to the list of the agents rewards
            self.rewards[agent] = scheduling_agent_reward


            # increment the jobs on processing mode in the current configuration
            self.jobs_processed_in_current_mode = self.jobs_processed_in_current_mode + 1
            self.completed_jobs = self.completed_jobs + 1
            
            # update the WIP by removing jobs whose completion time of last machine less than the system time, and move them to the finished jobs
            # Step 1: Collect the jobs that need to be moved
            jobs_to_move = []
            for job in self.RMS.work_in_progress_jobs:
                if job.completion_times[-1] <= self.system_time:
                    jobs_to_move.append(job)
                    
            # Step 2: Remove those jobs from work_in_progress_jobs and add to finished_jobs
            for job in jobs_to_move:
                self.RMS.work_in_progress_jobs.remove(job)
                self.RMS.finished_jobs.append(job)
            # selected the new arrived jobs
            new_jobs = self.jobs_dataframe[(self.jobs_dataframe['arrival time'] <= self.system_time) & (self.jobs_dataframe['arrived'] == 0)]

            # Update the 'arrived' column where the condition is met
            self.jobs_dataframe.loc[(self.jobs_dataframe['arrival time'] <= self.system_time) & (self.jobs_dataframe['arrived'] == 0), 'arrived'] = 1

            # Iterate through new_jobs using iterrows()
            for index, row in new_jobs.iterrows():
                # add new job to its corresponding buffer
                self.RMS.job_buffers.job_buffers[int(row["X"])].append(Job(id=float(row["j"]), arrivingTime=float(row['arrival time']), 
                                                                    dueDate=float(row['due date']),unitTardinessPenalty=float(row['unit tardiness penalty']),
                                                                    mode=int(row['X']), operationTimes=[float(row[f'tij_M{i+1}']) for i in range(self.number_of_machines)],
                                                                    completion_times= [None for _ in range(self.number_of_machines)]))
        # if the selected agent is the RCF
        elif agent =='RCF':
            self.number_of_changing_mode = self.number_of_changing_mode + 1

            self.jobs_processed_in_current_mode = 0

            # save the start configuration time in order to used it in the reward computation
            start_reconfiguration_time = self.system_time
            

            # push the system time forward to the maximum completion time of all jobs in progress.
            self.system_time = max([job.completion_times[-1] for job in self.RMS.work_in_progress_jobs])

            # push the system time to the setup time, because the system takes setup time to change the configuration 
            self.system_time = self.system_time + self.setupTime
 
            
            # Initialize an empty list to store buffer indices affected by breakdowns
            buffers_blocked_index_list, buffers_empty_index_list = [], []
            if self.breakdown_on:
                # Iterate through the list of breakdown events
                for i, (start_time, end_time, buffer_index, breakdown_flag) in enumerate(self.breakdown_events):

                    # Check if the system time falls within the breakdown period
                    if start_time <= self.system_time <= end_time:

                        # Add the buffer index to the list
                        if not any(st == start_time for _, st in self.number_of_jobs_before_breakdown):
                            # start_time not found → safe to append
                            self.number_of_jobs_before_breakdown.append(
                                (len(self.RMS.job_buffers.job_buffers[buffer_index]), start_time)
                            )
                        buffers_blocked_index_list.append(buffer_index)

                        # Set the boolean flag to True
                        self.breakdown_events[i] = (start_time, end_time, buffer_index, True)

            for buffer_idx in range(len(self.RMS.job_buffers.job_buffers)):
                if len(self.RMS.job_buffers.job_buffers[buffer_idx]) == 0:
                    buffers_empty_index_list.append(buffer_idx)
            off_buffers = list(set(buffers_empty_index_list + buffers_blocked_index_list))
            # If the number of blocked/empty buffers equals total buffers, return -1
            if len(off_buffers) == len(self.RMS.job_buffers.job_buffers):
                # print(f"[generate_reconfiguration] All buffers are blocked or empty at time {self.system_time}. Returning -1.")
                # Collect candidates: all blocked buffers that are NOT empty
                candidates = [buf for buf in buffers_blocked_index_list 
                            if buf not in buffers_empty_index_list]

                if candidates:
                    # Just pick the first candidate
                    breakdown_event_i = self.get_closest_active_breakdown_buffer(buffers_blocked_index_list, buffers_empty_index_list)
                    # print(f"Selected blocked-but-non-empty buffer: {freed_buffer}")
                else:
                    print("No blocked-but-non-empty buffer exists.")
                if self.breakdown_events[breakdown_event_i][2] in off_buffers:
                    off_buffers.remove(self.breakdown_events[breakdown_event_i][2])
                    self.system_time = self.breakdown_events[breakdown_event_i][1]

                
            # generate the configuration based on the action (strategy)
            generated_configutration = self.RMS.generate_reconfiguration(action, self.system_time,  list(set(off_buffers)))
            self.modes_selected.append((generated_configutration, self.system_time))

           
            # save the end configuration time in order to used it in the reward computation
            end_reconfiguration_time = self.system_time
            
            
            # compute the reward of the reconfiguration agent  
            reconfiguration_agent_reward = self.compute_reconfiguration_agent_reward(start_reconfiguration_time, end_reconfiguration_time, generated_configutration)
            

            
        
            # update the WIP by removing jobs whose completion time of last machine less or equal than the system time, and move them to the finished jobs
            # Step 1: Collect the jobs that need to be moved
            jobs_to_move = []
            for job in self.RMS.work_in_progress_jobs:
                if job.completion_times[-1] <= self.system_time:
                    jobs_to_move.append(job)
            # Step 2: Remove those jobs from work_in_progress_jobs and add to finished_jobs
            for job in jobs_to_move:
                self.RMS.work_in_progress_jobs.remove(job)
                self.RMS.finished_jobs.append(job)

            assert len(self.RMS.work_in_progress_jobs) == 0

            self.list_of_RCF_rewards.append(reconfiguration_agent_reward)
            self.accumulated_RCF_reward = self.accumulated_RCF_reward  + reconfiguration_agent_reward


            # affect the reward to the list of the agents rewards
            self.rewards[agent] = reconfiguration_agent_reward


            # The FNS is cleared when a current reconfiguration step ends
            self.RMS.finished_jobs = []
            # change the configuration of all machines to the selected configuration
            for i in range(len(self.RMS.device_layer.machines)):
                self.RMS.device_layer.machines[i].currentMode = generated_configutration
            
            # change the current configuration of the system to the selected configuration
            self.current_mode = generated_configutration
            # # selected the new arrived jobs
            new_jobs = self.jobs_dataframe[(self.jobs_dataframe['arrival time'] <= self.system_time) & (self.jobs_dataframe['arrived'] == 0)]
            # Update the 'arrived' column where the condition is met
            self.jobs_dataframe.loc[((self.jobs_dataframe['arrival time'] <= self.system_time) & (self.jobs_dataframe['arrived'] == 0)), 'arrived'] = 1
            # Iterate through new_jobs using iterrows()
            for index, row in new_jobs.iterrows():
                self.RMS.job_buffers.job_buffers[int(row["X"])].append(Job(id=float(row["j"]), arrivingTime=float(row['arrival time']), 
                                                                    dueDate=float(row['due date']),unitTardinessPenalty=float(row['unit tardiness penalty']),
                                                                    mode=int(row['X']), operationTimes=[float(row[f'tij_M{i+1}']) for i in range(self.number_of_machines)],
                                                                    completion_times= [None for _ in range(self.number_of_machines)]))

        if self.agent_selection == "SCD":
            self.reconfigure = self.reconfiguration_judgment(self.system_time, self.nprc, self.nrm)
            if (self.reconfigure):
                self.agent_selection = "RCF"
            else:
                self.agent_selection = 'SCD'
        else:
            self.agent_selection = 'SCD'
            

        if all(len(buffer) == 0 for buffer in self.RMS.job_buffers.job_buffers):
            if (self.jobs_dataframe["arrived"] == 0).any():
                # Sélectionner les 10 premiers jobs non encore arrivés
                new_jobs = self.jobs_dataframe[
                    self.jobs_dataframe['arrived'] == 0
                ].sort_values(by='arrival time').head(10)

                # Marquer ces jobs comme arrivés
                self.jobs_dataframe.loc[new_jobs.index, 'arrived'] = 1
                # Iterate through new_jobs using iterrows()
                for index, row in new_jobs.iterrows():
                    self.RMS.job_buffers.job_buffers[int(row["X"])].append(Job(id=float(row["j"]), arrivingTime=float(row['arrival time']), 
                                                                            dueDate=float(row['due date']),unitTardinessPenalty=float(row['unit tardiness penalty']),
                                                                            mode=int(row['X']), operationTimes=[float(row[f'tij_M{i+1}']) for i in range(self.number_of_machines)],
                                                                            completion_times= [None for _ in range(self.number_of_machines)]))
                # Mettre à jour system_time avec le temps d'arrivée du 10e job sélectionné
                if not new_jobs.empty:
                    self.system_time = new_jobs['arrival time'].max()
                self.agent_selection = 'RCF'
                print("avancer le temps pour les jobs non arrivés")
            else:
                for i, name in enumerate(self.agents):
                    self.terminations[name] = True
                    # push the system time forward to the maximum completion time of all jobs in progress.
                    self.system_time = max([job.completion_times[-1] for job in self.RMS.work_in_progress_jobs]) if len(self.RMS.work_in_progress_jobs)>0 else self.system_time
                
                    # update the WIP by removing jobs whose completion time of last machine less or equal than the system time, and move them to the finished jobs
                    # Step 1: Collect the jobs that need to be moved
                    jobs_to_move = []
                    for job in self.RMS.work_in_progress_jobs:
                        if job.completion_times[-1] <= self.system_time:
                            jobs_to_move.append(job)
                    # Step 2: Remove those jobs from work_in_progress_jobs and add to finished_jobs
                    for job in jobs_to_move:
                        self.RMS.work_in_progress_jobs.remove(job)
                        self.RMS.finished_jobs.append(job)

                    assert len(self.RMS.work_in_progress_jobs) == 0

            if self.breakdown_on:
                self.MAX_TIME_HORIZON = self.system_time
                self.plot_breakdowns_events_all_modes_with_counts(self.executed_instances,
                                                                    self.breakdown_events,
                                                                    self.number_of_modes,
                                                                    self.system_time,
                                                                    self.final_system_time,
                                                                    True)
                
        self._accumulate_rewards()


    def get_closest_active_breakdown_buffer(self, buffers_blocked_index_list, buffers_empty_index_list):
        # Candidats = buffers bloqués mais pas vides
        candidates = [buf for buf in buffers_blocked_index_list if buf not in buffers_empty_index_list]
        sorted_candidates = []

        # On stocke (time_diff, i) trié par proximité
        for i, (start_time, end_time, buffer_index, breakdown_flag) in enumerate(self.breakdown_events):
            if buffer_index in candidates and start_time <= self.system_time <= end_time:
                time_diff = abs(end_time - self.system_time)
                sorted_candidates.append((time_diff, i))

        # Trier par temps le plus proche
        sorted_candidates.sort()

        for _, i in sorted_candidates:
            buffer_index = self.breakdown_events[i][2]  # récupérer le buffer index depuis l'événement
            if len(self.RMS.job_buffers.job_buffers[buffer_index]) > 0:
                return i  # Retourne l’index de l’événement dans breakdown_events
            else:
                print(f"Buffer {buffer_index} is empty, skipping.")

        return None  # Aucun buffer valide trouvé


    def calculate_breakdown_percentage(self):
        """
        Calculate the percentage of breakdown time compared to the final system time.

        Parameters:
        ----------
        events : list of tuples
            Each tuple represents a breakdown event (start_time, end_time, buffer_idx).
        final_system_time : float
            The final system time to use as the reference for the percentage.

        Returns:
        -------
        float
            The percentage of breakdown time compared to the final system time.
        """
        if self.system_time <= 0:
            raise ValueError("Final system time must be greater than 0.")

        # Calculate the total breakdown time
        total_breakdown_time = self.system_time - self.half_time

        # Compute the percentage
        breakdown_percentage = (total_breakdown_time / self.system_time) * 100

        return breakdown_percentage

    def compute_max_time_horizon(self):
        # 1. Compute total processing time of all jobs
        # Assuming job i has columns tij_M1, tij_M2, ..., tij_MM for M machines
        total_processing_times = []
        for _, row in self.jobs_dataframe.iterrows():
            job_total_time = 0
            for machine_index in range(self.number_of_machines):
                job_total_time += float(row[f'tij_M{machine_index+1}'])
            total_processing_times.append(job_total_time)
        T_processing = sum(total_processing_times)

        # 2. Estimate the number of reconfigurations
        n_reconfigs = self.number_of_jobs / max(self.nprc, round(self.number_of_jobs / (self.number_of_modes * self.nrm)))

        # 3. Compute MAX_TIME_HORIZON
        # Add all processing time plus estimated reconfigurations times setupTime
        # Then add a safety factor
        MAX_TIME_HORIZON = T_processing + (n_reconfigs * self.setupTime) * self.factor

        # Convert to int if needed
        MAX_TIME_HORIZON = int(MAX_TIME_HORIZON)
        return MAX_TIME_HORIZON

    def reconfiguration_judgment(self, system_time, nprc, nrm) -> bool:

        # checks if the current buffer is under breakdown at the current system time, and if so, sets the corresponding breakdown flag to True.
        for i, (start_time, end_time, buffer_index, breakdown_flag) in enumerate(self.breakdown_events):
            if buffer_index == self.current_mode and start_time <= self.system_time <= end_time:
                return True

        # When the buffer of the current mode is empty
        current_buffer_length = len(self.RMS.job_buffers.job_buffers[self.current_mode])
        if current_buffer_length == 0:
            return True

        # When no overdue jobs are left in the buffer of the current mode
        overdue_jobs = [job for job in self.RMS.job_buffers.job_buffers[self.current_mode] if job.dueDate < self.system_time]
        if len(overdue_jobs) == 0:
            return True

        # When another 'njud' jobs in the buffer of the current mode have been processed
        # and the average unit tardiness cost is below a threshold
        njud = max(nprc, round(self.number_of_jobs / (self.number_of_modes * nrm)))
        psi_current_buffer = sum([job.unitTardinessPenalty for job in self.RMS.job_buffers.job_buffers[self.current_mode] if job.dueDate < system_time])/len(self.RMS.job_buffers.job_buffers[self.current_mode]) if len(self.RMS.job_buffers.job_buffers[self.current_mode])>0 else 0
        list_psi = []
        for buffer_index, buffer_i in enumerate(self.RMS.job_buffers.job_buffers):
            if len(self.RMS.job_buffers.job_buffers[buffer_index])>0:
                psi_buffer_index = sum([job.unitTardinessPenalty for job in self.RMS.job_buffers.job_buffers[buffer_index] if job.dueDate < system_time])/len(self.RMS.job_buffers.job_buffers[buffer_index])
            else:
                psi_buffer_index = 0 
            list_psi.append(psi_buffer_index)
        psi_array = np.array(list_psi)
        pth_percentile = np.percentile(psi_array, 70)
        if self.jobs_processed_in_current_mode >= njud and (psi_current_buffer <= pth_percentile):
            return True
        # If none of the conditions are met
        return False

    def compute_reconfiguration_agent_reward(self, start_reconfiguration_time, end_reconfiguration_time, chosen_mode):
        tardiness_penality_BF = 0
        for buffer in self.RMS.job_buffers.job_buffers:
            for job in buffer:
                z = 1 if job.dueDate < end_reconfiguration_time else 0
                tardiness_penality_BF = tardiness_penality_BF +  (z * job.unitTardinessPenalty * (end_reconfiguration_time - max(start_reconfiguration_time, job.dueDate)))
        tardiness_penality_FNS = 0
        for job in self.RMS.finished_jobs:
            z = 1 if job.dueDate < job.completion_times[-1] else 0
            tardiness_penality_FNS = tardiness_penality_FNS +  (z * job.unitTardinessPenalty * (job.completion_times[-1] - max(start_reconfiguration_time, job.dueDate)))
        tardiness_penality_WIP = 0
        for job in self.RMS.work_in_progress_jobs:
            z = 1 if job.dueDate < job.completion_times[-1] else 0
            tss = job.completion_times[-1] if job.completion_times[-1] == end_reconfiguration_time else end_reconfiguration_time
            tardiness_penality_WIP = tardiness_penality_WIP + (z * job.unitTardinessPenalty * (tss - max(start_reconfiguration_time, job.dueDate)))
        base_reward = -((1/(end_reconfiguration_time - start_reconfiguration_time)) * (tardiness_penality_BF + tardiness_penality_FNS + tardiness_penality_WIP))


        # -------------------- (B) Calcul du malus pour buffers à risque --------------------
        if hasattr(self, "DELTA_FOR_BREAKDOWN"):
            delta = self.DELTA_FOR_BREAKDOWN
        else:
            delta = 50  # valeur par défaut

        alpha = getattr(self, "alpha_breakdown", 1.0)  # coefficient du malus
        # parfois on définit self.alpha_breakdown = 1.0 dans le __init__ etc.
        
        indice_break_buffer =  -1
        breakdown_malus = 0
        bonus_breakdown = 0



        # On récupère le temps avant la prochaine panne de chaque buffer
        time_to_break_list = self.get_time_to_next_breakdown()
        if all(x == 999999 for x in time_to_break_list):
            indice_break_buffer =  -1
        else:
            indice_break_buffer = time_to_break_list.index(min(time_to_break_list))

            time_to_break = time_to_break_list[indice_break_buffer]
            # Si la panne est prévue sous peu (dans delta) 
            # ET on n'a pas choisi ce mode (b_idx != chosen_mode)
            if 0 < time_to_break <= delta and indice_break_buffer != chosen_mode:
                # Ce buffer "va se bloquer bientôt" mais on ne l'a pas reconfiguré
                sum_utp = sum(job.unitTardinessPenalty for job in self.RMS.job_buffers.job_buffers[indice_break_buffer])
                breakdown_malus += alpha * sum_utp


            # -------------------- (C) Calcul du bonus si le mode choisi est à risque --------------------
            beta = getattr(self, "beta_breakdown", 1.0)  # coefficient du bonus
            
            if chosen_mode == indice_break_buffer:
                chosen_mode_time_to_break = time_to_break_list[chosen_mode]
                # Si le mode choisi a sa panne dans moins de delta → on récompense le fait d'y aller
                if 0 < chosen_mode_time_to_break <= delta:
                    # On donne un bonus proportionnel au "volume" de pénalité qu'on va potentiellement sauver
                    sum_utp_chosen = sum(job.unitTardinessPenalty 
                                        for job in self.RMS.job_buffers.job_buffers[chosen_mode])
                    bonus_breakdown += beta * sum_utp_chosen
        # -------------------- (D) Combinaison finale --------------------
        final_reward = base_reward - breakdown_malus + bonus_breakdown
        return final_reward

    def compute_scheduling_agent_reward(self, start_scheduling_time, end_scheduling_time):
        tardiness_penality_BF = 0
        for job in self.RMS.job_buffers.job_buffers[self.current_mode]:
            z = 1 if job.dueDate < end_scheduling_time else 0
            tardiness_penality_BF =tardiness_penality_BF +  (z * job.unitTardinessPenalty * (end_scheduling_time - max(start_scheduling_time, job.dueDate)))
        tardiness_penality_WIP = 0
        for job in self.RMS.work_in_progress_jobs:
            z = 1 if job.dueDate < end_scheduling_time else 0
            real_end_time = job.completion_times[-1] if job.completion_times[-1] <= end_scheduling_time else end_scheduling_time
            tardiness_penality_WIP = tardiness_penality_WIP +  (z * job.unitTardinessPenalty * (real_end_time - max(start_scheduling_time, job.dueDate)))
        return -((1/(end_scheduling_time - start_scheduling_time)) * (tardiness_penality_BF + tardiness_penality_WIP))

    def render(self, mode='human'):
        """
        Renders the environment (for now just logging.infos observations).
        """
        if mode == 'human':
            logging.info(f"Agent {self.agent_selection} is acting.")
            for agent in self.agents:
                logging.info(f"Agent {agent} observation: {self.observe(agent)}")

    def close(self):
        """
        Clean up any resources like rendering windows.
        """
        pass

    def _custom_judgment_rule(self, action):
        """
        Custom logic to decide whether agent_1 should act after agent_0.
        """
        # Example rule: if agent_0's action is 1, agent_1 gets to act
        return action == 1

    def _was_dead_step(self, action):
        """
        Handle terminated agents.
        """
        super()._was_dead_step(action)  # Use parent class behavior

    def plot_breakdowns_events_all_modes_with_counts(
        self,
        idx,
        breakdown_events,                # [(start_time, end_time, buffer_index, visited), ...]
        number_of_modes,                 # nombre total de modes (0..number_of_modes-1)
        system_time,                     # borne max à afficher sur l'axe X
        final_system_time_prevu,        # ligne pointillée
        plot_non_visited_breakdown=True  # nouveau paramètre
    ):
        from collections import defaultdict
        import matplotlib.pyplot as plt
        import os

        # Séparer les pannes visitées et non visitées
        breakdowns_by_mode = defaultdict(list)
        non_visited_by_mode = defaultdict(list)

        for i, (start_t, end_t, buf_idx, visited) in enumerate(breakdown_events):
            if visited:
                breakdowns_by_mode[buf_idx].append((start_t, end_t))
            elif plot_non_visited_breakdown:
                non_visited_by_mode[buf_idx].append((start_t, end_t))

        # Tri des pannes par mode
        for m in breakdowns_by_mode:
            breakdowns_by_mode[m].sort(key=lambda x: x[0])
        for m in non_visited_by_mode:
            non_visited_by_mode[m].sort(key=lambda x: x[0])

        # Création figure
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = [
            'tab:red', 'tab:blue', 'tab:green', 'tab:purple',
            'tab:orange', 'tab:cyan', 'tab:olive', 'tab:pink',
            'tab:brown', 'tab:gray'
        ]

        for mode in range(number_of_modes):
            color = colors[mode % len(colors)]

            # Tracer les breakdowns visited
            if mode in breakdowns_by_mode:
                for (start_t, end_t) in breakdowns_by_mode[mode]:
                    # Ligne horizontale
                    ax.plot([start_t, end_t], [mode, mode], lw=6, color=color)
                    # Barres verticales aux extrémités
                    ax.plot([start_t, start_t], [mode - 0.3, mode + 0.3], lw=1.5, color='black')
                    ax.plot([end_t, end_t], [mode - 0.3, mode + 0.3], lw=1.5, color='black')

            # Tracer les breakdowns non visited
            if plot_non_visited_breakdown and mode in non_visited_by_mode:
                for (start_t, end_t) in non_visited_by_mode[mode]:
                    ax.plot([start_t, end_t], [mode, mode], lw=6, color='lightgray')
                    ax.plot([start_t, start_t], [mode - 0.3, mode + 0.3], lw=1, color='darkgray', linestyle='--')
                    ax.plot([end_t, end_t], [mode - 0.3, mode + 0.3], lw=1, color='darkgray', linestyle='--')

        # Bornes axes
        ax.set_xlim(0, system_time)
        ax.set_ylim(-0.5, number_of_modes - 0.5)

        ax.set_xlabel("Time")
        ax.set_ylabel("Mode (Buffer Index)")
        ax.set_title("Breakdown Periods - All Modes")

        # Grille et ligne pointillée
        ax.grid(axis='x', linestyle='--', alpha=0.7)
        ax.axvline(final_system_time_prevu / 2, color='black', linestyle='--', linewidth=1.5, label='Prevu / 2')

        # Infos légende
        ax.plot([], [], ' ', label=f"System Time = {system_time}")
        ax.plot([], [], ' ', label=f"Final Prevu = {final_system_time_prevu}")
        if plot_non_visited_breakdown:
            ax.plot([], [], lw=6, color='lightgray', linestyle='--', label='Non visited breakdown')

        # Légende sans doublons
        handles, labels = ax.get_legend_handles_labels()
        dict_label_handle = dict(zip(labels, handles))
        ax.legend(dict_label_handle.values(), dict_label_handle.keys(), loc='best')

        # Sauvegarde
        output_dir = "breakdowns_events_in_first_half_time_4_events_per_mode"
        os.makedirs(output_dir, exist_ok=True)
        fig.savefig(os.path.join(output_dir, f"break_down_events_{idx}.png"), bbox_inches="tight")
        plt.close(fig)


    def get_panne_for_mode(self, pannes_list, mode):
        """
        Renvoie la première panne de pannes_list dont le champ 'mode_to_block' == mode.
        Si aucune panne n'est trouvée, renvoie None.
        """
        return next((t for t in pannes_list if t[2] == mode), None)


    def panne_par_mode_600(self, X, final_system_time_prevu, delay_percentage=10, delta=5,
                        fraction=4, seed=None, n_breakdowns_per_mode=1):
        """
        Génère des pannes pour chaque mode sans chevauchement intra-mode,
        sans que tous les modes soient en panne en même temps,
        et avec un espace minimal de 100 unités de temps entre les pannes d’un même mode (si >1 panne/mode).
        """
        import numpy as np
        rng = np.random.default_rng(seed)
        attempt_count = 0
        total_breakdowns = X * n_breakdowns_per_mode

        while True:
            attempt_count += 1
            breakdowns_by_mode = {mode: [] for mode in range(X)}
            breakdowns = []

            for mode in range(X):
                for _ in range(n_breakdowns_per_mode):
                    for _ in range(100):  # Try up to 100 times to find a non-overlapping, well-spaced interval
                        start = rng.uniform(final_system_time_prevu / fraction, final_system_time_prevu)
                        duration = rng.uniform(
                            delay_percentage * final_system_time_prevu / 100 - delta,
                            delay_percentage * final_system_time_prevu / 100 + delta
                        )
                        end = start + duration

                        # Check for overlap within same mode
                        overlaps = any(not (end <= s or start >= e) for (s, e) in breakdowns_by_mode[mode])

                        # Check for minimum spacing of 100 units (only if >1 breakdown/mode)
                        spacing_violation = False
                        if n_breakdowns_per_mode > 1:
                            spacing_violation = any(abs(start - s) < 100 and abs(end - e) < 100
                                                    for (s, e) in breakdowns_by_mode[mode])

                        if not overlaps and not spacing_violation:
                            breakdowns_by_mode[mode].append((start, end))
                            breakdowns.append((start, end, mode))
                            break

            # Build event timeline and check for all-modes-down-at-same-time violation
            events = []
            for start, end, mode in breakdowns:
                events.append((start, 'start', mode))
                events.append((end, 'end', mode))

            events.sort(key=lambda x: (x[0], 0 if x[1] == 'start' else 1))

            active_modes = set()
            overlap_violation = False

            for time, typ, mode in events:
                if typ == 'start':
                    active_modes.add(mode)
                else:
                    active_modes.discard(mode)

                if len(active_modes) == X:
                    overlap_violation = True
                    break

            if not overlap_violation:
                break  # Valid configuration

        breakdowns.sort()
        return [(float(start), float(end), int(mode), False) for (start, end, mode) in breakdowns]


    def compute_makespan_with_releases(self, proc_times: np.ndarray,
                                    releases: np.ndarray) -> float:
        """
        Simule un flow-shop permutation avec dates de libération (arrival times).
        
        Parameters
        ----------
        proc_times : np.ndarray, shape (n_jobs, m_machines)
            p_{i,j} : temps de traitement du job i sur la machine j (j=0..m-1).
        releases : np.ndarray, shape (n_jobs,)
            r_i : date de libération (arrival time) du job i.
        
        Returns
        -------
        float
            Makespan C_{n,m}.
        """
        n, m = proc_times.shape
        # Matrice des C[i,j]
        C = np.zeros((n, m), dtype=float)
        
        for i in range(n):
            for j in range(m):
                if j == 0:
                    # machine 1 : tenir compte de la libération r_i
                    if i == 0:
                        S = max(releases[i], 0.0)
                    else:
                        S = max(releases[i], C[i-1, 0])
                else:
                    # machines 2..m
                    if i == 0:
                        S = C[0, j-1]
                    else:
                        S = max(C[i, j-1], C[i-1, j])
                C[i, j] = S + proc_times[i, j]
        return C[-1, -1]

    def get_time_to_next_breakdown(self):
        """
        Retourne une liste `time_to_break` de longueur `n_buffers`.
        Pour chaque buffer i, `time_to_break[i]` = (prochain start_time de panne) - system_time
        Si aucune panne n'est prévue pour i, la valeur est 999999.
        """
        # 1) Initialiser chaque buffer avec une valeur par défaut (pas de panne)
        time_to_break = [999999] * self.number_of_modes

        # 2) Parcourir tous les événements de panne
        for (start, end, buf_idx, flag) in self.breakdown_events:
            # Si la panne n'a pas encore commencé (start > system_time)...
            if start > self.system_time:
                # On calcule le temps restant avant la panne
                dt = start - self.system_time
                # On met à jour time_to_break[buf_idx] si cette panne est plus proche que celles déjà enregistrées
                if dt < time_to_break[buf_idx]:
                    time_to_break[buf_idx] = float(dt)

        return time_to_break