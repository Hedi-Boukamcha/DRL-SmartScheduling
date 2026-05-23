from pettingzoo.utils import AECEnv
from environment.components.Machine import Machine
from environment.components.Job import Job
from environment.components.deviceLayer import DeviceLayer
from environment.components.jobBuffers import JobBuffers
from environment.components.RMS import RMS, M_MAX, X_MAX
from environment.components.RUL import RUL
from .Utils import MachineStatus
from itertools import cycle
from collections import defaultdict

# REMOVED: Section 4.4 stochastic mode unavailability — matplotlib used only by
# plot_breakdowns_events_all_modes_with_counts (deleted)
import os
import numpy as np
import random
from  gymnasium.spaces import Box, Discrete, Dict, MultiBinary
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

    def __init__(self, instances_data_path: str, setupTime: int, job_list_path: str,
                 rul_init: int = 20, degradation_prob: float = 0.5, tau_maint: float = 5.0,
                 cm_cost: float = 1.5, cbm_cost: float = 0.5,
                 mnt_threshold_pct: float = 0.3):

        super().__init__()
        self.nprc =3
        self.nrm = 3
        self.factor = 1.5
        # MNT / RUL hyperparameters
        self.rul_init = rul_init
        self.degradation_prob = degradation_prob
        self.tau_maint = tau_maint
        self.CM = cm_cost
        self.CBM = cbm_cost
        # MNT judgment threshold: trigger MNT iff any RUL[i][k] <= mnt_threshold.
        # mnt_threshold_pct is a fraction of RUL₀ (e.g. 0.3 → threshold = 0.3 · RUL₀).
        self.mnt_threshold_pct = mnt_threshold_pct
        self.mnt_threshold = mnt_threshold_pct * rul_init
        self.total_tardiness_cost = 0
        self.list_of_SCD_rewards = []
        self.list_of_RCF_rewards = []
        self.list_of_MNT_rewards = []
        self.modes_selected = []
        self.accumulated_RCF_reward = 0
        self.accumulated_SCD_reward = 0
        self.accumulated_MNT_reward = 0
        self.instances_data_path = instances_data_path
        self.setupTime = setupTime
        self.reconfigure = True
        self.job_list_path = job_list_path
        self.instances_data = pd.read_csv(instances_data_path)
        self.executed_instances = 0
        self.system_time = 0
        self.current_mode = 0
        self.jobs_processed_in_current_mode = 0
        # List of agents (RCF, SCD, MNT).
        self.possible_agents = ['RCF', 'SCD', 'MNT']
        self.agents = self.possible_agents[:]
        self._obs_space_in_preferred_format = True

        mnt_action_dim = M_MAX * X_MAX
        self.observation_spaces = {
            'RCF': Dict({
                "observation": Box(low=0.0, high=1.0, shape=(20,), dtype=np.float64),
                "action_mask": Box(low=0, high=1, shape=(4,), dtype=np.int8)
            }),
            'SCD': Dict({
                "observation": Box(low=0.0, high=1.0, shape=(31,), dtype=np.float64),
                "action_mask": Box(low=0, high=1, shape=(8,), dtype=np.int8)
            }),
            'MNT': Dict({
                # Raw values kept unscaled (RUL ∈ [0, rul_init] with -1 sentinel; fm3..fm8
                # are tardiness sums/counts). Coarse 1e6 upper bound; the network can absorb
                # the range. Calibrate later if needed.
                "observation": Box(low=-1.0, high=1e6, shape=(580,), dtype=np.float64),
                "action_mask": Box(low=0, high=1, shape=(mnt_action_dim,), dtype=np.int8),
                "force_mask": Box(low=0, high=1, shape=(mnt_action_dim,), dtype=np.int8),
            }),
        }
        self._action_space_in_preferred_format = True
        self.action_spaces = {
            'RCF': Discrete(4),
            'SCD': Discrete(8),
            'MNT': MultiBinary(mnt_action_dim),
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
        self.list_jobs_processed_idx = []
        self.half_time = 0
        self.modes_selected = []
        # REMOVED: Section 4.4 — self.number_of_jobs_before_breakdown

        number_of_machines = instance_features["m"]
        number_of_modes = instance_features["X"]
        number_of_jobs = instance_features["n"]
        # REMOVED: Section 4.4 — arrival_rate / nb_f / nb_e were only used to
        # parameterize panne_par_mode_600 (deleted).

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
        # RUL state
        rng = np.random.default_rng(seed)
        self.RMS.rul = RUL(self.number_of_machines, self.number_of_modes, self.rul_init, self.degradation_prob, rng)
        self.RMS.global_maximums_RCF['ft5'] = self.rul_init
        self.jobs_dataframe = pd.read_csv(self.job_list_path)[instance_features['start']:instance_features['end']]
        self.jobs_dataframe["arrived"] = 0
        self.system_time = 0
        self.reconfigure = True
        self.number_of_changing_mode = 0
        

        # REMOVED: Section 4.4 stochastic mode unavailability — breakdown events generation
        # (panne_par_mode_600 + self.breakdown_events). Replaced by RUL-based blocking
        # introduced in subsequent steps (see Notes_Agent_Maintenance_v4.docx §1-2).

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
        # Per-episode reward bookkeeping (reset here, not just in __init__, so the
        # eval loop's per-episode averages reflect the current episode only).
        self.list_of_RCF_rewards = []
        self.list_of_SCD_rewards = []
        self.list_of_MNT_rewards = []
        self.accumulated_RCF_reward = 0
        self.accumulated_SCD_reward = 0
        self.accumulated_MNT_reward = 0
        # Cursor for per-completion RUL accounting: bounds the half-open interval
        # (last_rul_eval_time, system_time] over which job completions are charged.
        self.last_rul_eval_time = 0
        self.agent_selection = 'RCF'  # Start with reconfiguration
        

    def observe(self, agent):
        """
        Returns the observation for the given agent.
        """
        raw_obs = self.RMS.get_observation(agent, self.system_time, self.current_mode)
        if agent == 'MNT':
            # MNT obs is already bounded; do NOT clip (-1 sentinel must survive).
            observation = raw_obs
            return {
                "observation": observation,
                "action_mask": self._get_mnt_action_mask(),
                "force_mask": self._get_mnt_force_mask(),
            }
        observation = np.clip(raw_obs, 0, 1)
        action_mask = self.get_action_mask(agent)
        return {"observation": observation, "action_mask": action_mask}

    def _get_mnt_action_mask(self) -> np.ndarray:
        """
        Forced corrective mode (any RUL[i*][current_mode] = 0): only the broken (i*, current_mode)
        couples are unmasked — every other couple is masked off so the agent can only perform
        the corrective maintenance.

        Normal mode: all valid (i, k) with i < m and k < X are unmasked.

        Flat row-major (i * X_MAX + k).
        """
        mask = np.zeros(M_MAX * X_MAX, dtype=np.int8)
        if self.RMS.rul is not None and len(self.RMS.rul.is_broken_on_active(self.current_mode)) > 0:
            for i in self.RMS.rul.is_broken_on_active(self.current_mode):
                mask[i * X_MAX + self.current_mode] = 1
            return mask
        for i in range(self.number_of_machines):
            mask[i * X_MAX : i * X_MAX + self.number_of_modes] = 1
        return mask

    def maintenance_judgment(self) -> bool:
        """
        MNT judgment: fires iff at least one couple RUL[i][k] is below the threshold
        (mnt_threshold = mnt_threshold_pct · RUL₀). A broken couple (RUL = 0) always
        triggers it, which in turn drives the forced corrective via the action / force masks.
        """
        if self.RMS.rul is None:
            return False
        return bool((self.RMS.rul.matrix <= self.mnt_threshold).any())

    def _get_mnt_force_mask(self) -> np.ndarray:
        """Force a_MNT[i*, current_mode] = 1 for every machine i* broken on the active mode."""
        mask = np.zeros(M_MAX * X_MAX, dtype=np.int8)
        if self.RMS.rul is None:
            return mask
        for i in self.RMS.rul.is_broken_on_active(self.current_mode):
            mask[i * X_MAX + self.current_mode] = 1
        return mask

    def get_action_mask(self, agent):
        if agent == 'RCF':
            return np.ones(4, dtype=np.int8)
        elif agent == 'SCD':
            return np.ones(8, dtype=np.int8)
        elif agent == 'MNT':
            return self._get_mnt_action_mask()
        else:
            raise ValueError(f"Unknown agent: {agent}")
    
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
            # REMOVED: Section 4.4 stochastic mode unavailability — breakdown-event filter
            # on first step. Replaced by RUL-based blocking in subsequent steps.
            buffer_off_index_list = []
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
            # Per-completion stochastic RUL decrement:
            # one Bernoulli(p) trial per (machine i, job) completion in (last_rul_eval_time, system_time].
            self._decrement_rul_for_completions(self.current_mode)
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
        # if the selected agent is MNT (Notes_Agent_Maintenance_v4.docx §3)
        elif agent == 'MNT':
            self._step_mnt(action)

        # if the selected agent is the RCF
        elif agent =='RCF':
            self.number_of_changing_mode = self.number_of_changing_mode + 1

            self.jobs_processed_in_current_mode = 0

            # save the start configuration time in order to used it in the reward computation
            start_reconfiguration_time = self.system_time
            

            # push the system time forward to the maximum completion time of all jobs in
            # progress (only if WIP is non-empty — under the new AEC flow, RCF can fire
            # right after SCD drains the last WIP job).
            if self.RMS.work_in_progress_jobs:
                self.system_time = max(job.completion_times[-1] for job in self.RMS.work_in_progress_jobs)

            # push the system time to the setup time, because the system takes setup time to change the configuration
            self.system_time = self.system_time + self.setupTime
 
            
            buffers_empty_index_list = []
            for buffer_idx in range(len(self.RMS.job_buffers.job_buffers)):
                if len(self.RMS.job_buffers.job_buffers[buffer_idx]) == 0:
                    buffers_empty_index_list.append(buffer_idx)
            off_buffers = list(set(buffers_empty_index_list) | set(self.RMS.rul.blocked_modes()))
            # Deadlock escape: if every mode is off, free the mode whose blocking will be cleared
            # by the upcoming MNT tick (i.e. an RUL-only-blocked, non-empty mode).
            if len(off_buffers) == len(self.RMS.job_buffers.job_buffers):
                fallback_candidates = [
                    k for k in self.RMS.rul.blocked_modes()
                    if len(self.RMS.job_buffers.job_buffers[k]) > 0
                ]
                if fallback_candidates:
                    off_buffers = [k for k in off_buffers if k != fallback_candidates[0]]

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

            # Charge the final-drain completions of the OLD mode to the RUL of that mode,
            # BEFORE we change current_mode and BEFORE the FNS is cleared.
            self._decrement_rul_for_completions(self.current_mode)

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

        # Agent selection flow:
        #   RCF                -> SCD
        #   SCD --MNT jud true--> MNT  | else --RCF jud true--> RCF | else SCD
        #   MNT --RCF jud true--> RCF  | else SCD
        if self.agent_selection == "SCD":
            if self.maintenance_judgment():
                self.agent_selection = "MNT"
            else:
                self.reconfigure = self.reconfiguration_judgment(self.system_time, self.nprc, self.nrm)
                self.agent_selection = "RCF" if self.reconfigure else "SCD"
        elif self.agent_selection == "MNT":
            self.reconfigure = self.reconfiguration_judgment(self.system_time, self.nprc, self.nrm)
            self.agent_selection = "RCF" if self.reconfigure else "SCD"
        else:  # RCF (including first_step)
            self.agent_selection = "SCD"
            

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


        self._accumulate_rewards()


    # REMOVED: Section 4.4 stochastic mode unavailability — get_closest_active_breakdown_buffer
    # (deadlock-escape helper). Replaced by RUL-based blocking in subsequent steps.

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

        # Trigger reconfiguration when at least one machine is broken on the active mode
        # (Notes_Agent_Maintenance_v4.docx §4.2: v_k == 0 for current_mode).
        if self.RMS.rul is not None and len(self.RMS.rul.is_broken_on_active(self.current_mode)) > 0:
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

    def _decrement_rul_for_completions(self, mode: int) -> None:
        """
        For every (job, machine i) whose scheduled completion_times[i] falls in
        (self.last_rul_eval_time, self.system_time], fire one Bernoulli(p) RUL decrement
        for RUL[i][mode]. Advances `last_rul_eval_time` to
        `system_time` so completions are never double-counted across calls.
        """
        start_t = self.last_rul_eval_time
        end_t = self.system_time
        if end_t <= start_t:
            return
        for job in self.RMS.work_in_progress_jobs + self.RMS.finished_jobs:
            ct = job.completion_times
            if any(c is None for c in ct):
                continue
            for i in range(self.number_of_machines):
                if start_t < ct[i] <= end_t:
                    self.RMS.rul.step_on_completion(i, mode)
        self.last_rul_eval_time = end_t

    def _interval_tardiness(self, start_t, end_t):
        """
        Sum of tardiness penalties accrued over [start_t, end_t] across the three job sets:
        buffers (BF) ∪ work-in-progress (WIP) ∪ finished (FNS). Reused by RCF, MNT and
        scheduling-style reward computations.
        """
        if end_t <= start_t:
            return 0.0
        tp_bf = 0.0
        for buffer in self.RMS.job_buffers.job_buffers:
            for job in buffer:
                if job.dueDate < end_t:
                    tp_bf += job.unitTardinessPenalty * (end_t - max(start_t, job.dueDate))
        tp_wip = 0.0
        for job in self.RMS.work_in_progress_jobs:
            if job.completion_times[-1] is None:
                continue
            if job.dueDate < job.completion_times[-1]:
                tss = job.completion_times[-1] if job.completion_times[-1] <= end_t else end_t
                tp_wip += job.unitTardinessPenalty * (tss - max(start_t, job.dueDate))
        tp_fns = 0.0
        for job in self.RMS.finished_jobs:
            if job.completion_times[-1] is None:
                continue
            if job.dueDate < job.completion_times[-1]:
                tp_fns += job.unitTardinessPenalty * (job.completion_times[-1] - max(start_t, job.dueDate))
        return tp_bf + tp_wip + tp_fns

    def _decode_mnt_action(self, action):
        """Convert RLlib's flat MultiBinary(400) action into an (m_max, X_max) int8 matrix."""
        arr = np.asarray(action, dtype=np.int8).reshape(M_MAX, X_MAX)
        return arr

    def _step_mnt(self, action):
        """
        Execute the MNT step with **per-machine** maintenance freezing.

        Departs from the doc's whole-line "Δ_maint^total = max" by independently
        immobilizing each machine i for `Δ_maint(i) = max_k (RUL₀ − RUL[i][k]) · τ`
        over the (i, k) couples being maintained on machine i (0 if none). Non-
        maintained machines keep working — their in-flight jobs continue and may
        complete during the freeze window, in which case they generate normal RUL
        decrements via `_decrement_rul_for_completions`.

        Δ_max = max_i Δ_maint(i) drives both `system_time` advancement and the delay
        denominator of `R_MNT`. The flow-shop schedule is re-derived for all WIP
        jobs honoring (a) each machine's frozen window, (b) flow-shop precedence,
        (c) per-machine FIFO across jobs.
        """
        action_mask = self._get_mnt_action_mask().reshape(M_MAX, X_MAX)
        force_mask = self._get_mnt_force_mask().reshape(M_MAX, X_MAX)
        decoded = self._decode_mnt_action(action) & action_mask
        decoded = decoded | force_mask  # forced corrective always wins

        rul_before = self.RMS.rul.matrix.copy()
        start_t = self.system_time

        # Scenario A/B/C costs and per-machine downtime.
        cost = 0.0
        delta_per_machine = [0.0] * self.number_of_machines
        broken_on_active = set(self.RMS.rul.is_broken_on_active(self.current_mode))
        for i in range(self.number_of_machines):
            for k in range(self.number_of_modes):
                if decoded[i, k] == 0:
                    continue
                delta_ik = (self.rul_init - int(rul_before[i, k])) * self.tau_maint
                if delta_ik > delta_per_machine[i]:
                    delta_per_machine[i] = delta_ik
                if k == self.current_mode and i in broken_on_active:
                    cost += self.CM  # scenario B: corrective
                else:
                    cost += int(rul_before[i, k]) * self.CBM  # scenario C: preventive
                self.RMS.rul.reset_couple(i, k)

        delta_max = max(delta_per_machine) if delta_per_machine else 0.0
        end_t = start_t + delta_max
        if delta_max > 0:
            self._apply_per_machine_freeze(start_t, delta_per_machine)
            self.system_time = end_t
            # Non-maintained machines may have completed jobs in (start_t, end_t]; charge
            # those completions to RUL[i][current_mode]. Maintained machines saw their
            # in-flight ct shifted out of this window, so they contribute nothing here.
            self._decrement_rul_for_completions(self.current_mode)

        delay = self.compute_maintenance_agent_reward(start_t, end_t, delta_max)
        reward = -cost + delay
        self.list_of_MNT_rewards.append(reward)
        self.accumulated_MNT_reward += reward
        self.rewards['MNT'] = reward

        # Move any WIP whose last-machine completion is now within system_time to FNS,
        # mirroring the SCD/RCF housekeeping so downstream reward windows stay consistent.
        jobs_to_move = [j for j in self.RMS.work_in_progress_jobs
                        if j.completion_times[-1] is not None and j.completion_times[-1] <= self.system_time]
        for job in jobs_to_move:
            self.RMS.work_in_progress_jobs.remove(job)
            self.RMS.finished_jobs.append(job)

    def _apply_per_machine_freeze(self, start_t: float, delta_per_machine: list) -> None:
        """
        Re-run the flow-shop schedule of all WIP jobs honoring per-machine freezes.

        For each WIP job J (processed in original SCD-pick order ≡ ct[0] ascending),
        for each machine i:
          - If J was already done on machine i (`old_ct[i] <= start_t`): unchanged.
          - Else if J was in progress on machine i at start_t (`old_ct[i] - op > start_t`
            is false): pause-and-resume ⇒ `new_ct = old_ct + delta_per_machine[i]`.
          - Else (J had not yet started on machine i): re-schedule respecting (a) the
            freeze window `[start_t, start_t + delta_per_machine[i]]`, (b) flow-shop
            precedence `>= prev_ct of same job`, (c) machine-FIFO `>= last WIP job's
            new ct[i]`.
        Finally, sync each `machine.available_time` with the post-recompute schedule.
        """
        sorted_wip = sorted(self.RMS.work_in_progress_jobs, key=lambda j: j.completion_times[0])
        # Cursor: latest time machine i is busy as we walk the WIP queue. Seed maintained
        # machines with their freeze end so even idle machines reflect their downtime.
        machine_avail = [
            start_t + delta_per_machine[i] if delta_per_machine[i] > 0 else 0.0
            for i in range(self.number_of_machines)
        ]
        for job in sorted_wip:
            prev_ct = 0.0  # this job's completion on machine i-1 (0 for i=0)
            for i in range(self.number_of_machines):
                old_ct = job.completion_times[i]
                op = job.operationTimes[i]
                if old_ct is None:
                    prev_ct = 0.0
                    continue
                if old_ct <= start_t:
                    # Already done before freeze; unchanged. Keep machine_avail consistent.
                    machine_avail[i] = max(machine_avail[i], old_ct)
                    prev_ct = old_ct
                    continue
                original_start_i = old_ct - op
                if original_start_i < start_t:
                    # In progress on machine i at start_t: paused for delta_i, resumes.
                    new_ct = old_ct + delta_per_machine[i]
                else:
                    # Not yet started on machine i: respect freeze, precedence, machine FIFO.
                    earliest_start = max(machine_avail[i], prev_ct, start_t + delta_per_machine[i])
                    new_ct = earliest_start + op
                job.completion_times[i] = new_ct
                machine_avail[i] = new_ct
                prev_ct = new_ct
        # Sync available_time to the post-recompute machine cursor.
        for i, machine in enumerate(self.RMS.device_layer.machines):
            machine.available_time = max(machine.available_time, machine_avail[i])

    def compute_maintenance_agent_reward(self, start_t, end_t, delta_total):
        """Delay component of R_MNT: -(1/Δ_maint^total) × (TP_BF + TP_WIP + TP_FNS)."""
        if delta_total <= 0:
            return 0.0
        tardiness = self._interval_tardiness(start_t, end_t)
        return -(1.0 / delta_total) * tardiness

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

        # REMOVED: Section 4.4 stochastic mode unavailability — breakdown malus (B),
        # bonus (C) and final combination (D). Replaced by RUL-based logic in subsequent
        # steps (see Notes_Agent_Maintenance_v4.docx §1).
        return base_reward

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

    # REMOVED: Section 4.4 stochastic mode unavailability — plot_breakdowns_events_all_modes_with_counts,
    # get_panne_for_mode, panne_par_mode_600. Replaced by RUL-based blocking in subsequent steps
    # (see Notes_Agent_Maintenance_v4.docx §1).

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