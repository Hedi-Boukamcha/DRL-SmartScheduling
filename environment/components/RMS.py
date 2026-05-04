from typing import List
from .jobBuffers import JobBuffers
from .deviceLayer import DeviceLayer
from .Job import Job
import numpy as np
import statistics
import pandas as pd
import random 
import string

class RMS:
    def __init__(self, job_buffers: JobBuffers, device_layer: DeviceLayer, work_in_progress_jobs: List[Job] = [], finished_jobs: List = []) -> None:
        self.job_buffers = job_buffers
        self.buffer_selected_blocked = 0
        self.all_reconfigurations = 0
        self.percentage_breakdowns = 0
        self.device_layer = device_layer
        self.work_in_progress_jobs = work_in_progress_jobs
        self.finished_jobs = finished_jobs

        self.global_minimums_RCF = {'ft1': 0, 'ft2': 0, 'ft3': 0, 'ft4': -4771.64496802094, 'time_to_break': 0.0008713550787433633}
        self.global_maximums_RCF ={'ft1': 24, 'ft2': 32.613989871791965, 'ft3': 4.999967757724088, 'ft4': 9363.481503349823, 'time_to_break': 999999}
        # DataFrames to store the features for RCF and SCD
        self.rcf_features_df = pd.DataFrame(columns=['ft1', 'ft2', 'ft3', 'ft4'])
        self.scd_features_df = pd.DataFrame(columns=['ft1', 'ft2', 'ft3', 'ft4', 'ft5', 'ft6', 'ft7', 'ft8'])

        self.global_minimums_SCD = {'ft1': 1, 'ft2': 0, 'ft3': 1.952087411605241e-05, 'ft4': -6974.756485199153, 'ft5': 176.00711207960052, 
                                    'ft6': 0.0, 'ft7': 5.0, 'ft8': -2294.4285714285716, 'zero_count': 0, 'non_zero_count': 0}
        self.global_maximums_SCD = {'ft1': 24, 'ft2': 4.9999873661037695, 'ft3': 4.9999873661037695, 'ft4': 9820.116081796354, 'ft5': 14245.935680974404, 
                                    'ft6': 4740.0, 'ft7': 357.0, 'ft8': 1.0, 'zero_count': 529, 'non_zero_count': 180}
    # Function to apply Min-Max Scaling
    def min_max_scale_RCF(self, value, feature):
        min_val = self.global_minimums_RCF[feature]
        max_val = self.global_maximums_RCF[feature]
        if max_val == min_val:
            return 0  # Handle division by zero edge case
        return (value - min_val) / (max_val - min_val)
    
    # Function to apply Min-Max Scaling
    def min_max_scale_SCD(self, value, feature):
        min_val = self.global_minimums_SCD[feature]
        max_val = self.global_maximums_SCD[feature]
        if max_val == min_val:
            return 0  # Handle division by zero edge case
        return (value - min_val) / (max_val - min_val)

    def get_observation(self, agent: str, system_time: int, current_mode: int, time_to_breakdown_list: list[int]):
        obs_list = []
        if agent == 'RCF':
            ft1, ft2, ft3, ft4 = [], [], [], []
            for buffer in self.job_buffers.job_buffers:
                ft1.append(len(buffer))
                total_current_unit_tardiness_cost = sum(job.unitTardinessPenalty for job in buffer if system_time > job.dueDate)
                ft2.append(total_current_unit_tardiness_cost)
                ft3.append(total_current_unit_tardiness_cost / len(buffer) if len(buffer) != 0 else 0)        
                ft4.append((sum(job.dueDate - sum(job.operationTimes) - system_time for job in buffer) / len(buffer)) if len(buffer) != 0 else 0)

            # Store the raw features in the DataFrame
            new_rcf_row = pd.DataFrame({'ft1': [ft1], 'ft2': [ft2], 'ft3': [ft3], 'ft4': [ft4], 'time_to_break': [time_to_breakdown_list]})
            self.rcf_features_df = pd.concat([self.rcf_features_df, new_rcf_row], ignore_index=True)

            # Iterate through each feature and calculate statistics
            features = [ft1, ft2, ft3, ft4]

            # Feature names corresponding to the input list order
            feature_names = ['ft1', 'ft2', 'ft3', 'ft4']

            # Apply Min-Max Scaling to each list in the input features
            scaled_features = []
            for feature, values in zip(feature_names, features):
                # Apply scaling to each value in the feature's list
                scaled_values = [self.min_max_scale_RCF(val, feature) for val in values]
                scaled_features.append(scaled_values)

            for idx, feature in enumerate(scaled_features):
                maximum = max(feature)
                minimum = min(feature)
                average = statistics.mean(feature)
                stdev = statistics.stdev(feature)
                obs_list.extend([maximum, minimum, average, stdev])

            # --- (3) Ajout du time_to_breakdown_list ---
            # a) Min-Max scale sur chaque temps avant la panne
            scaled_ttb = [self.min_max_scale_RCF(ttb, "time_to_break") for ttb in time_to_breakdown_list]

            # b) Agrégation statistique (max, min, mean, stdev)
            max_ttb = max(scaled_ttb)
            min_ttb = min(scaled_ttb)
            mean_ttb = statistics.mean(scaled_ttb)
            stdev_ttb = statistics.stdev(scaled_ttb) if len(scaled_ttb) > 1 else 0

            # c) On ajoute ces 4 stats à obs_list
            obs_list.extend([max_ttb, min_ttb, mean_ttb, stdev_ttb])

                
            # obs_list.extend([0] * 15)
            
        if agent == 'SCD':
            ft2, ft3, ft4, ft5, ft6, ft7, ft8 = [], [], [], [], [], [], []
            current_buffer = self.job_buffers.job_buffers[current_mode]
            ft1 = len(current_buffer)
            # If the current buffer is empty, set obs_list to zeros
            if ft1 == 0:
                obs_list.extend([0] * 31)  # Assuming there are 29 features, including ft1 and others
                return np.array(obs_list, dtype=np.float64)

            for job in current_buffer:
                ft2.append([job.unitTardinessPenalty if system_time > job.dueDate else 0 for job in current_buffer])
                ft3.append([job.unitTardinessPenalty for job in current_buffer])
                ft4.append(job.dueDate - sum(job.operationTimes) - system_time)
                ft5.append(job.dueDate)
                ft6.append(job.arrivingTime)
                ft7.append(sum(job.operationTimes))
                estimated_utilisation_rate = 1 - (self.calcul_estimated_wait_time(job, current_mode) / sum(job.operationTimes))
                ft8.append(estimated_utilisation_rate)

            # Convert ft2 and ft3 to flat lists as needed (since they are lists of lists after the above change)
            ft2 = [item for sublist in ft2 for item in sublist]
            ft3 = [item for sublist in ft3 for item in sublist]

            # Store the raw features in the DataFrame
            new_scd_row = pd.DataFrame({'ft1': [ft1], 'ft2': [ft2], 'ft3': [ft3], 'ft4': [ft4], 'ft5': [ft5], 'ft6': [ft6], 'ft7': [ft7], 'ft8': [ft8]})
            self.scd_features_df = pd.concat([self.scd_features_df, new_scd_row], ignore_index=True)

            # Iterate through each feature and calculate statistics
            features = [ft2, ft3, ft4, ft5, ft6, ft7, ft8]

            # Feature names corresponding to the input lists
            feature_names = ['ft2', 'ft3', 'ft4', 'ft5', 'ft6', 'ft7', 'ft8']

            # Apply Min-Max Scaling to the lists of features
            scaled_features = [
                [self.min_max_scale_SCD(val, feature) for val in values]
                for feature, values in zip(feature_names, features)
            ]
            scaled_ft1 = self.min_max_scale_SCD(ft1, 'ft1')
            obs_list.append(scaled_ft1)
            for idx, feature in enumerate(scaled_features):
                maximum = max(feature)
                minimum = min(feature)
                average = statistics.mean(feature)
            # Check if there are at least two data points before calculating standard deviation
                if len(feature) > 1:
                    stdev = statistics.stdev(feature)
                else:
                    stdev = 0  # Assign a default value (e.g., 0 or None) if stdev cannot be computed

                obs_list.extend([maximum, minimum, average, stdev])
            
            # Count the number of zeros (both 0 and 0.0)
            zero_count_ft2 = sum(1 for x in ft2 if x == 0)
            scaled_zero_count_ft2 = self.min_max_scale_SCD(zero_count_ft2, 'zero_count')
            # Count the number of non-zero values
            non_zero_count_ft2 = len(ft2) - zero_count_ft2
            scaled_non_zero_count_ft2 = self.min_max_scale_SCD(non_zero_count_ft2, 'non_zero_count')
            obs_list.extend([scaled_zero_count_ft2, scaled_non_zero_count_ft2])
        return np.array(obs_list, dtype=np.float64)

    def generate_reconfiguration(self, strategy: int, system_time: int, buffer_off_index_list: list[int]) -> int:
        """
        Generate the reconfiguration decision based on the selected strategy.
        """
        self.all_reconfigurations += 1

        if strategy == 0:
            total_unit_tardiness_for_all_buffers = []
            total_unit_tardiness_for_buffers_not_blocked = []
            for buffer_index, buffer_i in enumerate(self.job_buffers.job_buffers):
                all_val = float('-inf')
                not_blocked_val = float('-inf')
                if len(buffer_i) > 0:
                    total_tardiness = sum(job.calculate_tardiness(system_time) for job in buffer_i)
                    all_val = total_tardiness
                    if buffer_index not in buffer_off_index_list:
                        not_blocked_val = total_tardiness
                total_unit_tardiness_for_all_buffers.append(all_val)
                total_unit_tardiness_for_buffers_not_blocked.append(not_blocked_val)

            selected_index = total_unit_tardiness_for_buffers_not_blocked.index(
                max(total_unit_tardiness_for_buffers_not_blocked)
            )
            selected_index_from_all_buffers = total_unit_tardiness_for_all_buffers.index(
                max(total_unit_tardiness_for_all_buffers)
            )

        elif strategy == 1:
            avg_tardiness_all_buffers = []
            avg_tardiness_not_blocked = []
            for buffer_index, buffer_i in enumerate(self.job_buffers.job_buffers):
                all_val = float('-inf')
                not_blocked_val = float('-inf')
                if len(buffer_i) > 0:
                    total_tardiness = sum(job.calculate_tardiness(system_time) for job in buffer_i)
                    avg_tardiness = total_tardiness / len(buffer_i)
                    all_val = avg_tardiness
                    if buffer_index not in buffer_off_index_list:
                        not_blocked_val = avg_tardiness
                avg_tardiness_all_buffers.append(all_val)
                avg_tardiness_not_blocked.append(not_blocked_val)

            selected_index = avg_tardiness_not_blocked.index(max(avg_tardiness_not_blocked))
            selected_index_from_all_buffers = avg_tardiness_all_buffers.index(max(avg_tardiness_all_buffers))

        elif strategy == 2:
            num_jobs_all_buffers = []
            num_jobs_not_blocked = []
            for buffer_index, buffer_i in enumerate(self.job_buffers.job_buffers):
                all_val = float('-inf')
                not_blocked_val = float('-inf')
                if len(buffer_i) > 0:
                    num_jobs = len(buffer_i)
                    all_val = num_jobs
                    if buffer_index not in buffer_off_index_list:
                        not_blocked_val = num_jobs
                num_jobs_all_buffers.append(all_val)
                num_jobs_not_blocked.append(not_blocked_val)

            selected_index = num_jobs_not_blocked.index(max(num_jobs_not_blocked))
            selected_index_from_all_buffers = num_jobs_all_buffers.index(max(num_jobs_all_buffers))

        elif strategy == 3:
            avg_safe_time_all_buffers = []
            avg_safe_time_not_blocked = []
            for buffer_index, buffer_i in enumerate(self.job_buffers.job_buffers):
                all_val = float('inf')
                not_blocked_val = float('inf')
                if len(buffer_i) > 0:
                    total_safe_time = sum(job.dueDate - sum(job.operationTimes) - system_time for job in buffer_i)
                    avg_safe = total_safe_time / len(buffer_i)
                    all_val = avg_safe
                    if buffer_index not in buffer_off_index_list:
                        not_blocked_val = avg_safe
                avg_safe_time_all_buffers.append(all_val)
                avg_safe_time_not_blocked.append(not_blocked_val)

            selected_index = avg_safe_time_not_blocked.index(min(avg_safe_time_not_blocked))
            selected_index_from_all_buffers = avg_safe_time_all_buffers.index(min(avg_safe_time_all_buffers))

        else:
            raise ValueError("Invalid strategy provided. Choose between 0 and 3.")

        if selected_index_from_all_buffers in buffer_off_index_list:
            self.buffer_selected_blocked += 1
            
        return selected_index
    def generate_scheduling(self, strategy: int, current_mode: int, system_time: int) -> int:
        """
        Select a job from the current buffer based on the given scheduling strategy.

        Parameters:
        ----------
        strategy : int
            The scheduling strategy to be applied.
        current_mode : int
            The index of the current production mode.
        system_time : int
            The current system time used to calculate tardiness, safe time, or estimated utilization rate.

        Returns:
        -------
        int
            The index of the selected job within the current buffer, based on the chosen strategy.
        """
        # Select the buffer of the current mode
        current_buffer = self.job_buffers.job_buffers[current_mode]
        
        # Select the job with the maximum tardiness.
        if strategy == 0:
            tardiness_all_jobs = []
            for job in current_buffer:
                tardiness = job.calculate_tardiness(system_time)
                tardiness_all_jobs.append(tardiness)
            selected_index = tardiness_all_jobs.index(max(tardiness_all_jobs))
            return selected_index
        
        # Select the job with the maximum unit tardiness penalty.
        if strategy == 1:
            unit_tardiness_all_jobs = [job.unitTardinessPenalty for job in current_buffer]

            selected_index = unit_tardiness_all_jobs.index(max(unit_tardiness_all_jobs))
            return selected_index

        # Select the job with the minimum safe time.
        if strategy == 2:
            safe_time_all_jobs = []
            for job in current_buffer:
                safe_time = job.dueDate - sum(job.operationTimes) - system_time
                safe_time_all_jobs.append(safe_time)
            selected_index = safe_time_all_jobs.index(min(safe_time_all_jobs))
            return selected_index

        # Select the job with the earliest due date.
        if strategy == 3:
            due_date_all_jobs = [job.dueDate for job in current_buffer]
            selected_index = due_date_all_jobs.index(min(due_date_all_jobs))
            return selected_index

        # Select the job with the earliest arriving time.
        if strategy == 4:
            arriving_time_all_jobs = [job.arrivingTime for job in current_buffer]

            selected_index = arriving_time_all_jobs.index(min(arriving_time_all_jobs))
            return selected_index

        # Select the job with the shortest total operation time.
        if strategy == 5:
            operation_time_all_jobs = [sum(job.operationTimes) for job in current_buffer]
          
            selected_index = operation_time_all_jobs.index(min(operation_time_all_jobs))
            return selected_index

        # Select the job with the longest total operation time.
        if strategy == 6:
            operation_time_all_jobs = [sum(job.operationTimes) for job in current_buffer]
          
            selected_index = operation_time_all_jobs.index(max(operation_time_all_jobs))
            return selected_index

        # Select the job with the highest estimated utilization rate.
        if strategy == 7:
            estimated_utilisation_rate_all_jobs = []
            for job in current_buffer:
                estimated_utilisation_rate = 1 - (self.calcul_estimated_wait_time(job, current_mode) / sum(job.operationTimes))
                estimated_utilisation_rate_all_jobs.append(estimated_utilisation_rate)
            selected_index = estimated_utilisation_rate_all_jobs.index(max(estimated_utilisation_rate_all_jobs))
            return selected_index
        # Invalid strategy
        raise ValueError("Invalid strategy provided. Choose between 0 and 7.")

    def calcul_estimated_wait_time(self, job: Job, current_mode: int) -> float:
        """
        Calculate the estimated wait time for a job on all machines.

        Parameters:
        -----------
        job : Job
            The job for which we are calculating the estimated wait time.
        current_mode : int
            The mode of the current system.
       
        Returns:
        --------
        float
            The estimated wait time for the job on all machines.
        """
        estimated_wait_time = 0
        # Step 1: Get the machine from the device layer
        for machine_i in self.device_layer.machines:
            machine_id = machine_i.index

            # Step 2: Use the machine's available_time
            available_time = machine_i.available_time

            # Step 3: Calculate the job's ready time
            if machine_id == 0:
                # First machine, ready time is the job's arrival time
                ready_time = job.arrivingTime
            else:
                # Subsequent machines, calculate the cumulative processing time of the job on all previous machines
                ready_time = job.arrivingTime  # Start with the arrival time
                for prev_machine_id in range(machine_id):
                    ready_time += job.get_operation_time(prev_machine_id)  # Add operation times from previous machines

            # Step 4: Calculate the wait time
            estimated_wait_time += max(0, available_time - ready_time)

        return estimated_wait_time

    def compute_completion_times(self, job: Job, system_time: int) -> List:

        """
        Compute the completion times of a job across all machines in the system.

        Parameters:
        ----------
        job : Job
            The job for which completion times are being computed. This job contains relevant information such as 
            the arrival time and operation times for each machine.
        system_time : int
            The current system time, used to adjust the start time of job processing.

        Returns:
        -------
        List[int]
            A list of completion times for the job on each machine. The length of the list equals the number of machines 
            in the system.
        """
        # Initialize completion time array for each machine
        completion_times = [0] * len(self.device_layer.machines)
        
        for i in range(len(self.device_layer.machines)):

            if i == 0:
                # For the first machine, consider the system time, machine availability, and job arrival time
                start_time = system_time
            else:
                # For subsequent machines, consider the completion time on the previous machine and machine availability
                start_time = max(completion_times[i-1], self.device_layer.machines[i].available_time)

            # Add processing time for the job on the current machine
            completion_times[i] = start_time + job.get_operation_time(i)
        
        return completion_times
    
    def save_features(self):
        # Generate a random prefix for the file names
        prefix = ''.join(random.choices(string.ascii_letters + string.digits, k=8))

        # Save the RCF features DataFrame
        rcf_filename = f'RCF_features_for_generated_data_add_time_to_break_feature/RCF_features_{prefix}.csv'
        self.rcf_features_df.to_csv(rcf_filename, index=False)

        # Save the SCD features DataFrame
        scd_filename = f'SCD_features_for_generated_data_add_time_to_break_feature/SCD_features_{prefix}.csv'
        self.scd_features_df.to_csv(scd_filename, index=False)
    
    def __str__(self):
        summary = []

        # Basic info about the job buffers
        summary.append("Job Buffers:")
        for buffer_index, buffer in enumerate(self.job_buffers.job_buffers):
            buffer_summary = [f"Buffer {buffer_index} - {len(buffer)} jobs:"]
            for job in buffer:
                job_info = (
                    f"  Job ID: {job.id}, Arrival: {job.arrivingTime}, Due Date: {job.dueDate}, "
                    f"Tardiness Penalty: {job.unitTardinessPenalty}, Mode: {job.mode}, "
                    f"Processing Times: {job.operationTimes}, Completion Times: {job.completion_times}"
                )
                buffer_summary.append(job_info)
            summary.append("\n".join(buffer_summary))

        # Detailed information about work-in-progress jobs
        summary.append("\nWork-in-Progress Jobs:")
        if self.work_in_progress_jobs:
            for job in self.work_in_progress_jobs:
                job_info = (
                    f"  Job ID: {job.id}, Arrival: {job.arrivingTime}, Due Date: {job.dueDate}, "
                    f"Tardiness Penalty: {job.unitTardinessPenalty}, Mode: {job.mode}, "
                    f"Processing Times: {job.operationTimes}, Completion Times: {job.completion_times}"
                )
                summary.append(job_info)
        else:
            summary.append("  No jobs in progress.")

        # Detailed information about finished jobs
        summary.append("\nFinished Jobs:")
        if self.finished_jobs:
            for job in self.finished_jobs:
                job_info = (
                    f"  Job ID: {job.id}, Arrival: {job.arrivingTime}, Due Date: {job.dueDate}, "
                    f"Tardiness Penalty: {job.unitTardinessPenalty}, Mode: {job.mode}, "
                    f"Processing Times: {job.operationTimes}, Completion Times: {job.completion_times}"
                )
                summary.append(job_info)
        else:
            summary.append("  No finished jobs.")

        # Device layer information
        summary.append("Device Layer Information:")
        for i, machine in enumerate(self.device_layer.machines):
            summary.append(f"  Machine {i}: Mode = {machine.currentMode}, Available Time = {machine.available_time}")
        
        # Combine all parts into a single string
        return "\n".join(summary)