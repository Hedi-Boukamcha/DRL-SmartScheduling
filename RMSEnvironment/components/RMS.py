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

        self.global_minimums_RCF = {'ft1': 0, 'ft2': 0, 'ft3': 0, 'ft4': -7142.0}
        self.global_maximums_RCF = {'ft1': 41, 'ft2': 83.720458984375, 'ft3': 4.82421875, 'ft4': 2424.0}
        # DataFrames to store the features for RCF and SCD
        self.rcf_features_df = pd.DataFrame(columns=['ft1', 'ft2', 'ft3', 'ft4'])
        self.scd_features_df = pd.DataFrame(columns=['ft1', 'ft2', 'ft3', 'ft4', 'ft5', 'ft6', 'ft7', 'ft8'])

        self.global_minimums_SCD = {'ft1': 1, 'ft2': 0, 'ft3': 0.0006718635559082, 'ft4': -8813.0, 'ft5': 314.0, 'ft6': 0.0, 'ft7': 19.0, 'ft8': -1139.8846153846155, 'zero_count': 0, 'non_zero_count': 0}
        self.global_maximums_SCD = {'ft1': 42, 'ft2': 4.98828125, 'ft3': 4.98828125, 'ft4': 2746.0, 'ft5': 5956.0, 'ft6': 3394.0, 'ft7': 303.0, 'ft8': 1.0, 'zero_count': 975, 'non_zero_count': 1394}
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

    def get_observation(self, agent: str, system_time: int, current_mode: int):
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
            new_rcf_row = pd.DataFrame({'ft1': [ft1], 'ft2': [ft2], 'ft3': [ft3], 'ft4': [ft4]})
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
            
            # obs_list.extend([0] * 15)
            
        if agent == 'SCD':
            ft2, ft3, ft4, ft5, ft6, ft7, ft8 = [], [], [], [], [], [], []
            current_buffer = self.job_buffers.job_buffers[current_mode]
            ft1 = len(current_buffer)
            # If the current buffer is empty, set obs_list to zeros
            if ft1 == 0:
                obs_list.extend([0] * 31)  # Assuming there are 29 features, including ft1 and others
                return np.array(obs_list)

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

        Parameters:
        ----------
        strategy : int
            The strategy to use for reconfiguration.
        system_time : int
            The current system time used to calculate tardiness or safe time of jobs.
        buffer_off_index_list : list[int]
            A list of buffer indices that are currently off and should not be considered.

        Returns:
        -------
        int
            The index of the buffer that requires reconfiguration based on the selected strategy.
        """
        self.all_reconfigurations = self.all_reconfigurations + 1
        # Selects the buffer with the highest total tardiness across all jobs.
        if strategy == 0:
            total_unit_tardiness_for_all_buffers = []
            for buffer_index, buffer_i in enumerate(self.job_buffers.job_buffers):
                if buffer_index in buffer_off_index_list or len(buffer_i) == 0:
                    total_unit_tardiness_for_all_buffers.append(float('-inf'))
                    continue

                total_unit_tardiness_for_buffer_i = 0
                for job in buffer_i:
                    tardiness = job.calculate_tardiness(system_time)
                    total_unit_tardiness_for_buffer_i += tardiness
                total_unit_tardiness_for_all_buffers.append(total_unit_tardiness_for_buffer_i)

            selected_index = total_unit_tardiness_for_all_buffers.index(max(total_unit_tardiness_for_all_buffers))
            if selected_index in buffer_off_index_list:
                self.buffer_selected_blocked = self.buffer_selected_blocked +1
            return selected_index

        # Selects the buffer with the highest average tardiness.
        if strategy == 1:
            avg_total_unit_tardiness_for_all_buffers = []
            for buffer_index, buffer_i in enumerate(self.job_buffers.job_buffers):
                if buffer_index in buffer_off_index_list or len(buffer_i) == 0:
                    avg_total_unit_tardiness_for_all_buffers.append(float('-inf'))
                    continue

                avg_total_unit_tardiness_for_buffer_i = 0
                for job in buffer_i:
                    tardiness = job.calculate_tardiness(system_time)
                    avg_total_unit_tardiness_for_buffer_i += tardiness
                average_tardiness = (avg_total_unit_tardiness_for_buffer_i / len(buffer_i)) if len(buffer_i) != 0 else 0
                avg_total_unit_tardiness_for_all_buffers.append(average_tardiness)

            selected_index = avg_total_unit_tardiness_for_all_buffers.index(max(avg_total_unit_tardiness_for_all_buffers))
            if selected_index in buffer_off_index_list:
                self.buffer_selected_blocked = self.buffer_selected_blocked +1
            return selected_index

        # Selects the buffer with the largest number of jobs.
        if strategy == 2:
            number_job_for_all_buffers = []
            for buffer_index, buffer_i in enumerate(self.job_buffers.job_buffers):
                if buffer_index in buffer_off_index_list or len(buffer_i) == 0:
                    number_job_for_all_buffers.append(float('-inf'))
                    continue

                number_job_for_all_buffers.append(len(buffer_i))

            selected_index = number_job_for_all_buffers.index(max(number_job_for_all_buffers))
            if selected_index in buffer_off_index_list:
                self.buffer_selected_blocked = self.buffer_selected_blocked +1
            return selected_index

        # Selects the buffer with the least remaining safe time.
        if strategy == 3:
            avg_total_safe_time_for_all_buffers = []
            for buffer_index, buffer_i in enumerate(self.job_buffers.job_buffers):
                if buffer_index in buffer_off_index_list or len(buffer_i) == 0:
                    avg_total_safe_time_for_all_buffers.append(float('inf'))
                    continue

                avg_total_safe_time_for_buffer_i = 0
                for job in buffer_i:
                    safe_time = job.dueDate - sum(job.operationTimes) - system_time
                    avg_total_safe_time_for_buffer_i += safe_time
                average_safe_time = (avg_total_safe_time_for_buffer_i / len(buffer_i)) if len(buffer_i) != 0 else float('inf')
                avg_total_safe_time_for_all_buffers.append(average_safe_time)

            selected_index = avg_total_safe_time_for_all_buffers.index(min(avg_total_safe_time_for_all_buffers))
            if selected_index in buffer_off_index_list:
                self.buffer_selected_blocked = self.buffer_selected_blocked +1
            return selected_index

        # If an invalid strategy is provided
        raise ValueError("Invalid strategy provided. Choose between 0 and 3.")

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
        rcf_filename = f'/home/wael/myprojects/pettingZooTuto/SCD_features/RCF_features_{prefix}.csv'
        self.rcf_features_df.to_csv(rcf_filename, index=False)

        # Save the SCD features DataFrame
        scd_filename = f'/home/wael/myprojects/pettingZooTuto/RCF_features/SCD_features_{prefix}.csv'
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