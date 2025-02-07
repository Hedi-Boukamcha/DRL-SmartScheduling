import random
import numpy as np
import pandas as pd

# Parameter settings for production configurations
NUM_JOBS = [50, 80, 100, 120, 150]
NUM_MACHINES = [3, 4, 6, 8]
NUM_MODES = [3, 4, 6, 8]

# NUM_JOBS = [80]
# NUM_MACHINES = [6]
# NUM_MODES = [8]
# NUM_JOBS = [100]
# NUM_MACHINES = [6]
# NUM_MODES = [4]
P_INIT = 0.1  # Proportion of initial jobs
AVG_ARRIVAL_RATE = 25  # Average arrival time between successive jobs
PROCESSING_TIME_RANGE = (1, 50)  # Processing time of a job on a machine
SETUP_TIME = 60  # Setup time for reconfiguration
UNIT_TARDINESS_COST_RANGE = (0, 5)

# Generate a set of instances
def generate_instances(save_to_files=True):
    instances = []
    instance_metadata = []
    start_idx = 0
    instance_id = 1
    
    # Iterate over each combination of NUM_JOBS, NUM_MACHINES, and NUM_MODES
    for n in NUM_JOBS:
        for m in NUM_MACHINES:
            for x in NUM_MODES:
                for _ in range(120):  # Generate 10 instances for each combination
                    # Initial jobs arriving at time zero
                    n_init = max(int(n * P_INIT), 3)
                    interval_time_between_two_succ_jobs = np.random.poisson(AVG_ARRIVAL_RATE, n - n_init)
                    arrival_times = np.cumsum(interval_time_between_two_succ_jobs).tolist()
                    arrival_times = [0] * n_init + arrival_times

                    # Generate processing times and tardiness costs
                    processing_times = [[random.randint(*PROCESSING_TIME_RANGE) for _ in range(m)] for _ in range(n)]
                    tardiness_costs = [random.uniform(*UNIT_TARDINESS_COST_RANGE) for _ in range(n)]
                    production_modes = [random.randint(0, x - 1) for _ in range(n)]
                    
                    # Initialize CP (cumulative processing time) with processing times of jobs that arrive at t = 0
                    CP = sum([sum(pt) for pt in processing_times[:n_init]])
                    TF = 0.1
                    RDD = 0.1

                    # Generate due dates for each job
                    due_dates = []
                    for i in range(n):
                        if i < n_init:
                            # For initial jobs arriving at t = 0
                            due_date = random.uniform(CP * (1 - TF - (RDD / 2)), CP * (1 - TF + (RDD / 2)))
                        else:
                            # Update CP to include the current job's processing time and arrival interval
                            interval_time = interval_time_between_two_succ_jobs[i - n_init]
                            CP += sum(processing_times[i]) + interval_time
                            due_date = random.uniform(CP * (1 - TF - (RDD / 2)), CP * (1 - TF + (RDD / 2)))
                        due_dates.append(due_date)
                    
                    # Create a DataFrame for better visualization
                    df = pd.DataFrame({
                        'j': range(1, n + 1),
                        'arrival time': arrival_times,
                        'due date': due_dates,
                        'unit tardiness penalty': tardiness_costs,
                        'X': production_modes,
                    })
                    for i in range(m):
                        df[f'tij_M{i+1}'] = [pt[i] for pt in processing_times]

                    # Pad processing times for all machines up to the maximum number of machines
                    max_machines = max(NUM_MACHINES)
                    for i in range(m, max_machines):
                        df[f'tij_M{i+1}'] = [0 for _ in range(n)]

                    # Append DataFrame to instances list
                    instances.append(df)

                    # Add metadata for current instance
                    end_idx = start_idx + len(df)
                    instance_metadata.append([instance_id, n, m, x, start_idx, end_idx])
                    start_idx = end_idx
                    instance_id += 1

    # Generate and concatenate all instances into a single DataFrame
    all_instances = pd.concat(instances, keys=range(1, len(instances) + 1))

    # Create metadata DataFrame for all instances
    all_inst_pd = pd.DataFrame(instance_metadata, columns=['instance_id', 'n', 'm', 'X', 'start', 'end'])

    if save_to_files:
        # Save metadata and all instances to CSV files
        all_inst_pd.to_csv('All_test_Inst_pd_generated.csv', index=False)
        all_instances.to_csv('all_test_instances_generated.csv', index=False)
    
    return instances, all_inst_pd, all_instances

# Generate instances and save to files
instances, all_inst_pd, all_instances = generate_instances(save_to_files=True)



# def verify_due_dates(all_inst_pd_file, all_instances_file):
#     import pandas as pd
#     import random

#     # Load the data
#     all_inst_pd = pd.read_csv(all_inst_pd_file)
#     all_instances = pd.read_csv(all_instances_file)

#     TF = 0.1
#     RDD = 0.1


#     for _, row in all_inst_pd.iterrows():
#         instance_id = row['training instances']
#         start_idx = row['start']
#         end_idx = row['end']
#         n_init = int((end_idx - start_idx) * 0.1)
#         # Extract the corresponding instance data
#         instance_data = all_instances.loc[start_idx:end_idx-1]

#         CP = sum([sum(job[f'tij_M{j}'] for j in range(1, row['m'] + 1)) for _, job in instance_data.loc[start_idx:start_idx+n_init-1].iterrows() if job['arrival time'] == 0])
#         for i, job in instance_data.iterrows():
#             if job['arrival time'] == 0:
#                 # For initial jobs arriving at t = 0
#                 expected_min_due_date = CP * (1 - TF - (RDD / 2))
#                 expected_max_due_date = CP * (1 - TF + (RDD / 2))
#             else:
#                 CP += sum(job[f'tij_M{j}'] for j in range(1, row['m'] + 1))
#                 expected_min_due_date = CP * (1 - TF - (RDD / 2))
#                 expected_max_due_date = CP * (1 - TF + (RDD / 2))

#             if not (expected_min_due_date <= job['due date'] <= expected_max_due_date):
#                 print(f"Instance {instance_id}, Job {job['j']}: Due date {job['due date']} is not within expected range [{expected_min_due_date}, {expected_max_due_date}]")
#             else:
#                 print("good")
#     print("Verification complete.")

# verify_due_dates("/home/wael/myprojects/pettingZooTuto/train_instances.csv", "/home/wael/myprojects/pettingZooTuto/AllJobSet_pd.csv")