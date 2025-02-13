import random
import numpy as np
import pandas as pd
from tqdm import tqdm

# Parameter settings for production configurations
NUM_JOBS = [50, 80, 100, 120, 150]
NUM_MACHINES = [3, 4, 6, 8]
NUM_MODES = [3, 4, 6, 8]
P_INIT = 0.1  # Proportion of initial jobs
AVG_ARRIVAL_RATE = 25  # Average arrival time between successive jobs
PROCESSING_TIME_RANGE = (1, 50)  # Processing time of a job on a machine
SETUP_TIME = 60  # Setup time for reconfiguration
UNIT_TARDINESS_COST_RANGE = (0, 5)

# Generate a set of instances
def generate_instances(num_instances, filename):
    instances = []
    instance_metadata = []
    start_idx = 0
    instance_id = 1
    
    # Iterate over each combination of NUM_JOBS, NUM_MACHINES, and NUM_MODES
    for n in tqdm(NUM_JOBS, desc="Generating instances for job configurations"):
        for m in NUM_MACHINES:
            for x in NUM_MODES:
                for _ in range(num_instances):  # Generate instances for each combination
                    # Initial jobs arriving at time zero
                    n_init = max(int(n * P_INIT), 3)
                    interval_time_between_two_succ_jobs = np.random.poisson(AVG_ARRIVAL_RATE, n - n_init)
                    arrival_times = np.cumsum(interval_time_between_two_succ_jobs).tolist()
                    arrival_times = [0] * n_init + arrival_times
                    
                    # Generate processing times and tardiness costs
                    processing_times = [[random.randint(*PROCESSING_TIME_RANGE) for _ in range(m)] for _ in range(n)]
                    tardiness_costs = [random.uniform(*UNIT_TARDINESS_COST_RANGE) for _ in range(n)]
                    production_modes = [random.randint(0, x - 1) for _ in range(n)]
                    
                    # Initialize CP (cumulative processing time) with processing times of jobs arriving at t = 0
                    CP = sum([sum(pt) for pt in processing_times[:n_init]])
                    TF = 0.1
                    RDD = 0.1
                    
                    # Generate due dates for each job
                    due_dates = []
                    for i in range(n):
                        if i < n_init:
                            due_date = random.uniform(CP * (1 - TF - (RDD / 2)), CP * (1 - TF + (RDD / 2)))
                        else:
                            interval_time = interval_time_between_two_succ_jobs[i - n_init]
                            CP += sum(processing_times[i]) + interval_time
                            due_date = random.uniform(CP * (1 - TF - (RDD / 2)), CP * (1 - TF + (RDD / 2)))
                        due_dates.append(due_date)
                    
                    # Create a DataFrame for visualization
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
    
    # Save metadata and all instances to CSV files
    all_inst_pd.to_csv(f'{filename}_metadata.csv', index=False)
    all_instances.to_csv(f'{filename}.csv', index=False)
    
    return all_inst_pd, all_instances

# Génération des instances d'entraînement
train_metadata, train_instances = generate_instances(80, "instances/80_train_instance_per_type")

# Génération des instances de test
test_metadata, test_instances = generate_instances(20, "instances/20_test_instance_per_type")
