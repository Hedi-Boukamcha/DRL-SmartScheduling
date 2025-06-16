import random
import numpy as np
import pandas as pd
from tqdm import tqdm

# Parameter settings for production configurations
# NUM_JOBS = [50, 80, 100, 120, 150]
# NUM_MACHINES = [3, 4, 6, 8]
# NUM_MODES = [3, 4, 6, 8]
# P_INIT = 0.1  # Proportion of initial jobs
# ARRIVAL_RATES = [25, 35, 45, 60, 100]  # New list of arrival rates to iterate over
# # AVG_ARRIVAL_RATE = 25  # Average arrival time between successive jobs
# PROCESSING_TIME_RANGE = (1, 50)  # Processing time of a job on a machine
# SETUP_TIME = 60  # Setup time for reconfiguration
# UNIT_TARDINESS_COST_RANGE = (0, 5)

NUM_JOBS = [50, 80, 100, 120, 150]
NUM_MACHINES = [2, 10, 20]
NUM_MODES = [2, 10, 20]
P_INIT = 0.1  # Proportion of initial jobs
ARRIVAL_RATES = [10, 150, 200, 300]  # New list of arrival rates to iterate over
# AVG_ARRIVAL_RATE = 25  # Average arrival time between successive jobs
PROCESSING_TIME_RANGE = (1, 50)  # Processing time of a job on a machine
SETUP_TIME = 60  # Setup time for reconfiguration
UNIT_TARDINESS_COST_RANGE = (0, 5)

def generate_instances(num_instances, filename):
    instances = []
    instance_metadata = []
    start_idx = 0
    instance_id = 1

    for n in tqdm(NUM_JOBS, desc="Generating instances for job configurations"):
        for m in NUM_MACHINES:
            for x in NUM_MODES:
                for AVG_ARRIVAL_RATE in ARRIVAL_RATES:
                    for nb_f in range(5):
                        nb_e = '-'  # Only nb_f is active
                        for _ in range(num_instances):
                            # === JOB GENERATION ===
                            n_init = max(int(n * P_INIT), 3)
                            interval_time_between_two_succ_jobs = np.random.poisson(AVG_ARRIVAL_RATE, n - n_init)
                            arrival_times = np.cumsum(interval_time_between_two_succ_jobs).tolist()
                            arrival_times = [0] * n_init + arrival_times

                            processing_times = [[random.randint(*PROCESSING_TIME_RANGE) for _ in range(m)] for _ in range(n)]
                            tardiness_costs = [random.uniform(*UNIT_TARDINESS_COST_RANGE) for _ in range(n)]
                            production_modes = [random.randint(0, x - 1) for _ in range(n)]

                            CP = sum([sum(pt) for pt in processing_times[:n_init]])
                            TF, RDD = 0.1, 0.1
                            due_dates = []
                            for i in range(n):
                                if i < n_init:
                                    due_date = random.uniform(CP * (1 - TF - (RDD / 2)), CP * (1 - TF + (RDD / 2)))
                                else:
                                    interval_time = interval_time_between_two_succ_jobs[i - n_init]
                                    CP += sum(processing_times[i]) + interval_time
                                    due_date = random.uniform(CP * (1 - TF - (RDD / 2)), CP * (1 - TF + (RDD / 2)))
                                due_dates.append(due_date)

                            # === DATAFRAME BUILDING ===
                            df = pd.DataFrame({
                                'j': range(1, n + 1),
                                'arrival time': arrival_times,
                                'due date': due_dates,
                                'unit tardiness penalty': tardiness_costs,
                                'X': production_modes,
                            })
                            for i in range(m):
                                df[f'tij_M{i+1}'] = [pt[i] for pt in processing_times]

                            max_machines = max(NUM_MACHINES)
                            for i in range(m, max_machines):
                                df[f'tij_M{i+1}'] = [0 for _ in range(n)]

                            instances.append(df)
                            end_idx = start_idx + len(df)
                            instance_metadata.append([
                                instance_id, n, m, x, AVG_ARRIVAL_RATE, nb_f, nb_e, start_idx, end_idx
                            ])
                            start_idx = end_idx
                            instance_id += 1

                    for nb_e in range(5):
                        nb_f = '-'  # Only nb_e is active
                        for _ in range(num_instances):
                            # === Same instance generation logic (repeated) ===
                            n_init = max(int(n * P_INIT), 3)
                            interval_time_between_two_succ_jobs = np.random.poisson(AVG_ARRIVAL_RATE, n - n_init)
                            arrival_times = np.cumsum(interval_time_between_two_succ_jobs).tolist()
                            arrival_times = [0] * n_init + arrival_times

                            processing_times = [[random.randint(*PROCESSING_TIME_RANGE) for _ in range(m)] for _ in range(n)]
                            tardiness_costs = [random.uniform(*UNIT_TARDINESS_COST_RANGE) for _ in range(n)]
                            production_modes = [random.randint(0, x - 1) for _ in range(n)]

                            CP = sum([sum(pt) for pt in processing_times[:n_init]])
                            TF, RDD = 0.1, 0.1
                            due_dates = []
                            for i in range(n):
                                if i < n_init:
                                    due_date = random.uniform(CP * (1 - TF - (RDD / 2)), CP * (1 - TF + (RDD / 2)))
                                else:
                                    interval_time = interval_time_between_two_succ_jobs[i - n_init]
                                    CP += sum(processing_times[i]) + interval_time
                                    due_date = random.uniform(CP * (1 - TF - (RDD / 2)), CP * (1 - TF + (RDD / 2)))
                                due_dates.append(due_date)

                            df = pd.DataFrame({
                                'j': range(1, n + 1),
                                'arrival time': arrival_times,
                                'due date': due_dates,
                                'unit tardiness penalty': tardiness_costs,
                                'X': production_modes,
                            })
                            for i in range(m):
                                df[f'tij_M{i+1}'] = [pt[i] for pt in processing_times]
                            max_machines = max(NUM_MACHINES)
                            for i in range(m, max_machines):
                                df[f'tij_M{i+1}'] = [0 for _ in range(n)]

                            instances.append(df)
                            end_idx = start_idx + len(df)
                            instance_metadata.append([
                                instance_id, n, m, x, AVG_ARRIVAL_RATE, nb_f, nb_e, start_idx, end_idx
                            ])
                            start_idx = end_idx
                            instance_id += 1

    # Concatenate and export
    all_instances = pd.concat(instances, keys=range(1, len(instances) + 1))
    all_inst_pd = pd.DataFrame(instance_metadata, columns=[
        'instance_id', 'n', 'm', 'X', 'arrival_rate', 'nb_f', 'nb_e', 'start', 'end'
    ])
    all_inst_pd.to_csv(f'{filename}_metadata.csv', index=False)
    all_instances.to_csv(f'{filename}.csv', index=False)

    return all_inst_pd, all_instances


# Génération des instances d'entraînement
# train_metadata, train_instances = generate_instances(10, "new_instances/10_train_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e")

# Génération des instances de test
test_metadata, test_instances = generate_instances(2, "new_instances/2_extreme_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e")
