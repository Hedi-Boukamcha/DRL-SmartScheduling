import random
import numpy as np
import pandas as pd

# Définition des combinaisons spécifiques à générer
INSTANCE_CONFIGS = [
    (150,8,4), (100,8,3), (120,8,4)
]

NUM_TRAIN_INSTANCES = 10  # Nombre d'instances par configuration pour l'entraînement
NUM_TEST_INSTANCES = 5    # Nombre d'instances par configuration pour le test
P_INIT = 0.1  # Proportion des jobs initiaux
AVG_ARRIVAL_RATE = 25  # Intervalle moyen d'arrivée des jobs
PROCESSING_TIME_RANGE = (1, 50)  # Plage de temps de traitement
UNIT_TARDINESS_COST_RANGE = (0, 5)
TF = 0.1
RDD = 0.1

def generate_instances(instance_configs, num_instances, filename):
    instances = []
    instance_metadata = []
    start_idx = 0
    instance_id = 1
    
    for n, m, x in instance_configs:
        for _ in range(num_instances):
            n_init = max(int(n * P_INIT), 3)
            interval_time_between_two_succ_jobs = np.random.poisson(AVG_ARRIVAL_RATE, n - n_init)
            arrival_times = np.cumsum(interval_time_between_two_succ_jobs).tolist()
            arrival_times = [0] * n_init + arrival_times

            processing_times = [[random.randint(*PROCESSING_TIME_RANGE) for _ in range(m)] for _ in range(n)]
            tardiness_costs = [random.uniform(*UNIT_TARDINESS_COST_RANGE) for _ in range(n)]
            production_modes = [random.randint(0, x - 1) for _ in range(n)]
            
            CP = sum([sum(pt) for pt in processing_times[:n_init]])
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
            
            instances.append(df)
            end_idx = start_idx + len(df)
            instance_metadata.append([instance_id, n, m, x, start_idx, end_idx])
            start_idx = end_idx
            instance_id += 1
    
    all_instances = pd.concat(instances, keys=range(1, len(instances) + 1))
    all_inst_pd = pd.DataFrame(instance_metadata, columns=['instance_id', 'n', 'm', 'X', 'start', 'end'])
    
    all_inst_pd.to_csv(f'{filename}_metadata.csv', index=False)
    all_instances.to_csv(f'{filename}.csv', index=False)
    
    return all_inst_pd, all_instances

# Génération des instances d'entraînement
train_metadata, train_instances = generate_instances(INSTANCE_CONFIGS, NUM_TRAIN_INSTANCES, "instances/other_custom_performed_train_instances")

# Génération des instances de test
test_metadata, test_instances = generate_instances(INSTANCE_CONFIGS, NUM_TEST_INSTANCES, "instances/other_custom_performed_test_instances")
