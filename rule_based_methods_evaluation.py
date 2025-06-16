import csv
import itertools
from RMSEnvironment.env import RMS_env
from tqdm import tqdm
import numpy as np

# Define legends for actions
rcf_action_legend = {
    "A1": "Select the production mode with the largest total unit tardiness cost",
    "A2": "Select the production mode with the largest average unit tardiness cost",
    "A3": "Select the production mode with the largest number of jobs in buffer",
    "A4": "Select the production mode with the minimum average safe time"
}

scd_action_legend = {
    "A1": "Select the job with the maximum unit tardiness cost",
    "A2": "Select the job with the maximum tardiness cost factor",
    "A3": "Select the job with the minimum safe time",
    "A4": "Select the job with the earliest due date",
    "A5": "Select the job using First-In-First-Out (FIFO) strategy",
    "A6": "Select the job with the shortest processing time (SPT)",
    "A7": "Select the job with the longest processing time (LPT)",
    "A8": "Select the job with the highest estimated utilization rate (u'j)"
}

# Define the rule indices for RCF and SCD
rcf_rule_indices = list(range(len(rcf_action_legend)))  # 0 to 3 (A1 to A4)
scd_rule_indices = list(range(len(scd_action_legend)))  # 0 to 7 (A1 to A8)

# Define all combinations of RCF and SCD rules
rule_combinations = list(itertools.product(rcf_rule_indices, scd_rule_indices))

# Prepare to store the results
results = []

# Iterate over all combinations of RCF and SCD rules
for rcf_rule, scd_rule in tqdm(rule_combinations, desc="Evaluating rule combinations"):
    # Initialize environment
    env = RMS_env.env(
                instances_data_path='new_instances/2_extreme_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv',
                setupTime=60,
                job_list_path="new_instances/2_extreme_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e.csv",
                breakdown_on=True,
                delay_percentage=10, 
                delta_percentage=5, 
                fraction=20,
                csv_file_name_of_final_system_time="final_system_times_3600_extreme_instances.csv",
            )
    total_tardiness_cost = []
    # Run evaluation for 24 episodes
    for _ in tqdm(range(3600)):
        env.reset(seed=42)
        for agent in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            if termination or truncation:
                action = None
            else:
                mask = observation["action_mask"]  # Get the action mask
                # feasible_actions = np.where(mask == 1)[0]  # Find feasible actions
                
                # Choose action based on rule
                if agent == "RCF":
                    # if rcf_rule in feasible_actions:
                    action = rcf_rule  # Use the rule if it is allowed
                elif agent == "SCD":
                    action = scd_rule  # Use the rule if it is allowed

            env.step(action)
        env.close()
        total_tardiness_cost.append(env.total_tardiness_cost)

    # Calculate average tardiness cost for this combination
    avg_tardiness_cost = sum(total_tardiness_cost) / len(total_tardiness_cost)
    print(
        f"RCF_rule: A{rcf_rule + 1}",
        f"SCD_rule: A{scd_rule + 1}",
        f"Average_Tardiness_Cost: {avg_tardiness_cost}"
    )

    # Store the result for this combination
    results.append({
        "RCF_rule": f"A{rcf_rule + 1}",
        "SCD_rule": f"A{scd_rule + 1}",
        "Average_Tardiness_Cost": avg_tardiness_cost
    })

# Write the results to a CSV file for reporting
output_csv_path = "comparison/rules_based_for_2_extereme_test_dataset.csv"
with open(output_csv_path, mode='w', newline='') as csv_file:
    fieldnames = ["RCF_rule", "SCD_rule", "Average_Tardiness_Cost"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    
    writer.writeheader()
    for result in results:
        writer.writerow(result)

print(f"Results saved to {output_csv_path}")
