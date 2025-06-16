# import os
# import glob
# import pandas as pd
# import ast
# from tqdm import tqdm
# param = "RCF"


# # Define the folder path
# folder_path = 'SCD_features_for_generated_data_add_time_to_break_feature'

# # List of all features to process
# features = ['ft1', 'ft2', 'ft3', 'ft4', 'ft5', 'ft6', 'ft7', 'ft8']
# additional_features = ['zero_count', 'non_zero_count']
# all_features = features + additional_features

# # Initialize dictionaries to store global min and max
# global_min = {feature: float('inf') for feature in all_features}
# global_max = {feature: float('-inf') for feature in all_features}

# # Get list of CSV files
# csv_files = glob.glob(os.path.join(folder_path, 'SCD_features_*.csv'))

# # Process each file
# for file_path in tqdm(csv_files, desc="Processing Files"):
#     df = pd.read_csv(file_path)
    
#     # Process each row
#     for _, row in df.iterrows():
#         # Initialize file-level minima/maxima
#         file_min = {feature: float('inf') for feature in all_features}
#         file_max = {feature: float('-inf') for feature in all_features}
        
#         # Process ft1 (single value)
#         ft1_val = row['ft1']
#         file_min['ft1'] = min(file_min['ft1'], ft1_val)
#         file_max['ft1'] = max(file_max['ft1'], ft1_val)
        
#         # Process list features (ft2-ft8)
#         for feature in features[1:]:  # Skip ft1
#             value_list = ast.literal_eval(row[feature])
            
#             # Handle zero/non-zero counts for ft2
#             if feature == 'ft2':
#                 zero_count = value_list.count(0)
#                 non_zero_count = len(value_list) - zero_count
#                 file_min['zero_count'] = min(file_min['zero_count'], zero_count)
#                 file_max['zero_count'] = max(file_max['zero_count'], zero_count)
#                 file_min['non_zero_count'] = min(file_min['non_zero_count'], non_zero_count)
#                 file_max['non_zero_count'] = max(file_max['non_zero_count'], non_zero_count)
            
#             # Calculate list statistics
#             list_min = min(value_list)
#             list_max = max(value_list)
#             file_min[feature] = min(file_min[feature], list_min)
#             file_max[feature] = max(file_max[feature], list_max)
        
#         # Update global statistics
#         for feature in all_features:
#             global_min[feature] = min(global_min[feature], file_min[feature])
#             global_max[feature] = max(global_max[feature], file_max[feature])

# # Convert to final format with appropriate types
# global_minimums_SCD = {k: (int(v) if k == 'ft1' else v) for k, v in global_min.items()}
# global_maximums_SCD = {k: (int(v) if k == 'ft1' else v) for k, v in global_max.items()}

# # Print results
# print("Global Minimums:")
# print(global_minimums_SCD)
# print("\nGlobal Maximums:")
# print(global_maximums_SCD)

# if param == "RCF":
#     # Define the folder path
#     folder_path = 'RCF_features_for_generated_data_add_time_to_break_feature'

#     # List of features to process
#     features = ['ft1', 'ft2', 'ft3', 'ft4', 'time_to_break']

#     # Initialize dictionaries to store global min and max
#     global_min = {feature: float('inf') for feature in features}
#     global_max = {feature: float('-inf') for feature in features}

#     # Get list of CSV files
#     csv_files = glob.glob(os.path.join(folder_path, 'RCF_features_*.csv'))

#     # Process each file
#     for file_path in tqdm(csv_files, desc="Processing Files"):
#         df = pd.read_csv(file_path)
        
#         # Process each row
#         for _, row in df.iterrows():
#             # Initialize file-level minima/maxima
#             file_min = {feature: float('inf') for feature in features}
#             file_max = {feature: float('-inf') for feature in features}
            
#             # Process all features as lists
#             for feature in features:
#                 value_list = ast.literal_eval(row[feature])
                
#                 # Calculate list statistics
#                 list_min = min(value_list)
#                 list_max = max(value_list)
                
#                 # Update file-level min/max
#                 file_min[feature] = min(file_min[feature], list_min)
#                 file_max[feature] = max(file_max[feature], list_max)

#             # Update global statistics
#             for feature in features:
#                 global_min[feature] = min(global_min[feature], file_min[feature])
#                 global_max[feature] = max(global_max[feature], file_max[feature])

#     # Convert to final format with appropriate types
#     global_minimums_RCF = {k: (int(v) if isinstance(v, float) and v.is_integer() else v) 
#                             for k, v in global_min.items()}
#     global_maximums_RCF = {k: (int(v) if isinstance(v, float) and v.is_integer() else v) 
#                             for k, v in global_max.items()}

#     # Print results
#     print("Global Minimums for RCF:")
#     print(global_minimums_RCF)
#     print("\nGlobal Maximums for RCF:")
#     print(global_maximums_RCF)

# import pandas as pd
# import matplotlib.pyplot as plt

# # Load the CSV file
# df = pd.read_csv('results.csv')

# # Multiply the reward columns by 1000
# df['average_ep_reward_RCF'] *= 1000
# df['average_ep_reward_SCD'] *= 1000

# # Plot for average_ep_reward_RCF
# plt.figure()
# plt.plot(df.index, df['average_ep_reward_RCF'], label='Average Episode Reward RCF')
# plt.xlabel('Epoch')
# plt.ylabel('RCF Reward')
# plt.title('Average Episode Reward RCF over Epochs')
# plt.legend()
# plt.grid(True)
# plt.savefig('average_ep_reward_RCF.png')

# # Plot for average_ep_reward_SCD
# plt.figure()
# plt.plot(df.index, df['average_ep_reward_SCD'], label='Average Episode Reward SCD', color='orange')
# plt.xlabel('Epoch')
# plt.ylabel('SCD Reward')
# plt.title('Average Episode Reward SCD over Epochs')
# plt.legend()
# plt.grid(True)
# plt.savefig('average_ep_reward_SCD.png')

# # Plot for average_total_tardiness_cost
# plt.figure()
# plt.plot(df.index, df['average_total_tardiness_cost'], label='Average Total Tardiness Cost', color='green')
# plt.xlabel('Epoch')
# plt.ylabel('Total Tardiness Cost')
# plt.title('Average Total Tardiness Cost over Epochs')
# plt.legend()
# plt.grid(True)
# plt.savefig('average_total_tardiness_cost.png')
# import itertools
# import os

# # Define the possible values for each argument
# num_env_runners_vals = [0, 1, 2, 3, 4]
# gamma_vals = [0.98]
# learning_rate_rcf_vals = [1e-4, 1e-5, 5e-5]
# learning_rate_scd_vals = [1e-4, 6e-6, 2e-5]
# evaluation_num_env_runners_vals = [1, 2, 4]
# fcnet_hiddens_vals = [
#     [100, 100, 100],
#     [64, 128, 64],
#     [128, 256, 128]
# ]

# # Generate all combinations of the argument values
# combinations = list(itertools.product(
#     num_env_runners_vals,
#     gamma_vals,
#     learning_rate_rcf_vals,
#     learning_rate_scd_vals,
#     evaluation_num_env_runners_vals,
#     fcnet_hiddens_vals
# ))

# # Create output directory for scripts
# output_dir = "slurm_scripts"
# os.makedirs(output_dir, exist_ok=True)

# # Generate SLURM scripts for each combination
# for i, combo in enumerate(combinations):
#     num_env_runners, gamma, learning_rate_rcf, learning_rate_scd, evaluation_num_env_runners, fcnet_hiddens = combo

#     # Create a filename based on the argument values
#     script_filename = f"slurm_script_num_env_runners{num_env_runners}_gamma{gamma}_learning_rate_rcf{learning_rate_rcf}_learning_rate_scd{learning_rate_scd}_evaluation_num_env_runners{evaluation_num_env_runners}_{'_'.join(map(str, fcnet_hiddens))}.sh"
#     script_filepath = os.path.join(output_dir, script_filename)

#     # Define the SLURM script content
#     script_content = f"""#!/bin/bash
# #SBATCH --nodes 1
# #SBATCH --cpus-per-task=4
# #SBATCH --time=72:00:00
# #SBATCH --mem=12G
# #SBATCH --account=def-adhaj
# #SBATCH --mail-user=wael.khemakhem.1@ulaval.ca
# #SBATCH --mail-type=FAIL
# #SBATCH --output=/home/wakhe5/projects/def-adhaj/wakhe5/RMS_RL/outputs/num_env_runners_{num_env_runners}_gamma_{gamma}_lr_rcf_{learning_rate_rcf}_lr_scd_{learning_rate_scd}_eval_env_runners_{evaluation_num_env_runners}_fcnet_{'_'.join(map(str, fcnet_hiddens))}.out

# module load python/3.11
# module load gcc arrow/17.0.0
# virtualenv --no-download $SLURM_TMPDIR/last_rllib_env

# source $SLURM_TMPDIR/last_rllib_env/bin/activate
# pip install --upgrade pip --no-index
# pip install --no-index -r requirement.txt

# python /home/wakhe5/projects/def-adhaj/wakhe5/RMS_RL/PPO_training_rllib1.py \\
#     --num-env-runners {num_env_runners} \\
#     --gamma {gamma} \\
#     --learning-rate-rcf {learning_rate_rcf} \\
#     --learning-rate-scd {learning_rate_scd} \\
#     --evaluation-num-env-runners {evaluation_num_env_runners} \\
#     --fcnet-hiddens {' '.join(map(str, fcnet_hiddens))}

# deactivate
# # """

#     # Write the SLURM script to a file
#     with open(script_filepath, "w") as script_file:
#         script_file.write(script_content)

# print(f"Generated {len(combinations)} SLURM scripts in the '{output_dir}' directory.")
# Path to the directory containing SLURM scripts
# slurm_scripts_dir = "slurm_scripts"
# submit_script_path = "submit_all.sh"

# # Create a bash script that submits all SLURM scripts
# with open(submit_script_path, "w") as submit_script:
#     submit_script.write("#!/bin/bash\n\n")

#     # Loop through all generated SLURM script files and add sbatch commands to the submission script
#     for slurm_script in os.listdir(slurm_scripts_dir):
#         if slurm_script.endswith(".sh"):
#             slurm_script_path = os.path.join(slurm_scripts_dir, slurm_script)
#             submit_script.write(f"sbatch {slurm_script_path}\n")

# # Make the submit script executable
# os.chmod(submit_script_path, 0o755)

# print(f"Created '{submit_script_path}' to submit all SLURM scripts.")
# import pandas as pd
# import matplotlib.pyplot as plt
# import glob
# import os
# from scipy.ndimage import gaussian_filter1d
# # Directory containing CSV files
# results_folder = "results"

# # Load all CSV files in the folder that match the pattern
# csv_files = glob.glob(os.path.join(results_folder, "results_PPO_*_0.98_gammma.csv"))

# # Lists to hold data for each column
# data_rcf = []
# data_scd = []
# data_tardiness = []
# # Read each CSV file and store the data for each column
# for file in csv_files[:10]:
#     try:
#         df = pd.read_csv(file, delimiter=',')  # Assuming comma-separated values
#         if df.empty:
#             print(f"Warning: {file} is empty and will be skipped.")
#             continue
#         data_rcf.append(df['average_ep_reward_RCF'] * 1000)
#         data_scd.append(df['average_ep_reward_SCD'] * 1000)
#         data_tardiness.append(df['average_total_tardiness_cost'])
#     except pd.errors.EmptyDataError:
#         print(f"Error: {file} is empty and will be skipped.")
#     except KeyError as e:
#         print(f"Error: Missing column {e} in file {file}. The file will be skipped.")

# # Plotting the data
# fig, axs = plt.subplots(3, 1, figsize=(10, 15))

# # Smoothing function using Gaussian filter
# def smooth_data(data, sigma=2):
#     return data
#     return gaussian_filter1d(data, sigma=sigma)

# # Plot for average_ep_reward_RCF
# for i, data in enumerate(data_rcf):
#     smoothed_data = smooth_data(data)
#     axs[0].plot(smoothed_data, label=f'File {i + 1}')
# axs[0].set_title('Average Episode Reward RCF (x1000)')
# axs[0].set_xlabel('Episodes')
# axs[0].set_ylabel('Reward')
# axs[0].legend()

# # Plot for average_ep_reward_SCD
# for i, data in enumerate(data_scd):
#     smoothed_data = smooth_data(data)
#     axs[1].plot(smoothed_data, label=f'File {i + 1}')
# axs[1].set_title('Average Episode Reward SCD (x1000)')
# axs[1].set_xlabel('Episodes')
# axs[1].set_ylabel('Reward')
# axs[1].legend()

# # Plot for average_total_tardiness_cost
# for i, data in enumerate(data_tardiness):
#     smoothed_data = smooth_data(data)
#     axs[2].plot(smoothed_data, label=f'File {i + 1}')
# axs[2].set_title('Average Total Tardiness Cost')
# axs[2].set_xlabel('Episodes')
# axs[2].set_ylabel('Cost')
# axs[2].legend()

# # Adjust layout for better spacing
# plt.tight_layout()

# # Save the plot to a file
# plt.savefig("comparison_plots.png")


# import pandas as pd

# # Load the two input CSV files
# df_40000 = pd.read_csv("final_system_times_40000.csv")
# df_metadata = pd.read_csv("new_instances/5_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv")

# # Rename columns in df_metadata to match those in df_40000
# df_metadata_renamed = df_metadata.rename(columns={
#     'n': 'number_of_jobs',
#     'm': 'number_of_machines',
#     'X': 'number_of_modes',
#     'arrival_rate': 'lambda_arrival_rate'
# })

# # Drop 'start' and 'end' columns as they are not needed
# df_metadata_renamed = df_metadata_renamed.drop(columns=['start', 'end'])

# # Merge df_metadata_renamed with df_40000 on matching instance type characteristics
# df_result = pd.merge(
#     df_metadata_renamed,
#     df_40000.drop(columns=['instance_id']),
#     on=['number_of_jobs', 'number_of_machines', 'number_of_modes', 'lambda_arrival_rate', 'nb_f', 'nb_e'],
#     how='left'
# )

# # Reorder columns to match the desired output format
# df_result = df_result[['instance_id', 'number_of_machines', 'number_of_modes', 'number_of_jobs',
#                        'lambda_arrival_rate', 'nb_e', 'nb_f', 'final_system_time']]

# # Save the result to a new CSV file
# output_path = "final_system_times_20000.csv"
# df_result.to_csv(output_path, index=False)

import pandas as pd

# Load the CSV
df = pd.read_csv("new_instances/5_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv")

# Group by the metadata combination
grouped = df.groupby(["n", "m", "X", "arrival_rate", 'nb_f','nb_e'])

# Take first 3 instances per group
sampled = grouped.head(1).reset_index(drop=True)

# Save to a new CSV file
sampled.to_csv("new_instances/1_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv", index=False)
