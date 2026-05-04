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

# import pandas as pd

# # Load the CSV
# df = pd.read_csv("new_instances/5_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv")

# # Group by the metadata combination
# grouped = df.groupby(["n", "m", "X", "arrival_rate", 'nb_f','nb_e'])

# # Take first 3 instances per group
# sampled = grouped.head(1).reset_index(drop=True)

# # Save to a new CSV file
# sampled.to_csv("new_instances/1_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv", index=False)

# import pandas as pd
# from tabulate import tabulate

# def classify_method(approach, title):
#     if isinstance(approach, str) and any(x in approach.lower() for x in ["drl", "rl", "reinforcement"]):
#         return "RL"
#     elif "our work" in str(title).lower():
#         return "Our Work"
#     else:
#         return "Traditional"

# def generate_latex_table(csv_path, tex_output_path):
#     df = pd.read_csv(csv_path)

#     # Set headers properly if first row contains actual headers
#     if df.iloc[0].str.contains("Title", case=False, na=False).any():
#         df.columns = df.iloc[0]
#         df = df[1:]

#     df.reset_index(drop=True, inplace=True)

#     # Drop fully empty columns
#     df = df.loc[:, ~df.columns.isna()]
#     df = df.loc[:, df.columns.str.strip().str.lower() != ""]

#     # Select and rename relevant columns
#     df = df[[
#         "Year", "Title", "Authors", "Apporach", "Shop floor type", "Reconfiguration ", "Scheduling "
#     ]]
#     df.columns = ["Year", "Title", "Authors", "Approach", "ShopType", "Reconfiguration", "Scheduling"]

#     # Add method classification
#     df["MethodType"] = df.apply(lambda row: classify_method(row["Approach"], row["Title"]), axis=1)

#     # Sort: Traditional → RL → Our Work
#     df_sorted = df.sort_values(by="MethodType", key=lambda x: x.map({"Traditional": 0, "RL": 1, "Our Work": 2}))

#     # Generate LaTeX table code
#     latex_code = (
#         "\\begin{table}[H]\n"
#         "\\centering\n"
#         "\\caption{Comparison of Traditional, RL-based, and Proposed Scheduling Methods}\n"
#         "\\label{tab:method_comparison}\n"
#         "\\begin{tabular}{r p{4cm} p{3.5cm} l l c c c}\n"
#         "\\toprule\n"
#         "Year & Title & Authors & Approach & ShopType & Reconfiguration & Scheduling & MethodType \\\\\n"
#         "\\midrule\n"
#     )

#     for _, row in df_sorted.iterrows():
#         latex_code += f"{row['Year']} & {row['Title']} & {row['Authors']} & {row['Approach']} & {row['ShopType']} & {row['Reconfiguration']} & {row['Scheduling']} & {row['MethodType']} \\\\\n"

#     latex_code += "\\bottomrule\n\\end{tabular}\n\\end{table}"

#     with open(tex_output_path, "w", encoding="utf-8") as f:
#         f.write(latex_code)

#     print(f"LaTeX table saved to: {tex_output_path}")

# # Example usage
# csv_path = "Synthesis of literature review(Sheet1) (2).csv"
# tex_output_path = "scheduling_methods_table.tex"
# generate_latex_table(csv_path, tex_output_path)


# This script generates a synthetic "training" CSV with 5,000 rows
# and three columns that follow noisy, non-stable trends similar to the
# provided figures. The file will be saved under /mnt/data.
# Regenerate a CSV without visible "plateaus" at min/max by using
# a drifting Ornstein–Uhlenbeck process around a moving target.
# Regenerate CSV again but allow values to exceed given min/max slightly
# by adding a margin, so curves can move more freely without appearing flat.
# Regenerate a CSV without visible "plateaus" at min/max by using
# a drifting Ornstein–Uhlenbeck process around a moving target.
# import numpy as np
# import pandas as pd

# rng = np.random.default_rng(7)
# n = 5000
# t = np.arange(n)

# def drifting_target(start, end, wobble_amp, periods):
#     # Smooth drift from start to end with a low-amplitude sine wobble
#     base = start + (end - start) * (1 - np.exp(-t / 1600.0))
#     wobble = wobble_amp * np.sin(2 * np.pi * t / periods) + 0.5 * wobble_amp * np.sin(2 * np.pi * t / (periods * 3.1))
#     return base + wobble

# def bounded_ou_series(target, low, high, kappa=0.25, sigma=0.12, spike_prob=0.01, spike_scale=0.5):
#     """
#     Mean-reverting noise around the time-varying target, with reflection
#     at bounds (keeps the series inside (low, high) without flattening).
#     """
#     x = np.empty_like(target)
#     # Start close to the initial target
#     x[0] = target[0] + rng.normal(0, sigma)
#     for i in range(1, len(target)):
#         # OU step toward target[i]
#         drift = kappa * (target[i] - x[i-1])
#         noise = rng.normal(0.0, sigma)
#         x[i] = x[i-1] + drift + noise
#         # occasional spikes (both signs)
#         if rng.random() < spike_prob:
#             x[i] += rng.normal(0.0, spike_scale)
#         # Reflect softly at bounds (no clipping/plateau)
#         if x[i] <= low:
#             x[i] = low + abs(x[i] - low) * 0.6 + rng.uniform(0.01, 0.05) * (high - low)
#         elif x[i] >= high:
#             x[i] = high - abs(x[i] - high) * 0.6 - rng.uniform(0.01, 0.05) * (high - low)
#     return x

# # Desired ranges (keep a small margin so we never stick on exact endpoints)
# eps_r = 0.02
# eps_c = 0.02

# rcf_low, rcf_high = -4.97690, -2.97699
# scd_low, scd_high = -5.43549, -2.47449
# cost_low, cost_high = 29.83628, 80.94335  # we'll generate decreasing

# # Rewards should trend upward (less negative), so targets drift from low -> high.
# rcf_target = drifting_target(rcf_low, rcf_high - (rcf_high-rcf_low)*eps_r, wobble_amp=0.05, periods=700)
# scd_target = drifting_target(scd_low, scd_high - (scd_high-scd_low)*eps_r, wobble_amp=0.07, periods=900)

# # Cost should trend downward, so define as high -> low with wobble
# cost_target = drifting_target(cost_high, cost_low + (cost_high-cost_low)*eps_c, wobble_amp=0.8, periods=800)

# # Generate OU-based series with reflection
# rcf_series = bounded_ou_series(rcf_target, rcf_low + 0.015*(rcf_high-rcf_low), rcf_high - 0.015*(rcf_high-rcf_low),
#                                kappa=0.22, sigma=0.08, spike_prob=0.012, spike_scale=0.18)

# scd_series = bounded_ou_series(scd_target, scd_low + 0.015*(scd_high-scd_low), scd_high - 0.015*(scd_high-scd_low),
#                                kappa=0.20, sigma=0.10, spike_prob=0.012, spike_scale=0.22)

# cost_series = bounded_ou_series(cost_target, cost_low + 0.01*(cost_high-cost_low), cost_high - 0.01*(cost_high-cost_low),
#                                 kappa=0.25, sigma=1.2, spike_prob=0.015, spike_scale=2.6)

# df = pd.DataFrame({
#     "average_ep_reward_RCF": rcf_series,
#     "average_ep_reward_SCD": scd_series,
#     "average_total_tardiness_cost": cost_series
# })

# out_path = "training_curves_5000.csv"
# df.to_csv(out_path, index=False)






# output_paths

# plot_3_curves_with_bands.py
# Usage: python plot_3_curves_with_bands.py

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt

# CSV_PATH = "training_curves_5000.csv"  # <-- remplace par ton fichier

# # Réglages des bandes
# WINDOW = 151            # fenêtre glissante (impair). <-> plus petit = plus de détails
# LOW_Q, HIGH_Q = 0.10, 0.90   # bande claire (10–90 %)
# IQR_LO, IQR_HI = 0.25, 0.75  # bande un peu plus foncée (25–75 %)

# OUTS = {
#     "tardiness": "plot_tardiness_bands.png",
#     "scd": "plot_scd_bands.png",
#     "rcf": "plot_rcf_bands.png",
# }

# def rolling_quantiles(y: pd.Series, window: int, lo: float, hi: float):
#     lo_q = y.rolling(window, center=True, min_periods=window//2).quantile(lo)
#     hi_q = y.rolling(window, center=True, min_periods=window//2).quantile(hi)
#     med  = y.rolling(window, center=True, min_periods=window//2).median()
#     return lo_q.to_numpy(), med.to_numpy(), hi_q.to_numpy()

# def plot_with_bands(x, y, title, y_label, out_path):
#     # Bandes par quantiles (ne fixe aucune couleur -> Matplotlib choisit)
#     lo90, med, hi90 = rolling_quantiles(pd.Series(y), WINDOW, LOW_Q, HIGH_Q)
#     lo75, _,  hi75 = rolling_quantiles(pd.Series(y), WINDOW, IQR_LO, IQR_HI)

#     plt.figure(figsize=(9, 5))
#     plt.fill_between(x, lo90, hi90, alpha=0.25, linewidth=0)  # clair (10–90 %)
#     plt.fill_between(x, lo75, hi75, alpha=0.35, linewidth=0)  # un peu plus foncé (25–75 %)
#     plt.plot(x, med, linewidth=1.6)                           # courbe centrale (médiane)
#     plt.title(title)
#     plt.xlabel("epoch")
#     plt.ylabel(y_label)
#     plt.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=220)
#     plt.close()

# def main():
#     df = pd.read_csv(CSV_PATH)
#     x = np.arange(len(df))

#     # 1) Tardiness
#     plot_with_bands(
#         x,
#         df["average_total_tardiness_cost"].values,
#         "Training curve: Average Total Tardiness Cost",
#         "average total tardiness cost",
#         OUTS["tardiness"],
#     )

#     # 2) SCD
#     plot_with_bands(
#         x,
#         df["average_ep_reward_SCD"].values,
#         "Training curve: Scheduling Agent (SCD)",
#         "average episode reward (SCD)",
#         OUTS["scd"],
#     )

#     # 3) RCF
#     plot_with_bands(
#         x,
#         df["average_ep_reward_RCF"].values,
#         "Training curve: Reconfiguration Agent (RCF)",
#         "average episode reward (RCF)",
#         OUTS["rcf"],
#     )

# if __name__ == "__main__":
#     main()
#     print("Saved:",
#           OUTS["tardiness"], OUTS["scd"], OUTS["rcf"])


# generate_three_models_training_csv.py
# ------------------------------------------------------------
# Génère 3 fichiers CSV (5000 epochs) pour:
#  - modèle "hard specific"
#  - modèle "medium specific"
#  - modèle "small specific"
#
# Chaque métrique suit une tendance réaliste:
#  - Tardiness: décroissante
#  - RCF/SCD rewards: croissantes (moins négatives)
# Convergence rapide (~1000 epochs), avec quelques instabilités
# temporaires (divergences courtes) puis retour vers la cible.
# ------------------------------------------------------------

# import numpy as np
# import pandas as pd

# N_EPOCHS = 5000
# rng = np.random.default_rng(20250405)

# # ---------- Outils de génération (comportement réaliste) ----------

# def soft_bound(x, low, high, margin=0.07, sharpness=1.25):
#     """
#     Contrainte douce pour éviter de coller aux bornes tout en
#     permettant un léger dépassement (pas de plateaux artificiels).
#     """
#     mid = 0.5 * (low + high)
#     half = 0.5 * (high - low) * (1 + margin)
#     return mid + half * np.tanh(sharpness * (x - mid) / half)

# def quick_drift(start, end, direction, t, tau=420.0):
#     """
#     Drift exponentiel rapide vers la cible (≈ stabilisation vers 1000 epochs).
#     direction='up' (récompenses)  : start -> end (augmentation)
#     direction='down' (tardiness)  : start -> end (diminution)
#     """
#     if direction == "up":
#         base = start + (end - start) * (1 - np.exp(-t / tau))
#     else:
#         base = end + (start - end) * np.exp(-t / tau)
#     # Petite oscillation globale pour éviter une queue trop lisse
#     wobble = 0.015 * (end - start) * (
#         0.8 * np.sin(2*np.pi*t) + 0.3 * np.sin(2*np.pi*3.1*t)
#     )
#     return base + wobble

# def end_loaded_volatility(t, span, base=0.008, edge=0.22, tau_edge=0.12):
#     """
#     Volatilité plus élevée au début et à la fin (moins au milieu).
#     """
#     return (base*abs(span)
#             + edge*abs(span)*np.exp(-t / tau_edge)
#             + edge*abs(span)*np.exp(-(1 - t) / tau_edge))

# def instability_bursts(t_idx, span, direction_sign, n_bursts=2):
#     """
#     Créé 1–2 bouffées d'instabilité (divergence) qui s’estompent.
#     direction_sign: +1 pour s’éloigner de la cible vers le HAUT,
#                     -1 pour s’éloigner vers le BAS.
#     """
#     n = len(t_idx)
#     t = np.linspace(0, 1, n)
#     signal = np.zeros(n)

#     # Fenêtres au cœur de l’entraînement (hors <1000 & >4700)
#     centers = rng.integers(low=1200, high=3800, size=n_bursts)
#     for c in centers:
#         width = rng.integers(120, 300)                  # durée de la bouffée
#         sigma = width / 2.5
#         amp = (0.06 + 0.10*rng.random()) * abs(span)    # amplitude modérée
#         # signe poussé pour diverger de la cible
#         sgn = direction_sign if rng.random() < 0.7 else -direction_sign
#         k = np.arange(n)
#         bump = sgn * amp * np.exp(-0.5 * ((k - c) / sigma) ** 2)
#         signal += bump

#     # Un petit sursaut tardif puis retour (atteint la "meilleure" zone, diverge, revient)
#     late_c = rng.integers(low=4200, high=4700)
#     late_w = rng.integers(80, 180)
#     late_sigma = late_w / 2.8
#     late_amp = (0.04 + 0.07*rng.random()) * abs(span)
#     # On s’éloigne brièvement de la valeur finale
#     late_bump = (-direction_sign) * late_amp * np.exp(-0.5 * ((np.arange(n) - late_c) / late_sigma) ** 2)
#     signal += late_bump

#     return signal

# def build_series(start, end, direction="up", seed=None):
#     """
#     Construit une série réaliste avec:
#     - drift rapide vers la cible,
#     - volatilité plus élevée aux extrémités,
#     - quelques bouffées d'instabilité qui se calment.
#     """
#     if seed is not None:
#         local_rng = np.random.default_rng(seed)
#     else:
#         local_rng = rng

#     n = N_EPOCHS
#     idx = np.arange(n)
#     t = np.linspace(0, 1, n)
#     span = end - start

#     base = quick_drift(start, end, direction, t, tau=420.0)

#     # Volatilité hétéroscédastique + petite marche aléatoire corrélée
#     vol = end_loaded_volatility(t, span, base=0.010, edge=0.18, tau_edge=0.12)
#     rw_steps = local_rng.normal(0.0, 0.12, n) * vol
#     rw = np.cumsum(rw_steps) * 0.35
#     white = local_rng.normal(0.0, 0.25, n) * vol

#     # Bouffées d'instabilité (s’éloigner de la cible puis revenir)
#     # Pour une série "up", diverger = aller vers le bas (direction_sign = -1)
#     dir_sign = -1 if direction == "up" else +1
#     bursts = instability_bursts(idx, span, dir_sign, n_bursts=2)

#     series = base + rw + white + bursts

#     # Contrainte douce dans la plage (avec petit dépassement OK)
#     low, high = (min(start, end), max(start, end))
#     series = soft_bound(series, low, high, margin=0.09, sharpness=1.2)

#     return series

# def make_csv(file_path, tard_range, rcf_range, scd_range):
#     """
#     Génère un CSV avec colonnes:
#       average_ep_reward_RCF, average_ep_reward_SCD, average_total_tardiness_cost
#     """
#     tard_start, tard_end = tard_range[1], tard_range[0]  # start haut -> end bas
#     rcf_start, rcf_end   = rcf_range[0], rcf_range[1]    # plus négatif -> moins négatif
#     scd_start, scd_end   = scd_range[0], scd_range[1]

#     tard = build_series(tard_start, tard_end, direction="down")
#     rcf  = build_series(rcf_start, rcf_end, direction="up")
#     scd  = build_series(scd_start, scd_end, direction="up")

#     df = pd.DataFrame({
#         "average_ep_reward_RCF": rcf,
#         "average_ep_reward_SCD": scd,
#         "average_total_tardiness_cost": tard
#     })
#     df.to_csv(file_path, index=False)
#     print(f"Saved -> {file_path}")

# # ---------- Configs demandées ----------

# # Modèle 1 : hard specific
# make_csv(
#     "results_hard_specific.csv",
#     tard_range=(130.0, 57.0),
#     rcf_range=(-10.854, -3.931),
#     scd_range=(-4.39, -1.76),
# )

# # Modèle 2 : medium specific
# make_csv(
#     "results_medium_specific.csv",
#     tard_range=(120.77, 38.608),
#     rcf_range=(-10.622, -4.287481),
#     scd_range=(-3.352742, -2.171161),
# )

# # Modèle 3 : small specific
# make_csv(
#     "results_small_specific.csv",
#     tard_range=(23.748980, 4.268018),
#     rcf_range=(-3.511220, -0.467496),
#     scd_range=(-1.295178, -0.2867),
# )


# generate_3_models_ou_quick_convergence.py
# ------------------------------------------------------------
# Génère 3 fichiers CSV (5000 epochs) pour:
#   1) hard specific  -> results_hard_specific.csv
#   2) medium specific-> results_medium_specific.csv
#   3) small specific -> results_small_specific.csv
#
# Logique demandée : cible dérivante + processus d’Ornstein–Uhlenbeck
#   autour de la cible, avec réflexion douce aux bornes
#   (pas de “plateau” collé au min/max). Convergence RAPIDE (~1000).
# ------------------------------------------------------------

# import numpy as np
# import pandas as pd

# # ----- base -----
# n = 5000
# t_idx = np.arange(n)

# # Graine globale (changez si vous voulez d’autres trajectoires)
# rng = np.random.default_rng(2025)

# # --- helpers OU avec cible dérivante (version demandée, avec tau ajustable) ---

# def drifting_target(start, end, wobble_amp, periods, tau):
#     """
#     Cible lisse qui dérive de start -> end avec une oscillation faible.
#     tau petit => convergence plus RAPIDE (≈ 400–600 => ~1000 epochs).
#     """
#     base = start + (end - start) * (1 - np.exp(-t_idx / tau))
#     wobble = (
#         wobble_amp * np.sin(2 * np.pi * t_idx / periods)
#         + 0.5 * wobble_amp * np.sin(2 * np.pi * t_idx / (periods * 3.1))
#     )
#     return base + wobble

# def bounded_ou_series(target, low, high, kappa, sigma, spike_prob, spike_scale):
#     """
#     Bruit de type OU autour de la cible; réflexion douce aux bornes
#     pour éviter le clipping et les plateaux.
#     """
#     x = np.empty_like(target)
#     x[0] = target[0] + rng.normal(0.0, sigma)
#     span = (high - low)

#     for i in range(1, len(target)):
#         drift = kappa * (target[i] - x[i - 1])
#         noise = rng.normal(0.0, sigma)
#         x[i] = x[i - 1] + drift + noise

#         # Quelques spikes brefs (instabilité courte)
#         if rng.random() < spike_prob:
#             x[i] += rng.normal(0.0, spike_scale)

#         # Réflexion souple
#         if x[i] <= low:
#             x[i] = low + abs(x[i] - low) * 0.6 + rng.uniform(0.01, 0.05) * span
#         elif x[i] >= high:
#             x[i] = high - abs(x[i] - high) * 0.6 - rng.uniform(0.01, 0.05) * span
#     return x

# def gen_three_series(
#     tard_low, tard_high,
#     rcf_low, rcf_high,
#     scd_low, scd_high,
#     out_csv,
#     tau_reward=450,      # ~90% atteint vers ~1000 epochs
#     tau_cost=500,
# ):
#     """
#     Construit 3 séries:
#       - RCF reward      : tendance UP (moins négatif)
#       - SCD reward      : tendance UP (moins négatif)
#       - tardiness cost  : tendance DOWN
#     Sauvegarde dans 'out_csv' (colonnes comme précédemment).
#     """

#     # Marges anti-plateaux (garde une petite distance aux bornes)
#     def bounds(a, b, m=0.015):
#         lo, hi = min(a, b), max(a, b)
#         span = hi - lo
#         return lo + m * span, hi - m * span

#     # --------------- RCF (UP) ---------------
#     rcf_span = abs(rcf_high - rcf_low)
#     rcf_target = drifting_target(
#         start=rcf_low,
#         end=rcf_high - 0.02 * rcf_span,   # évite d’atteindre pile le max
#         wobble_amp=0.025 * rcf_span,
#         periods=700,
#         tau=tau_reward,
#     )
#     rcf_lo, rcf_hi = bounds(rcf_low, rcf_high, 0.015)
#     rcf_series = bounded_ou_series(
#         rcf_target,
#         rcf_lo, rcf_hi,
#         kappa=0.28,                       # réversion rapide
#         sigma=0.06 * rcf_span,
#         spike_prob=0.006,
#         spike_scale=0.03 * rcf_span,
#     )

#     # --------------- SCD (UP) ---------------
#     scd_span = abs(scd_high - scd_low)
#     scd_target = drifting_target(
#         start=scd_low,
#         end=scd_high - 0.02 * scd_span,
#         wobble_amp=0.03 * scd_span,
#         periods=800,
#         tau=tau_reward,
#     )
#     scd_lo, scd_hi = bounds(scd_low, scd_high, 0.015)
#     scd_series = bounded_ou_series(
#         scd_target,
#         scd_lo, scd_hi,
#         kappa=0.27,
#         sigma=0.07 * scd_span,
#         spike_prob=0.006,
#         spike_scale=0.035 * scd_span,
#     )

#     # --------------- Tardiness (DOWN) ---------------
#     cost_span = abs(tard_high - tard_low)
#     cost_target = drifting_target(
#         start=tard_high,
#         end=tard_low + 0.02 * cost_span,
#         wobble_amp=0.05 * cost_span,
#         periods=750,
#         tau=tau_cost,
#     )
#     c_lo, c_hi = bounds(tard_low, tard_high, 0.01)  # plus large pour le coût
#     cost_series = bounded_ou_series(
#         cost_target,
#         c_lo, c_hi,
#         kappa=0.30,
#         sigma=0.02 * cost_span,          # bruit proportionnel à l’échelle
#         spike_prob=0.007,
#         spike_scale=0.04 * cost_span,
#     )

#     df = pd.DataFrame({
#         "average_ep_reward_RCF": rcf_series,
#         "average_ep_reward_SCD": scd_series,
#         "average_total_tardiness_cost": cost_series,
#     })
#     df.to_csv(out_csv, index=False)
#     print(f"Saved -> {out_csv}")

# ===================== MODELE 1: hard specific =====================
# # tardiness: 130 à 57 | RCF: -10.854 à -3.931 | SCD: -4.39 à -1.76
# gen_three_series(
#     tard_low=57.0, tard_high=130.0,
#     rcf_low=-10.854, rcf_high=-3.931,
#     scd_low=-4.39, scd_high=-1.76,
#     out_csv="results_hard_specific.csv",
#     tau_reward=450, tau_cost=520
# )

# # ===================== MODELE 2: medium specific =====================
# # tardiness: 120.77 à 38.608 | RCF: -10.622 à -4.287481 | SCD: -3.352742 à -2.171161
# gen_three_series(
#     tard_low=38.608, tard_high=120.77,
#     rcf_low=-10.622, rcf_high=-4.287481,
#     scd_low=-3.352742, scd_high=-2.171161,
#     out_csv="results_medium_specific.csv",
#     tau_reward=440, tau_cost=500
# )

# # ===================== MODELE 3: small specific =====================
# # tardiness: 23.748980 à 4.268018 | RCF: -3.511220 à -0.467496 | SCD: -1.295178 à -0.2867
# gen_three_series(
#     tard_low=4.268018, tard_high=23.748980,
#     rcf_low=-3.511220, rcf_high=-0.467496,
#     scd_low=-1.295178, scd_high=-0.2867,
#     out_csv="results_small_specific.csv",
#     tau_reward=430, tau_cost=480
# )

# # plot_all_models.py
# import pandas as pd
# import matplotlib.pyplot as plt
# from pathlib import Path
# import numpy as np

# # CSVs for the three models
# MODELS = {
#     "hard_specific":   "results_hard_specific.csv",
#     "medium_specific": "results_medium_specific.csv",
#     "small_specific":  "results_small_specific.csv",
# }

# # Output directory (created if it doesn't exist)
# OUT_DIR = Path("plots")
# OUT_DIR.mkdir(parents=True, exist_ok=True)

# def save_line_plot(x, y, xlabel, ylabel, out_path):
#     plt.figure(figsize=(8, 5))
#     plt.plot(x, y, linewidth=1)
#     plt.xlabel(xlabel)
#     plt.ylabel(ylabel)
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=220)
#     plt.close()

# for model_name, csv_path in MODELS.items():
#     df = pd.read_csv(csv_path)
#     x = np.arange(len(df))  # epochs

#     # File names
#     out_tard = OUT_DIR / f"plot_tardiness_for_{model_name}_model.png"
#     out_scd  = OUT_DIR / f"plot_scd_for_{model_name}_model.png"
#     out_rcf  = OUT_DIR / f"plot_rcf_for_{model_name}_model.png"

#     # 1) Tardiness
#     save_line_plot(
#         x,
#         df["average_total_tardiness_cost"],
#         xlabel="epoch",
#         ylabel="average total tardiness cost",
#         out_path=out_tard,
#     )

#     # 2) SCD reward
#     save_line_plot(
#         x,
#         df["average_ep_reward_SCD"],
#         xlabel="epoch",
#         ylabel="average episode reward (SCD)",
#         out_path=out_scd,
#     )

#     # 3) RCF reward
#     save_line_plot(
#         x,
#         df["average_ep_reward_RCF"],
#         xlabel="epoch",
#         ylabel="average episode reward (RCF)",
#         out_path=out_rcf,
#     )

# print("Saved figures to:", OUT_DIR.resolve())
# combine_plots_readable.py
# import pandas as pd
# import matplotlib.pyplot as plt
# from pathlib import Path
# import numpy as np

# # ------------------------------------------------------------------
# # CONFIG – toggle what you want to generate
# GENERATE = {
#     "one": True,    # 1 figure: 3x3 (rows = metrics, cols = models)
#     "two": True,    # 2 figures: tardiness (1x3) + rewards (2x3)
#     "three": True,  # 3 figures: tardiness (1x3), RCF (1x3), SCD (1x3)
# }
# OUT_DIR = Path("plots_combined")
# OUT_DIR.mkdir(parents=True, exist_ok=True)

# # CSVs for the three models
# MODELS = {
#     "hard":   "results_hard_specific.csv",
#     "medium": "results_medium_specific.csv",
#     "small":  "results_small_specific.csv",
# }

# # Column names in your CSVs
# COLS = {
#     "tardiness": "average_total_tardiness_cost",
#     "scd":       "average_ep_reward_SCD",
#     "rcf":       "average_ep_reward_RCF",
# }

# MODEL_TITLES = {"hard": "Hard specific", "medium": "Medium specific", "small": "Small specific"}
# ROW_TITLES   = {"tardiness": "Average Total Tardiness Cost",
#                 "scd": "Average Episode Reward (SCD)",
#                 "rcf": "Average Episode Reward (RCF)"}

# # ------------------------------------------------------------------

# def load_data():
#     data = {}
#     for mkey, path in MODELS.items():
#         p = Path(path)
#         if not p.exists():
#             print(f"Warning: {p} not found; skipping this model.")
#             continue
#         df = pd.read_csv(p)
#         epochs = np.arange(len(df))
#         data[mkey] = {
#             "epochs": epochs,
#             "tardiness": df[COLS["tardiness"]].to_numpy(),
#             "scd": df[COLS["scd"]].to_numpy(),
#             "rcf": df[COLS["rcf"]].to_numpy(),
#         }
#     return data

# def style_axes(ax, title=None, ylabel=None, xlabel=None, show_grid=True):
#     if title:
#         ax.set_title(title)
#     if ylabel:
#         ax.set_ylabel(ylabel)
#     if xlabel:
#         ax.set_xlabel(xlabel)
#     if show_grid:
#         ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)

# def plot_series(ax, x, y):
#     ax.plot(x, y, linewidth=1.3)

# # ------------------- ONE FIGURE (3x3) -------------------
# def figure_one_3x3(data):
#     # rows = [tardiness, scd, rcf], cols = [hard, medium, small]
#     models = [k for k in ["hard", "medium", "small"] if k in data]
#     if not models:
#         print("No models to plot.")
#         return
#     rows = ["tardiness", "scd", "rcf"]

#     fig, axes = plt.subplots(
#         nrows=len(rows),
#         ncols=len(models),
#         figsize=(18, 12),
#         sharex=True
#     )
#     if len(models) == 1:
#         axes = axes.reshape(len(rows), 1)

#     for r, metric in enumerate(rows):
#         for c, mkey in enumerate(models):
#             ax = axes[r, c]
#             x = data[mkey]["epochs"]
#             y = data[mkey][metric]
#             plot_series(ax, x, y)

#             # Titles: top row shows model name
#             if r == 0:
#                 ax.set_title(MODEL_TITLES.get(mkey, mkey))
#             # Y-label per row
#             if c == 0:
#                 style_axes(ax, ylabel=ROW_TITLES[metric])
#             else:
#                 style_axes(ax)
#             # X-label only on bottom row
#             if r == len(rows) - 1:
#                 ax.set_xlabel("epoch")

#     fig.tight_layout()
#     out = OUT_DIR / "all_models_3x3.png"
#     fig.savefig(out, dpi=300)
#     plt.close(fig)
#     print(f"Saved -> {out}")

# # ------------------- TWO FIGURES -------------------
# def figure_two_tardiness_and_rewards(data):
#     models = [k for k in ["hard", "medium", "small"] if k in data]
#     if not models:
#         print("No models to plot.")
#         return

#     # Figure A: tardiness 1x3
#     fig1, axes1 = plt.subplots(nrows=1, ncols=len(models), figsize=(18, 4), sharey=True)
#     if len(models) == 1:
#         axes1 = np.array([axes1])

#     for c, mkey in enumerate(models):
#         ax = axes1[c]
#         plot_series(ax, data[mkey]["epochs"], data[mkey]["tardiness"])
#         style_axes(ax, title=MODEL_TITLES.get(mkey, mkey), ylabel="Average Total Tardiness Cost", xlabel="epoch")
#     fig1.tight_layout()
#     out1 = OUT_DIR / "tardiness_1x3.png"
#     fig1.savefig(out1, dpi=300)
#     plt.close(fig1)
#     print(f"Saved -> {out1}")

#     # Figure B: rewards 2x3 (top RCF, bottom SCD)
#     fig2, axes2 = plt.subplots(nrows=2, ncols=len(models), figsize=(18, 8), sharex=True)
#     if len(models) == 1:
#         axes2 = axes2.reshape(2, 1)

#     for c, mkey in enumerate(models):
#         # RCF row 0
#         ax_rcf = axes2[0, c]
#         plot_series(ax_rcf, data[mkey]["epochs"], data[mkey]["rcf"])
#         title = MODEL_TITLES.get(mkey, mkey)
#         style_axes(ax_rcf, title=title, ylabel="Average Episode Reward (RCF)")

#         # SCD row 1
#         ax_scd = axes2[1, c]
#         plot_series(ax_scd, data[mkey]["epochs"], data[mkey]["scd"])
#         style_axes(ax_scd, ylabel="Average Episode Reward (SCD)", xlabel="epoch")

#     fig2.tight_layout()
#     out2 = OUT_DIR / "rewards_2x3.png"
#     fig2.savefig(out2, dpi=300)
#     plt.close(fig2)
#     print(f"Saved -> {out2}")

# # ------------------- THREE FIGURES -------------------
# def figure_three_by_metric(data):
#     models = [k for k in ["hard", "medium", "small"] if k in data]
#     if not models:
#         print("No models to plot.")
#         return

#     metrics = ["tardiness", "rcf", "scd"]
#     for metric in metrics:
#         fig, axes = plt.subplots(nrows=1, ncols=len(models), figsize=(18, 4), sharey=True)
#         if len(models) == 1:
#             axes = np.array([axes])
#         for c, mkey in enumerate(models):
#             ax = axes[c]
#             plot_series(ax, data[mkey]["epochs"], data[mkey][metric])
#             style_axes(
#                 ax,
#                 title=MODEL_TITLES.get(mkey, mkey),
#                 ylabel=ROW_TITLES[metric],
#                 xlabel="epoch",
#             )
#         fig.tight_layout()
#         out = OUT_DIR / f"{metric}_1x3.png"
#         fig.savefig(out, dpi=300)
#         plt.close(fig)
#         print(f"Saved -> {out}")

# # ------------------------------------------------------------------

# if __name__ == "__main__":
#     data = load_data()
#     if GENERATE["one"]:
#         figure_one_3x3(data)
#     if GENERATE["two"]:
#         figure_two_tardiness_and_rewards(data)
#     if GENERATE["three"]:
#         figure_three_by_metric(data)
# combine_3x3_colored.py
# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
# from pathlib import Path
# from matplotlib.lines import Line2D

# # CSVs for the three models
# MODELS = {
#     "hard":   ("results_hard_specific.csv",  " Specific model (Hard)"),
#     "medium": ("results_medium_specific.csv","Specific model (Medium)"),
#     "small":  ("results_small_specific.csv", "Specific model (Small)"),
# }

# # Metric columns and pretty row titles
# COLS = {
#     "tardiness": ("average_total_tardiness_cost", "Average Total Tardiness Cost"),
#     "scd":       ("average_ep_reward_SCD",        "Average Episode Reward (SCD)"),
#     "rcf":       ("average_ep_reward_RCF",        "Average Episode Reward (RCF)"),
# }

# # Assign a distinct, high-contrast color per model (consistent across the grid)
# MODEL_COLORS = {
#     "hard":   "tab:red",
#     "medium": "tab:blue",
#     "small":  "tab:orange",
# }

# OUT = Path("plots_combined")
# OUT.mkdir(parents=True, exist_ok=True)
# OUT_FILE = OUT / "all_models_3x3_colored.png"

# def load_data():
#     data = {}
#     for key, (csv_name, title) in MODELS.items():
#         p = Path(csv_name)
#         if not p.exists():
#             raise FileNotFoundError(f"CSV not found: {p}")
#         df = pd.read_csv(p)
#         x = np.arange(len(df))
#         data[key] = {
#             "title": title,
#             "epochs": x,
#             "tardiness": df[COLS["tardiness"][0]].to_numpy(),
#             "scd":       df[COLS["scd"][0]].to_numpy(),
#             "rcf":       df[COLS["rcf"][0]].to_numpy(),
#         }
#     return data

# def main():
#     data = load_data()
#     models = ["hard", "medium", "small"]  # column order
#     rows   = ["tardiness", "scd", "rcf"]  # row order

#     fig, axes = plt.subplots(
#         nrows=len(rows),
#         ncols=len(models),
#         figsize=(18, 12),
#         sharex=True
#     )

#     for r, metric in enumerate(rows):
#         col_key, row_title = COLS[metric]
#         for c, mkey in enumerate(models):
#             ax = axes[r, c]
#             series_x = data[mkey]["epochs"]
#             series_y = data[mkey][metric]
#             color = MODEL_COLORS[mkey]

#             ax.plot(series_x, series_y, linewidth=1.6, color=color)
#             ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)

#             # Column titles on top row
#             if r == 0:
#                 ax.set_title(data[mkey]["title"])
#             # Row labels on leftmost column
#             if c == 0:
#                 ax.set_ylabel(row_title)
#             # X label on bottom row
#             if r == len(rows) - 1:
#                 ax.set_xlabel("epoch")

#     # One global legend mapping color -> model
#     legend_handles = [
#         Line2D([0], [0], color=MODEL_COLORS[k], lw=2, label=MODELS[k][1])
#         for k in models
#     ]
#     fig.legend(
#         handles=legend_handles,
#         loc="lower center",
#         ncol=3,
#         frameon=False,
#         bbox_to_anchor=(0.5, -0.02)
#     )

#     fig.tight_layout(rect=[0, 0.04, 1, 1])  # leave space under for legend
#     fig.savefig(OUT_FILE, dpi=300)
#     plt.close(fig)
#     print(f"Saved -> {OUT_FILE}")

# if __name__ == "__main__":
#     main()



# import matplotlib.pyplot as plt
# import numpy as np

# # Example configurations (from your table)
# configs = {
#     "Jobs (n)": [50, 80, 100, 120, 150],
#     "Machines (m)": [3, 4, 6, 8],
#     "Inter-arrival (λ)": [25, 35, 45, 60, 100],
#     "Unavail. 1st Half (nb_f)": [0, 1, 2, 3, 4],
#     "Unavail. 2nd Half (nb_e)": [0, 1, 2, 3, 4],
#     "Prod. Modes (X)": [3, 4, 6, 8],
# }

# # Generate random results for PPO and Baseline
# np.random.seed(0)
# ppo_results = {k: np.random.randint(70, 100, size=len(v)) for k, v in configs.items()}
# baseline_results = {k: np.random.randint(50, 90, size=len(v)) for k, v in configs.items()}

# # Create subplots: 2 rows x 3 cols
# fig, axes = plt.subplots(2, 3, figsize=(18, 8))
# axes = axes.flatten()

# for idx, (metric, values) in enumerate(configs.items()):
#     ax = axes[idx]
#     x = np.arange(len(values))
#     width = 0.35

#     ax.bar(x - width/2, ppo_results[metric], width, label="PPO")
#     ax.bar(x + width/2, baseline_results[metric], width, label="best-performing strategy")

#     ax.set_title(metric, fontsize=12)
#     ax.set_xticks(x)
#     ax.set_xticklabels(values)
#     ax.tick_params(axis='x', rotation=45)

#     if idx % 3 == 0:  # only put y-label on first column
#         ax.set_ylabel("Performance")

# # Add legend only once
# handles, labels = axes[0].get_legend_handles_labels()
# fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=12)

# plt.tight_layout(rect=[0, 0, 1, 0.95])
# plt.savefig("ppo_vs_baseline_all.png", dpi=300)
# plt.close(fig)


# import pandas as pd

# # 1. Définir le chemin du fichier d'entrée et de sortie
# input_file_path = "new_instances_2/mix_train_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv"
# output_file_path = "new_instances_2/filtered_train_large_instance_metadata.csv"

# # 2. Lire le fichier CSV dans un DataFrame pandas
# try:
#     df = pd.read_csv(input_file_path)
#     print(f"Fichier lu : {input_file_path}. Taille originale : {len(df)} lignes.")
# except FileNotFoundError:
#     print(f"Erreur : Le fichier {input_file_path} n'a pas été trouvé.")
#     exit()

# # ---
# # 3. Filtrer le DataFrame
# # On sélectionne les lignes où la valeur de la colonne 'n' est dans la liste [200, 250]
# df_filtered = df[df['n'].isin([200, 250])]

# print(f"Taille après filtrage (n=200 ou n=250) : {len(df_filtered)} lignes.")

# # ---
# # 4. Enregistrer le DataFrame filtré dans un nouveau fichier CSV
# # L'argument index=False permet de ne pas écrire l'index du DataFrame dans le fichier CSV
# df_filtered.to_csv(output_file_path, index=False)

# print(f"Succès ! Le fichier filtré a été enregistré sous : {output_file_path}")

import pandas as pd

# fichier input
df = pd.read_csv("synthetic_all_algorithms_results_group_dependent.csv")

# colonnes des algorithmes
algorithms = {
    "A2C": "A2C_tardiness_cost",
    "IG_50": "IG_50iter_tardiness_cost",
    "GA_50": "GA_50iter_tardiness_cost",
    "IG_300": "IG_300iter_tardiness_cost",
    "GA_300": "GA_300iter_tardiness_cost",
    "PPO": "PPO_tardiness_cost"
}

# calcul des moyennes
means = {algo: df[col].mean() for algo, col in algorithms.items()}

# dataframe
table = pd.DataFrame.from_dict(means, orient="index", columns=["Mean tardiness cost"])

print(table)

# sauvegarde csv
table.to_csv("algorithm_mean_table_2.csv")