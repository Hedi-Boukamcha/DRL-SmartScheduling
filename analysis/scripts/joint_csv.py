import pandas as pd
import glob
import os

input_folder = "per_instance_scores_folder_PPO_generic_vs_rule"
output_file = "merged_complete_episodes_2.csv"

final_columns = ["episode_id", "ppo_cost", "n", "m", "x", "arrival_rate", "nb_f", "nb_e"]

all_data = []

csv_files = glob.glob(os.path.join(input_folder, "per_instance_scores_*.csv"))

for file in csv_files:

    df = pd.read_csv(file)

    if "episode" in df.columns:
        df = df.rename(columns={"episode": "episode_id"})
    if "X" in df.columns:
        df = df.rename(columns={"X": "x"})

    for col in final_columns:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[final_columns]

    all_data.append(df)

combined_df = pd.concat(all_data, ignore_index=True)

combined_df = combined_df.replace(r'^\s*$', pd.NA, regex=True)

def first_non_null(series):
    s = series.dropna()
    return s.iloc[0] if len(s) > 0 else pd.NA

merged_df = combined_df.groupby("episode_id", as_index=False).agg({
    "ppo_cost": first_non_null,
    "n": first_non_null,
    "m": first_non_null,
    "x": first_non_null,
    "arrival_rate": first_non_null,
    "nb_f": first_non_null,
    "nb_e": first_non_null
})

# remplir nb_f et nb_e vides avec 0
merged_df["nb_f"] = merged_df["nb_f"].fillna(0)
merged_df["nb_e"] = merged_df["nb_e"].fillna(0)

# conversion en entiers
int_columns = ["episode_id", "n", "m", "x", "arrival_rate", "nb_f", "nb_e"]

for col in int_columns:
    merged_df[col] = pd.to_numeric(merged_df[col], errors="coerce").astype("Int64")

merged_df["ppo_cost"] = pd.to_numeric(merged_df["ppo_cost"], errors="coerce")

merged_df = merged_df.sort_values("episode_id")

merged_df.to_csv(output_file, index=False)

print("CSV créé :", output_file)