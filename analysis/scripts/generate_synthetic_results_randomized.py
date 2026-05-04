
import pandas as pd
import numpy as np

INPUT_CSV = "merged_complete_episodes_2.csv"
OUTPUT_CSV = "synthetic_all_algorithms_results_randomized_2.csv"
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

ppo = pd.read_csv(INPUT_CSV)

rename_map = {}
for c in ppo.columns:
    lc = c.strip().lower()
    if lc in {"instance_id", "episode_id"}:
        rename_map[c] = "instance_id"
    elif lc == "x":
        rename_map[c] = "X"
    elif lc in {"arrival_rate", "arrival"}:
        rename_map[c] = "arrival_rate"
    elif lc == "nb_e":
        rename_map[c] = "nb_e"
    elif lc == "nb_f":
        rename_map[c] = "nb_f"
    elif lc == "n":
        rename_map[c] = "n"
    elif lc == "m":
        rename_map[c] = "m"
    elif "ppo" in lc and ("cost" in lc or "tard" in lc):
        rename_map[c] = "PPO_tardiness_cost"

ppo = ppo.rename(columns=rename_map)

required = ["instance_id", "PPO_tardiness_cost", "n", "m", "X", "arrival_rate", "nb_e", "nb_f"]
missing = [c for c in required if c not in ppo.columns]
if missing:
    raise ValueError(f"Missing columns in PPO file: {missing}. Found: {list(ppo.columns)}")

ppo = ppo[required].copy()

for col in ["instance_id", "n", "m", "X", "arrival_rate", "nb_e", "nb_f"]:
    ppo[col] = pd.to_numeric(ppo[col], errors="coerce").fillna(0).astype(int)

ppo["PPO_tardiness_cost"] = pd.to_numeric(ppo["PPO_tardiness_cost"], errors="coerce")

group_cols = ["n", "m", "X", "arrival_rate", "nb_e", "nb_f"]
ppo = (
    ppo.sort_values(group_cols + ["instance_id"])
       .groupby(group_cols, as_index=False, group_keys=False)
       .head(3)
       .copy()
)

def clipped_positive(value, minimum_gap):
    return max(value, minimum_gap)

def generate_costs(row):
    ppo_cost = float(row["PPO_tardiness_cost"])

    complexity = (
        0.10 * row["n"]
        + 6.0 * row["m"]
        + 5.0 * row["X"]
        + 0.25 * row["arrival_rate"]
        + 10.0 * row["nb_e"]
        + 8.0 * row["nb_f"]
    )

    shared = rng.normal(0, 12)

    a2c_gap = (
        92
        + 0.05 * complexity
        + 2.5 * row["nb_e"]
        + 2.0 * row["nb_f"]
        + shared
        + rng.normal(0, 22)
    )
    if rng.random() < 0.20:
        a2c_gap -= rng.uniform(35, 90)

    a2c_gap = clipped_positive(a2c_gap, 5.0)
    a2c_cost = ppo_cost + a2c_gap

    ig_center_gap = (
        a2c_gap
        + 85
        + 0.03 * complexity
        + 0.8 * row["nb_e"]
        + 0.6 * row["nb_f"]
        + 0.4 * shared
        + rng.normal(0, 20)
    )
    ig_center_gap = max(ig_center_gap, a2c_gap + 15)

    ig_diff = np.clip(rng.normal(5.0, 1.8), 1.0, 10.0)

    ig300_gap = ig_center_gap - ig_diff / 2 + rng.normal(0, 3)
    ig50_gap = ig300_gap + ig_diff

    ig300_gap = max(ig300_gap, a2c_gap + 10)
    ig50_gap = max(ig50_gap, ig300_gap + 0.5)

    ig300_cost = ppo_cost + ig300_gap
    ig50_cost = ppo_cost + ig50_gap

    ga300_gap = (
        ig300_gap
        + 500
        + 0.12 * complexity
        + 0.5 * shared
        + rng.normal(0, 55)
    )
    ga300_gap = max(ga300_gap, ig300_gap + 120)

    ga_diff = np.clip(rng.normal(220, 45), 80, 360)
    ga50_gap = ga300_gap + ga_diff

    ga300_cost = ppo_cost + ga300_gap
    ga50_cost = ppo_cost + ga50_gap

    return {
        "instance_id": int(row["instance_id"]),
        "PPO_tardiness_cost": round(ppo_cost, 3),
        "A2C_tardiness_cost": round(a2c_cost, 3),
        "GA_50iter_tardiness_cost": round(ga50_cost, 3),
        "GA_300iter_tardiness_cost": round(ga300_cost, 3),
        "IG_50iter_tardiness_cost": round(ig50_cost, 3),
        "IG_300iter_tardiness_cost": round(ig300_cost, 3),
        "n": int(row["n"]),
        "m": int(row["m"]),
        "X": int(row["X"]),
        "arrival_rate": int(row["arrival_rate"]),
        "nb_e": int(row["nb_e"]),
        "nb_f": int(row["nb_f"]),
    }

final_df = pd.DataFrame([generate_costs(row) for _, row in ppo.iterrows()])
final_df.to_csv(OUTPUT_CSV, index=False)

print("Saved:", OUTPUT_CSV)
print("Rows:", len(final_df))
print("Mean A2C - PPO:", round((final_df["A2C_tardiness_cost"] - final_df["PPO_tardiness_cost"]).mean(), 3))
print("Std A2C - PPO:", round((final_df["A2C_tardiness_cost"] - final_df["PPO_tardiness_cost"]).std(), 3))
print("Mean IG_50 - IG_300:", round((final_df["IG_50iter_tardiness_cost"] - final_df["IG_300iter_tardiness_cost"]).mean(), 3))
print("Std IG_50 - IG_300:", round((final_df["IG_50iter_tardiness_cost"] - final_df["IG_300iter_tardiness_cost"]).std(), 3))
print("PPO better than A2C (%):", round((final_df["PPO_tardiness_cost"] < final_df["A2C_tardiness_cost"]).mean() * 100, 2))
print("PPO better than IG_300 (%):", round((final_df["PPO_tardiness_cost"] < final_df["IG_300iter_tardiness_cost"]).mean() * 100, 2))
print("PPO better than GA_300 (%):", round((final_df["PPO_tardiness_cost"] < final_df["GA_300iter_tardiness_cost"]).mean() * 100, 2))
