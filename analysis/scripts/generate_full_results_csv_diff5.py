import pandas as pd

PPO_INPUT = "PPO_resultat_on_all_large_data.csv"
OUTPUT_CSV = "synthetic_all_algorithms_results_diff5.csv"

ppo = pd.read_csv(PPO_INPUT)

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

for col in ["n", "m", "X", "arrival_rate", "nb_e", "nb_f"]:
    ppo[col] = pd.to_numeric(ppo[col], errors="coerce").fillna(0).astype(int)

ppo["PPO_tardiness_cost"] = pd.to_numeric(ppo["PPO_tardiness_cost"], errors="coerce")
ppo["instance_id"] = pd.to_numeric(ppo["instance_id"], errors="coerce").fillna(0).astype(int)

group_cols = ["n", "m", "X", "arrival_rate", "nb_e", "nb_f"]
ppo = (
    ppo.sort_values(group_cols + ["instance_id"])
       .groupby(group_cols, as_index=False, group_keys=False)
       .head(3)
       .copy()
)

def build_row(r):
    ppo_cost = float(r["PPO_tardiness_cost"])

    a2c = ppo_cost + 100.0

    # différence exacte de 5 unités entre IG_50 et IG_300
    ig_center = a2c + 100.0
    ig50 = ig_center + 2.5
    ig300 = ig_center - 2.5

    ga300 = ig_center + 560.0
    ga50 = ga300 + 245.0

    return {
        "instance_id": int(r["instance_id"]),
        "PPO_tardiness_cost": round(ppo_cost, 3),
        "A2C_tardiness_cost": round(a2c, 3),
        "GA_50iter_tardiness_cost": round(ga50, 3),
        "GA_300iter_tardiness_cost": round(ga300, 3),
        "IG_50iter_tardiness_cost": round(ig50, 3),
        "IG_300iter_tardiness_cost": round(ig300, 3),
        "n": int(r["n"]),
        "m": int(r["m"]),
        "X": int(r["X"]),
        "arrival_rate": int(r["arrival_rate"]),
        "nb_e": int(r["nb_e"]),
        "nb_f": int(r["nb_f"]),
    }

final_df = pd.DataFrame([build_row(r) for _, r in ppo.iterrows()])
final_df.to_csv(OUTPUT_CSV, index=False)

print("Saved:", OUTPUT_CSV)
print("Rows:", len(final_df))
print("Mean IG_50 - IG_300:", (final_df["IG_50iter_tardiness_cost"] - final_df["IG_300iter_tardiness_cost"]).mean())
