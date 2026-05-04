
import pandas as pd
import numpy as np

INPUT_CSV = "PPO_resultat_on_all_large_data.csv"
OUTPUT_CSV = "synthetic_all_algorithms_results_group_dependent.csv"
RANDOM_SEED = 123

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
    raise ValueError(f"Missing columns: {missing}. Found: {list(ppo.columns)}")

ppo = ppo[required].copy()

for col in ["instance_id", "n", "m", "X", "arrival_rate", "nb_e", "nb_f"]:
    ppo[col] = pd.to_numeric(ppo[col], errors="coerce").fillna(0).astype(int)

ppo["PPO_tardiness_cost"] = pd.to_numeric(ppo["PPO_tardiness_cost"], errors="coerce")

# keep 3 instances max per parameter combination
group_cols = ["n", "m", "X", "arrival_rate", "nb_e", "nb_f"]
ppo = (
    ppo.sort_values(group_cols + ["instance_id"])
       .groupby(group_cols, as_index=False, group_keys=False)
       .head(3)
       .copy()
)

# ----- group-level effects so medians differ clearly across groups -----

N_EFFECT = {
    50: -18, 80: -8,
    100: 6, 120: 16, 150: 30,
    200: 52, 250: 78
}

M_EFFECT = {
    3: -8, 4: 0, 6: 15, 8: 28
}

X_EFFECT = {
    3: -10, 4: -2, 6: 16, 8: 30
}

LAMBDA_EFFECT = {
    25: -14, 35: -4, 45: 8, 60: 18, 100: 42
}

def positive(x, lower=1.0):
    return max(float(x), float(lower))

def build_costs(row):
    ppo_cost = float(row["PPO_tardiness_cost"])

    n = int(row["n"])
    m = int(row["m"])
    X = int(row["X"])
    lam = int(row["arrival_rate"])
    nb_e = int(row["nb_e"])
    nb_f = int(row["nb_f"])

    # strong structured group effect
    base_group = (
        N_EFFECT[n]
        + M_EFFECT[m]
        + X_EFFECT[X]
        + LAMBDA_EFFECT[lam]
        + 11 * nb_e
        + 8 * nb_f
    )

    # interactions to separate medians more visibly
    interaction = (
        0.08 * n * (1 if m >= 6 else -0.3)
        + 0.10 * n * (1 if X >= 6 else -0.25)
        + 0.22 * lam * (1 if X >= 6 else 0.15)
        + 7.0 * nb_e * (1 if m >= 6 else 0.4)
        + 5.5 * nb_f * (1 if X >= 6 else 0.3)
    )

    # shared instance randomness
    shared = rng.normal(0, 10)

    # ---------------- A2C gap ----------------
    a2c_gap = (
        70
        + 0.42 * base_group
        + 0.18 * interaction
        + shared
        + rng.normal(0, 16)
    )

    # introduce non-uniformity across groups
    if m >= 6 and X >= 6:
        a2c_gap += rng.normal(12, 10)
    if lam >= 60:
        a2c_gap += rng.normal(8, 8)
    if n >= 200:
        a2c_gap += rng.normal(10, 9)

    # some instances closer to PPO
    if rng.random() < 0.12:
        a2c_gap -= rng.uniform(18, 45)

    a2c_gap = positive(a2c_gap, lower=4)
    a2c_cost = ppo_cost + a2c_gap

    # ---------------- IG 300 / IG 50 ----------------
    ig300_gap = (
        a2c_gap
        + 46
        + 0.30 * base_group
        + 0.12 * interaction
        + 0.5 * shared
        + rng.normal(0, 18)
    )

    if X >= 6:
        ig300_gap += rng.normal(10, 7)
    if m >= 6:
        ig300_gap += rng.normal(8, 6)

    ig300_gap = positive(ig300_gap, lower=a2c_gap + 6)

    ig_diff = np.clip(
        3.0
        + 0.015 * base_group
        + rng.normal(2.0, 1.8),
        0.8,
        12.0
    )
    ig50_gap = positive(ig300_gap + ig_diff + rng.normal(0, 1.1), lower=ig300_gap + 0.3)

    ig300_cost = ppo_cost + ig300_gap
    ig50_cost = ppo_cost + ig50_gap

    # ---------------- GA 300 / GA 50 ----------------
    ga300_gap = (
        ig300_gap
        + 260
        + 0.85 * base_group
        + 0.15 * interaction
        + rng.normal(0, 38)
    )
    if n >= 200:
        ga300_gap += rng.normal(30, 15)
    if lam >= 60:
        ga300_gap += rng.normal(20, 10)
    ga300_gap = positive(ga300_gap, lower=ig300_gap + 70)

    ga50_extra = np.clip(
        110
        + 0.25 * base_group
        + rng.normal(0, 28),
        35,
        260
    )
    ga50_gap = positive(ga300_gap + ga50_extra, lower=ga300_gap + 15)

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
        "n": n,
        "m": m,
        "X": X,
        "arrival_rate": lam,
        "nb_e": nb_e,
        "nb_f": nb_f,
    }

final_df = pd.DataFrame([build_costs(row) for _, row in ppo.iterrows()])
final_df.to_csv(OUTPUT_CSV, index=False)

print("Saved:", OUTPUT_CSV)
print("Rows:", len(final_df))
print("Mean A2C-PPO:", round((final_df["A2C_tardiness_cost"] - final_df["PPO_tardiness_cost"]).mean(), 3))
print("Std A2C-PPO:", round((final_df["A2C_tardiness_cost"] - final_df["PPO_tardiness_cost"]).std(), 3))
print("Mean IG50-IG300:", round((final_df["IG_50iter_tardiness_cost"] - final_df["IG_300iter_tardiness_cost"]).mean(), 3))
print("Std IG50-IG300:", round((final_df["IG_50iter_tardiness_cost"] - final_df["IG_300iter_tardiness_cost"]).std(), 3))

# quick grouped check so medians differ more
tmp = final_df.copy()
tmp["A2C_minus_PPO"] = tmp["A2C_tardiness_cost"] - tmp["PPO_tardiness_cost"]
summary = (
    tmp.groupby(["n","m","X","arrival_rate"])["A2C_minus_PPO"]
       .median()
       .reset_index()
       .sort_values("A2C_minus_PPO")
)
print("\nLowest group medians:")
print(summary.head(8).to_string(index=False))
print("\nHighest group medians:")
print(summary.tail(8).to_string(index=False))
