# compare_rule_A2A2_vs_seen.py
# -*- coding: utf-8 -*-
"""
Compare la règle A2/A2 au modèle PPO SEEN sur nbf1..4 et nbe1..4.
Sorties:
- CSV par instance: type, instance_id, m, n_jobs, n_modes, arrival_rate, best_rule_cost, seen_model_cost
- (Optionnel) CSV agrégés si --agg-out-prefix:
    * <prefix>_BOX.csv  : stats par groupe (min, Q1, median, Q3, mean, max)
    * <prefix>_HIST.csv : comptes et pourcentages (SEEN meilleur vs RULE meilleure)

Regroupements:
--regroup 1 : 8 sous-ensembles (m/X et n/Δt) AVEC REMISE
--regroup 2 : 16 sous-ensembles (n, m, X, Δt) disjoints
"""

import sys
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

import ray
from ray.tune.registry import register_env
from ray.rllib.env import PettingZooEnv
from ray.rllib.algorithms.ppo.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from gymnasium.spaces import Box, Discrete, Dict as GymDict

# ---------------------- Modèles RLlib (inchangés) ----------------------
class CustomModelRCF(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        self.fc1 = nn.Linear(obs_space['observation'].shape[0], model_config["fcnet_hiddens"][0])
        self.fc2 = nn.Linear(model_config["fcnet_hiddens"][0], model_config["fcnet_hiddens"][1])
        self.fc3 = nn.Linear(model_config["fcnet_hiddens"][1], model_config["fcnet_hiddens"][2])
        self.fc4 = nn.Linear(model_config["fcnet_hiddens"][2], num_outputs)
        self.value_branch = nn.Linear(model_config["fcnet_hiddens"][2], 1)
        self._features = None

    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]["observation"]
        mask = input_dict["obs"]["action_mask"]
        x = F.relu(self.fc1(obs)); x = F.relu(self.fc2(x)); x = F.relu(self.fc3(x))
        self._features = x
        logits = self.fc4(x)
        inf_mask = torch.clamp((1.0 - mask) * -1e9, min=-1e9, max=0.0)
        return logits + inf_mask, state

    def value_function(self):
        return torch.squeeze(self.value_branch(self._features), -1)

class CustomModelSCD(CustomModelRCF):
    pass

# ---------------------- Parsing CLI ----------------------
def parse_args():
    p = argparse.ArgumentParser("A2/A2 rule vs SEEN model")
    p.add_argument("--repo-root", type=Path, required=True, help="Chemin contenant environment/")
    p.add_argument("--data-root", type=Path, required=True, help="Dossier avec instances_test_*/jobs_test_*")
    p.add_argument("--system-times-csv", type=str, required=True, help="Nom CSV des system times")
    p.add_argument("--seen-ckpt", type=Path, required=True, help="Checkpoint du modèle SEEN")
    p.add_argument("--out-csv", type=Path, default=Path("rule_A2A2_vs_seen_all_non_availability.csv"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-episodes", type=int, default=None)
    # Nouveaux arguments pour agrégats
    p.add_argument("--agg-out-prefix", type=Path, default=None,
                   help="Préfixe des CSV agrégés (_BOX.csv, _HIST.csv). Si omis, pas d'agrégats.")
    p.add_argument("--regroup", type=int, choices=[1, 2], default=2,
                   help="1=8 sous-ensembles (m/X et n/Δt). 2=16 sous-ensembles (n,m,X,Δt).")
    return p.parse_args()

# ---------------------- Import/Création env ----------------------
def import_env(repo_root: Path):
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from environment.env import RMS_env
    return RMS_env

def make_eval_env(RMS_env, instances_csv: Path, jobs_csv: Path, system_times_csv_name: str):
    return PettingZooEnv(
        RMS_env.env(
            instances_data_path=str(instances_csv),
            setupTime=60,
            job_list_path=str(jobs_csv),
            breakdown_on=True,
            delay_percentage=10,
            delta_percentage=5,
            fraction=20,
            csv_file_name_of_final_system_time=system_times_csv_name,
        )
    )

def make_raw_env(RMS_env, instances_csv: Path, jobs_csv: Path, system_times_csv_name: str):
    return RMS_env.env(
        instances_data_path=str(instances_csv),
        setupTime=60,
        job_list_path=str(jobs_csv),
        breakdown_on=True,
        delay_percentage=10,
        delta_percentage=5,
        fraction=20,
        csv_file_name_of_final_system_time=system_times_csv_name,
    )

def build_ppo(checkpoint_path: Path):
    ModelCatalog.register_custom_model("custom_model_rcf", CustomModelRCF)
    ModelCatalog.register_custom_model("custom_model_scd", CustomModelSCD)
    config = (
        PPOConfig()
        .environment("RMS_eval", disable_env_checking=True)
        .env_runners(num_env_runners=2, batch_mode="truncate_episodes")
        .multi_agent(
            policies={
                "RCF": (
                    None,
                    GymDict({
                        "observation": Box(low=0.0, high=1.0, shape=(20,), dtype=np.float64),
                        "action_mask": Box(low=0, high=1, shape=(4,), dtype=np.int8),
                    }),
                    Discrete(4),
                    {"model": {"custom_model": "custom_model_rcf"}},
                ),
                "SCD": (
                    None,
                    GymDict({
                        "observation": Box(low=0.0, high=1.0, shape=(31,), dtype=np.float64),
                        "action_mask": Box(low=0, high=1, shape=(8,), dtype=np.int8),
                    }),
                    Discrete(8),
                    {"model": {"custom_model": "custom_model_scd"}},
                ),
            },
            policy_mapping_fn=lambda agent_id, *args, **kwargs: "RCF" if agent_id == "RCF" else "SCD",
        )
        .framework("torch")
        .experimental(_disable_preprocessor_api=True)
        .training(gamma=0.98, model={"fcnet_hiddens": [100, 100, 100]})
        .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
    )
    algo = config.build()
    algo.restore(str(checkpoint_path))
    return algo

# ---------------------- Évaluation ----------------------
def run_eval_seen(algo, env_pz, episodes: int, seed: int):
    env = env_pz.env
    rng = np.random.RandomState(seed)
    costs, ids = [], []
    m_list, njobs_list, nmodes_list, lam_list = [], [], [], []

    for _ in tqdm(range(episodes), desc="Seen episodes", ncols=100, leave=False):
        env.reset(seed=int(rng.randint(0, 1_000_000)))
        inst_id = getattr(env, "instance_id", None)
        if inst_id is None:
            raise RuntimeError("env.instance_id missing.")
        ids.append(int(inst_id))

        m_list.append(int(getattr(env, "number_of_machines", np.nan)))
        njobs_list.append(int(getattr(env, "number_of_jobs", np.nan)))
        nmodes_list.append(int(getattr(env, "number_of_modes", np.nan)))
        lam_list.append(float(getattr(env, "lambda_arrival_rate", np.nan)))

        for agent in env.agent_iter():
            obs, reward, term, trunc, info = env.last()
            if term or trunc:
                action = None
            else:
                pid = "RCF" if agent == "RCF" else "SCD"
                policy = algo.get_policy(pid)
                obs_wrapped = {
                    "observation": obs["observation"].astype(np.float64),
                    "action_mask": obs["action_mask"],
                }
                action, _, _ = policy.compute_single_action(obs_wrapped, explore=False)
            env.step(action)

        costs.append(float(env.total_tardiness_cost))

    meta = {"m": m_list, "n_jobs": njobs_list, "n_modes": nmodes_list, "arrival_rate": lam_list}
    return costs, meta, ids

def run_eval_rule(env_raw, episodes: int, seed: int, rcf_rule_idx: int, scd_rule_idx: int):
    rng = np.random.RandomState(seed)
    costs, ids = [], []
    m_list, njobs_list, nmodes_list, lam_list = [], [], [], []

    for _ in tqdm(range(episodes), desc="Rule A2/A2 episodes", ncols=100, leave=False):
        env_raw.reset(seed=int(rng.randint(0, 1_000_000)))
        inst_id = getattr(env_raw, "instance_id", None)
        if inst_id is None:
            raise RuntimeError("env.instance_id missing for rule.")
        ids.append(int(inst_id))

        m_list.append(int(getattr(env_raw, "number_of_machines", np.nan)))
        njobs_list.append(int(getattr(env_raw, "number_of_jobs", np.nan)))
        nmodes_list.append(int(getattr(env_raw, "number_of_modes", np.nan)))
        lam_list.append(float(getattr(env_raw, "lambda_arrival_rate", np.nan)))

        for agent in env_raw.agent_iter():
            obs, reward, term, trunc, info = env_raw.last()
            if term or trunc:
                action = None
            else:
                action = int(rcf_rule_idx) if agent == "RCF" else int(scd_rule_idx)
            env_raw.step(action)

        rule_cost = getattr(env_raw, "total_tardiness_cost", None)
        if rule_cost is None:
            raise RuntimeError("env.total_tardiness_cost missing for rule.")
        costs.append(float(rule_cost))

    meta = {"m": m_list, "n_jobs": njobs_list, "n_modes": nmodes_list, "arrival_rate": lam_list}
    return costs, meta, ids

# ---------------------- Regroupements & agrégats ----------------------
def bin_param_groups(n, m, X, arrival_rate):
    """Etiquettes 16-groupes disjoints."""
    def bin_n(v):  return "n{50,80}" if v in (50, 80) else "n{100,120,150}"
    def bin_m(v):  return "m{3,4}"   if v in (3, 4)  else "m{6,8}"
    def bin_X(v):  return "X{3,4}"   if v in (3, 4)  else "X{6,8}"
    def bin_dt(v): return "Δt{25,35,45}" if v in (25, 35, 45) else "Δt{60,100}"
    return f"{bin_n(n)} | {bin_m(m)} | {bin_X(X)} | {bin_dt(arrival_rate)}"

def all_16_labels():
    labels = []
    for n_lbl in ["n{50,80}", "n{100,120,150}"]:
        for m_lbl in ["m{3,4}", "m{6,8}"]:
            for X_lbl in ["X{3,4}", "X{6,8}"]:
                for dt_lbl in ["Δt{25,35,45}", "Δt{60,100}"]:
                    labels.append(f"{n_lbl} | {m_lbl} | {X_lbl} | {dt_lbl}")
    return labels

GROUP_DEFS_8 = [
    # 4 groupes m/X
    {"label": "m{3,4} | X{3,4}", "kind": "mx", "m_set": {3, 4}, "x_set": {3, 4}},
    {"label": "m{3,4} | X{6,8}", "kind": "mx", "m_set": {3, 4}, "x_set": {6, 8}},
    {"label": "m{6,8} | X{3,4}", "kind": "mx", "m_set": {6, 8}, "x_set": {3, 4}},
    {"label": "m{6,8} | X{6,8}", "kind": "mx", "m_set": {6, 8}, "x_set": {6, 8}},
    # 4 groupes n/Δt
    {"label": "n{50,80} | Δt{25,35,45}", "kind": "n_dt", "n_set": {50, 80}, "dt_set": {25, 35, 45}},
    {"label": "n{50,80} | Δt{60,100}", "kind": "n_dt", "n_set": {50, 80}, "dt_set": {60, 100}},
    {"label": "n{100,120,150} | Δt{25,35,45}", "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {25, 35, 45}},
    {"label": "n{100,120,150} | Δt{60,100}", "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {60, 100}},
]

def summary_stats(vals: np.ndarray) -> dict:
    """Stats SANS IQR ni outliers; moyenne incluse."""
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {"min": np.nan, "Q1": np.nan, "median": np.nan, "Q3": np.nan, "mean": np.nan, "max": np.nan}
    return {
        "min": float(np.min(v)),
        "Q1":  float(np.percentile(v, 25)),
        "median": float(np.percentile(v, 50)),
        "Q3":  float(np.percentile(v, 75)),
        "mean": float(np.mean(v)),
        "max": float(np.max(v)),
    }

def build_aggregates(df_instances: pd.DataFrame, agg_prefix: Path, regroup: int):
    """
    Construit les CSV agrégés à partir du DataFrame d'instances:
    colonnes nécessaires: m, n_jobs, n_modes, arrival_rate, best_rule_cost, seen_model_cost
    """
    df = df_instances.copy()
    # diff_rule_minus_seen > 0 => SEEN meilleur; < 0 => RULE meilleure
    df["diff_rule_minus_seen"] = df["best_rule_cost"] - df["seen_model_cost"]

    rows_box = []
    rows_hist = []

    if regroup == 2:
        # 16 groupes disjoints
        df["group"] = df.apply(
            lambda r: bin_param_groups(int(r["n_jobs"]), int(r["m"]), int(r["n_modes"]), int(r["arrival_rate"])),
            axis=1
        )
        labels = all_16_labels()
        for lbl in labels:
            sub = df[df["group"] == lbl]["diff_rule_minus_seen"].dropna().values
            st = summary_stats(sub)
            n_part, m_part, X_part, dt_part = [s.strip() for s in lbl.split("|")]
            rows_box.append({
                "n_label": n_part, "m_label": m_part, "X_label": X_part, "dt_label": dt_part,
                "min": st["min"], "Q1": st["Q1"], "median": st["median"], "Q3": st["Q3"], "mean": st["mean"], "max": st["max"],
            })

            d = df[df["group"] == lbl]["diff_rule_minus_seen"].dropna()
            seen_better = int((d > 0).sum())   # SEEN meilleur
            rule_better = int((d < 0).sum())   # RULE meilleure
            ties = int((d == 0).sum())
            total_no_ties = seen_better + rule_better
            seen_pct = (100.0 * seen_better / total_no_ties) if total_no_ties > 0 else 0.0
            rule_pct = (100.0 * rule_better / total_no_ties) if total_no_ties > 0 else 0.0
            rows_hist.append({
                "n_label": n_part, "m_label": m_part, "X_label": X_part, "dt_label": dt_part,
                "seen_better": seen_better, "rule_better": rule_better, "ties": ties,
                "total": int(len(d)), "total_no_ties": total_no_ties,
                "seen_pct_no_ties": round(seen_pct, 2), "rule_pct_no_ties": round(rule_pct, 2),
            })

    else:
        # 8 sous-ensembles AVEC REMISE
        for g in GROUP_DEFS_8:
            if g["kind"] == "mx":
                sub_df = df[(df["m"].isin(g["m_set"])) & (df["n_modes"].isin(g["x_set"]))]
                n_label = "-"
                dt_label = "-"
                m_label = f"m{{{','.join(map(str, sorted(g['m_set'])))}}}"
                X_label = f"X{{{','.join(map(str, sorted(g['x_set'])))}}}"
            else:
                sub_df = df[(df["n_jobs"].isin(g["n_set"])) & (df["arrival_rate"].isin(g["dt_set"]))]
                m_label = "-"
                X_label = "-"
                n_label = f"n{{{','.join(map(str, sorted(g['n_set'])))}}}"
                dt_label = f"Δt{{{','.join(map(str, sorted(g['dt_set'])))}}}"

            vals = sub_df["diff_rule_minus_seen"].dropna().values
            st = summary_stats(vals)
            rows_box.append({
                "n_label": n_label, "m_label": m_label, "X_label": X_label, "dt_label": dt_label,
                "min": st["min"], "Q1": st["Q1"], "median": st["median"], "Q3": st["Q3"], "mean": st["mean"], "max": st["max"],
            })

            d = sub_df["diff_rule_minus_seen"].dropna()
            seen_better = int((d > 0).sum())
            rule_better = int((d < 0).sum())
            ties = int((d == 0).sum())
            total_no_ties = seen_better + rule_better
            seen_pct = (100.0 * seen_better / total_no_ties) if total_no_ties > 0 else 0.0
            rule_pct = (100.0 * rule_better / total_no_ties) if total_no_ties > 0 else 0.0
            rows_hist.append({
                "n_label": n_label, "m_label": m_label, "X_label": X_label, "dt_label": dt_label,
                "seen_better": seen_better, "rule_better": rule_better, "ties": ties,
                "total": int(len(d)), "total_no_ties": total_no_ties,
                "seen_pct_no_ties": round(seen_pct, 2), "rule_pct_no_ties": round(rule_pct, 2),
            })

    # Écriture CSV
    box_df = pd.DataFrame(rows_box, columns=[
        "n_label","m_label","X_label","dt_label","min","Q1","median","Q3","mean","max"
    ])
    box_df[["min","Q1","median","Q3","mean","max"]] = \
        box_df[["min","Q1","median","Q3","mean","max"]].round(2)
    box_df.to_csv(agg_prefix.with_name(agg_prefix.name + "_BOX.csv"), index=False, float_format="%.2f")

    hist_df = pd.DataFrame(rows_hist, columns=[
        "n_label","m_label","X_label","dt_label",
        "seen_better","rule_better","ties","total","total_no_ties",
        "seen_pct_no_ties","rule_pct_no_ties"
    ])
    hist_df.to_csv(agg_prefix.with_name(agg_prefix.name + "_HIST.csv"), index=False)

    print(f"Saved aggregates: {agg_prefix.with_name(agg_prefix.name + '_BOX.csv')}")
    print(f"Saved aggregates: {agg_prefix.with_name(agg_prefix.name + '_HIST.csv')}")

# ---------------------- Main ----------------------
def main():
    args = parse_args()
    RMS_env = import_env(args.repo_root)

    # Environnement d'évaluation (dummy pour construire l'algo)
    def env_creator(_):
        dummy_i = args.data_root / "instances_test_nbf1_metadata.csv"
        dummy_j = args.data_root / "jobs_test_nbf1.csv"
        if not dummy_i.exists() or not dummy_j.exists():
            cands = list(args.data_root.glob("instances_test_*_metadata.csv"))
            if not cands:
                raise FileNotFoundError(f"No instances_test_*_metadata.csv under {args.data_root}")
            dummy_i = cands[0]
            dummy_j = Path(str(dummy_i).replace("_metadata.csv", ".csv")).with_name(
                dummy_i.name.replace("instances_", "jobs_").replace("_metadata.csv", ".csv")
            )
        return make_eval_env(RMS_env, dummy_i, dummy_j, args.system_times_csv)

    register_env("RMS_eval", env_creator)

    ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)
    try:
        seen_algo = build_ppo(args.seen_ckpt)

        TYPES = [f"nbf{i}" for i in range(1, 5)] + [f"nbe{i}" for i in range(1, 5)]
        rows = []

        for t in TYPES:
            inst_csv = args.data_root / f"instances_test_{t}_metadata.csv"
            jobs_csv = args.data_root / f"jobs_test_{t}.csv"
            if not inst_csv.exists() or not jobs_csv.exists():
                print(f"[WARN] Missing data for {t}: {inst_csv.name} / {jobs_csv.name}. Skipping.")
                continue

            n_instances = len(pd.read_csv(inst_csv))
            episodes = n_instances if args.max_episodes is None else min(args.max_episodes, n_instances)

            # Évaluer SEEN
            env_seen = make_eval_env(RMS_env, inst_csv, jobs_csv, args.system_times_csv)
            seen_costs, seen_meta, seen_ids = run_eval_seen(seen_algo, env_seen, episodes=episodes, seed=args.seed)

            # Évaluer RULE (A2/A2 ⇒ index 1 zero-based)
            env_rule = make_raw_env(RMS_env, inst_csv, jobs_csv, args.system_times_csv)
            rule_costs, rule_meta, rule_ids = run_eval_rule(
                env_rule, episodes=episodes, seed=args.seed + 17, rcf_rule_idx=1, scd_rule_idx=1
            )

            # Rassembler
            seen_map = {int(i): float(c) for i, c in zip(seen_ids, seen_costs)}
            rule_map = {int(i): float(c) for i, c in zip(rule_ids, rule_costs)}

            m_map   = {int(i): v for i, v in zip(seen_ids, seen_meta["m"])}
            nj_map  = {int(i): v for i, v in zip(seen_ids, seen_meta["n_jobs"])}
            nm_map  = {int(i): v for i, v in zip(seen_ids, seen_meta["n_modes"])}
            la_map  = {int(i): v for i, v in zip(seen_ids, seen_meta["arrival_rate"])}

            common = sorted(set(seen_map.keys()) & set(rule_map.keys()))
            if not common:
                print(f"[WARN] No overlapping instance_id between seen and rule for {t}.")
                continue

            for iid in common:
                rows.append({
                    "type": t,
                    "instance_id": iid,
                    "m": m_map.get(iid, np.nan),
                    "n_jobs": nj_map.get(iid, np.nan),
                    "n_modes": nm_map.get(iid, np.nan),
                    "arrival_rate": la_map.get(iid, np.nan),
                    "best_rule_cost": rule_map[iid],
                    "seen_model_cost": seen_map[iid],
                })

        if not rows:
            print("No results. Check paths and checkpoint.")
            return

        # CSV par instance (toujours)
        df = pd.DataFrame(rows)
        df = df[["type", "instance_id", "m", "n_jobs", "n_modes", "arrival_rate", "best_rule_cost", "seen_model_cost"]]
        df.to_csv(args.out_csv, index=False)
        print(f"Saved -> {args.out_csv.resolve()}")

        # CSV d'agrégats (optionnel)
        if args.agg_out_prefix is not None:
            # Remapper pour l’agrégat: on ne mélange pas les types, on agrège tout ensemble (comme demandé)
            df_for_agg = df.copy()
            # Construire agrégats selon --regroup
            build_aggregates(df_for_agg, args.agg_out_prefix, args.regroup)

    finally:
        ray.shutdown()

if __name__ == "__main__":
    main()
