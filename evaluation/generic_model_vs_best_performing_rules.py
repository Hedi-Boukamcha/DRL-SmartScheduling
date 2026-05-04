# make_report_generic_vs_rules.py
# -*- coding: utf-8 -*-
"""
Pipeline: evaluate generic PPO vs best rule-based strategy on a filtered subset of test instances.

Outputs:
- reports/report_generic_vs_rules_<stamp>.txt (human-readable summary)
- reports/best_rule_summary_<stamp>.csv (machine-readable)
- temp filtered CSVs used by the env (under work_dir/)
"""

import os
import argparse
import csv
import json
import time
import itertools
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import ray
from ray.tune.registry import register_env
from ray.rllib.env import PettingZooEnv
from ray.rllib.algorithms.ppo.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from gymnasium.spaces import Box, Discrete, Dict as GymDict

import torch
import torch.nn as nn
import torch.nn.functional as F

# ======== USER PATHS (adjust if needed) ========
REPO_ROOT = Path("/home/wael/myprojects/RMSWithRL")
CHECKPOINT_PATH = REPO_ROOT / "checkpoints/training_results_with_breakdowns_in_all_dataset"

# Full test data (unfiltered)
INSTANCES_META_CSV = REPO_ROOT / "new_instances/instances_test_for_generic_model_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv"
JOBS_CSV          = REPO_ROOT / "new_instances/jobs_test_for_generic_model_per_type_all_n_m_X_arrival_rate_nb_f_nb_e.csv"
SYSTEM_TIMES_CSV  = REPO_ROOT / "final_system_times_40000.csv"  # required by your env signature

# Working dir for filtered files & outputs
WORK_DIR = REPO_ROOT / "comparison_pipeline_work"
REPORTS_DIR = REPO_ROOT / "reports"
WORK_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ======== FILTERS ========
# Set any of these to None to ignore, or set a value to filter on it.
FILTERS = {
    "n": None,         # number_of_jobs
    "m": None,       # number_of_machines
    "X": None,       # number_of_modes
    "arrival_rate": None,  # lambda
    "nb_f": None,    # unavailabilities in first half
    "nb_e": None,    # unavailabilities in second half (in your CSV it's '-' sometimes)
}

# Number of episodes to roll through the filtered instance list.
# Your env iterates across instances internally. One pass is typically enough.
PPO_EPISODES = 1
RULE_EPISODES = 1  # same as PPO for apples-to-apples (increase if you want averaging over multiple passes)

RANDOM_SEED = 42

# ======== CUSTOM TORCH MODELS (copied from your snippet) ========
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.framework import try_import_torch
torch, nn = try_import_torch()

class CustomModelRCF(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        self.fc1 = nn.Linear(obs_space['observation'].shape[0], model_config["fcnet_hiddens"][0])
        self.fc2 = nn.Linear(model_config["fcnet_hiddens"][0], model_config["fcnet_hiddens"][1])
        self.fc3 = nn.Linear(model_config["fcnet_hiddens"][1], model_config["fcnet_hiddens"][2])
        self.fc4 = nn.Linear(model_config["fcnet_hiddens"][2], num_outputs)
        self.value_branch = nn.Linear(model_config["fcnet_hiddens"][2], 1)

    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]["observation"]
        mask = input_dict["obs"]["action_mask"]
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        self._features = x
        logits = self.fc4(x)
        inf_mask = torch.clamp((1.0 - mask) * -1e9, min=-1e9, max=0.0)
        return logits + inf_mask, state

    def value_function(self):
        return torch.squeeze(self.value_branch(self._features), -1)

class CustomModelSCD(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        self.fc1 = nn.Linear(obs_space['observation'].shape[0], model_config["fcnet_hiddens"][0])
        self.fc2 = nn.Linear(model_config["fcnet_hiddens"][0], model_config["fcnet_hiddens"][1])
        self.fc3 = nn.Linear(model_config["fcnet_hiddens"][1], model_config["fcnet_hiddens"][2])
        self.fc4 = nn.Linear(model_config["fcnet_hiddens"][2], num_outputs)
        self.value_branch = nn.Linear(model_config["fcnet_hiddens"][2], 1)

    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]["observation"]
        mask = input_dict["obs"]["action_mask"]
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        self._features = x
        logits = self.fc4(x)
        inf_mask = torch.clamp((1.0 - mask) * -1e9, min=-1e9, max=0.0)
        return logits + inf_mask, state

    def value_function(self):
        return torch.squeeze(self.value_branch(self._features), -1)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate PPO vs best rule-based strategy on a filtered subset.")
    p.add_argument("--n", type=int, default=None, help="Number of jobs")
    p.add_argument("--m", type=int, default=None, help="Number of machines")
    p.add_argument("--X", type=int, default=None, help="Number of production modes")
    p.add_argument("--arrival_rate", type=int, default=None, help="Average inter-arrival time (lambda)")
    p.add_argument("--nb_f", type=int, default=None, help="Unavailabilities in first half")
    # nb_e can be '-', so accept string; we'll keep it as-is if provided
    p.add_argument("--nb_e", default=None, help="Unavailabilities in second half (int or '-')")
    return p.parse_args()

# ======== ENV FACTORIES ========
# Note: we import your env after setting up PYTHONPATH if needed.
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from environment.env import RMS_env  # your PettingZoo env wrapper

def make_eval_env(instances_csv: Path, jobs_csv: Path):
    return PettingZooEnv(
        RMS_env.env(
            instances_data_path=str(instances_csv),
            setupTime=60,
            job_list_path=str(jobs_csv),
            breakdown_on=True,
            delay_percentage=10,
            delta_percentage=5,
            fraction=20,
            csv_file_name_of_final_system_time=str(SYSTEM_TIMES_CSV.name),  # the file name; your env reads it relative to cwd
        )
    )

# ======== DATA FILTERING ========
def filter_instances(meta_csv: Path, jobs_csv: Path, out_dir: Path, filters: Dict) -> Tuple[Path, Path, pd.DataFrame]:
    df = pd.read_csv(meta_csv)

    # apply filters
    mask = pd.Series(True, index=df.index)
    for key, val in filters.items():
        if val is not None:
            mask &= (df[key] == val)

    df_f = df[mask].copy()
    if df_f.empty:
        raise ValueError(f"No instances match filters: {filters}")

    # build filtered jobs by concatenating ORIGINAL slices in ascending original start order
    jobs_df = pd.read_csv(jobs_csv)
    df_f = df_f.sort_values("start").copy()

    pieces = []
    new_starts, new_ends = [], []
    cursor = 0

    for _, row in df_f.iterrows():
        old_s = int(row["start"])
        old_e = int(row["end"])
        length = old_e - old_s
        if length < 0:
            raise ValueError(f"Negative slice length for instance_id={row['instance_id']}: start={old_s}, end={old_e}")

        # append the original slice
        piece = jobs_df.iloc[old_s:old_e].copy()
        pieces.append(piece)

        # assign NEW offsets relative to the concatenated filtered jobs file
        new_starts.append(cursor)
        cursor += length
        new_ends.append(cursor)

    # write filtered jobs
    jobs_f = pd.concat(pieces, axis=0, ignore_index=True)

    # update start/end to NEW offsets
    df_f.loc[:, "start"] = new_starts
    df_f.loc[:, "end"] = new_ends
    df_f = df_f.reset_index(drop=True)

    # sanity check
    assert len(jobs_f) == (df_f["end"] - df_f["start"]).sum(), \
        f"Mismatch: jobs rows={len(jobs_f)} vs sum of lengths={(df_f['end']-df_f['start']).sum()}"

    # write outputs
    stamp = time.strftime("%Y%m%d_%H%M%S")
    instances_out = out_dir / f"instances_filtered_{stamp}.csv"
    jobs_out      = out_dir / f"jobs_filtered_{stamp}.csv"
    df_f.to_csv(instances_out, index=False)
    jobs_f.to_csv(jobs_out, index=False)

    return instances_out, jobs_out, df_f
# ======== RL CONFIG ========
def build_ppo():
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
    algo.restore(str(CHECKPOINT_PATH))
    return algo

# ======== EVALUATION HELPERS ========
def run_one_pass_ppo(algo, env_pz) -> float:
    """Run a single pass through env instances (one episode) and return total tardiness cost."""
    env = env_pz.env  # unwrap to raw AEC env
    np.random.seed(RANDOM_SEED)
    costs = []

    for _ in range(PPO_EPISODES):
        env.reset(seed=RANDOM_SEED)
        for agent in env.agent_iter():
            obs, reward, term, trunc, info = env.last()
            if term or trunc:
                action = None
            else:
                policy_id = "RCF" if agent == "RCF" else "SCD"
                policy = algo.get_policy(policy_id)
                obs_wrapped = {
                    "observation": obs["observation"].astype(np.float64),
                    "action_mask": obs["action_mask"],
                }
                action, _, _ = policy.compute_single_action(obs_wrapped, explore=False)
            env.step(action)
        costs.append(env.total_tardiness_cost)
    return float(np.mean(costs))

def run_rules_grid(env_factory, instances_csv: Path, jobs_csv: Path) -> Tuple[float, Tuple[int, int]]:
    """Evaluate every (rcf_rule, scd_rule) pair, return (best_cost, best_pair)."""
    # Legends
    rcf_action_legend = ["A1", "A2", "A3", "A4"]
    scd_action_legend = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]

    best_cost = float("inf")
    best_pair = (None, None)

    # Cartesian product over indices (0-based)
    for r_idx, s_idx in itertools.product(range(4), range(8)):
        env_pz = env_factory(instances_csv, jobs_csv)
        env = env_pz.env
        costs = []
        for _ in range(RULE_EPISODES):
            env.reset(seed=RANDOM_SEED)
            for agent in env.agent_iter():
                obs, reward, term, trunc, info = env.last()
                if term or trunc:
                    action = None
                else:
                    # Just dispatch the fixed rule index (the env enforces masks)
                    action = r_idx if agent == "RCF" else s_idx
                env.step(action)
            costs.append(env.total_tardiness_cost)

        avg_cost = float(np.mean(costs))
        if avg_cost < best_cost:
            best_cost = avg_cost
            best_pair = (r_idx, s_idx)

    return best_cost, best_pair

# add this small helper above write_report
def _filter_suffix(filters: Dict) -> str:
    key_order = ["n", "m", "X", "arrival_rate", "nb_f", "nb_e"]
    alias = {"arrival_rate": "lambda"}  # shorter name in filenames
    parts = []
    for k in key_order:
        v = filters.get(k)
        if v is None:
            continue
        val = "dash" if v == "-" else str(v)
        parts.append(f"{alias.get(k, k)}{val}")
    return "_".join(parts) if parts else "all"

# then modify write_report like this
def write_report(filters: Dict, n_instances: int,
                 ppo_score: float,
                 best_rule_cost: float, best_pair: Tuple[int, int],
                 out_dir: Path):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suffix = _filter_suffix(filters)  # <-- NEW
    txt_path = out_dir / f"report_generic_vs_rules_{suffix}_{stamp}.txt"
    csv_path = out_dir / f"best_rule_summary_{suffix}_{stamp}.csv"
    # human-readable
    lines = []
    lines.append("Generic PPO vs Best Rule-based Strategy\n")
    lines.append(f"Date: {time.ctime()}\n")
    lines.append("Fixed parameters (filters):\n")
    for k, v in filters.items():
        lines.append(f"  - {k}: {v if v is not None else 'ANY'}\n")
    lines.append(f"\nNumber of test instances matched: {n_instances}\n")
    lines.append(f"\nPPO score (avg total tardiness): {ppo_score:.3f}\n")
    lines.append(f"Best rule-based strategy: RCF=A{best_pair[0]+1}, SCD=A{best_pair[1]+1}\n")
    lines.append(f"Best rule score (avg total tardiness): {best_rule_cost:.3f}\n")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    # machine-readable
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "n", "m", "X", "arrival_rate", "nb_f", "nb_e",
            "num_instances",
            "ppo_score",
            "best_rcf_rule", "best_scd_rule", "best_rule_score",
        ])
        writer.writeheader()
        writer.writerow({
            "n": filters["n"], "m": filters["m"], "X": filters["X"],
            "arrival_rate": filters["arrival_rate"],
            "nb_f": filters["nb_f"], "nb_e": filters["nb_e"],
            "num_instances": n_instances,
            "ppo_score": round(ppo_score, 6),
            "best_rcf_rule": f"A{best_pair[0]+1}",
            "best_scd_rule": f"A{best_pair[1]+1}",
            "best_rule_score": round(best_rule_cost, 6),
        })

    print(f"\nReport written to: {txt_path}")
    print(f"CSV summary written to: {csv_path}")

# ======== MAIN ========
def main():

    args = parse_args()
    FILTERS = {
        "n": args.n,
        "m": args.m,
        "X": args.X,
        "arrival_rate": args.arrival_rate,
        "nb_f": args.nb_f,
        "nb_e": args.nb_e if args.nb_e is None else (args.nb_e if args.nb_e == "-" else int(args.nb_e)),
    }
    # 1) Filter instances + build filtered CSVs
    instances_f, jobs_f, df_filtered = filter_instances(
        INSTANCES_META_CSV, JOBS_CSV, WORK_DIR, FILTERS
    )
    print(f"Filtered instances saved to: {instances_f}")
    print(f"Filtered jobs saved to:      {jobs_f}")
    print(f"Matched instances: {len(df_filtered)}")

    # 2) Prepare env registration (point to filtered files)
    def env_creator(_):
        return make_eval_env(instances_f, jobs_f)
    register_env("RMS_eval", env_creator)

    # 3) Init Ray + build PPO and restore checkpoint
    ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)

    try:
        algo = build_ppo()

        # 4) PPO evaluation
        env_pz = make_eval_env(instances_f, jobs_f)
        ppo_score = run_one_pass_ppo(algo, env_pz)
        print(f"PPO (avg total tardiness): {ppo_score:.3f}")

        # 5) Rules grid search
        best_rule_cost, best_pair = run_rules_grid(make_eval_env, instances_f, jobs_f)
        print(f"Best rule: RCF=A{best_pair[0]+1}, SCD=A{best_pair[1]+1} -> {best_rule_cost:.3f}")

    finally:
        ray.shutdown()

    # 6) Report
    write_report(
        filters=FILTERS,
        n_instances=len(df_filtered),
        ppo_score=ppo_score,
        best_rule_cost=best_rule_cost,
        best_pair=best_pair,
        out_dir=REPORTS_DIR,
    )

if __name__ == "__main__":
    main()
