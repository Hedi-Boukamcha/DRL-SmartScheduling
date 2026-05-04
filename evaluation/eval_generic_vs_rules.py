# eval_generic_vs_rules.py
# -*- coding: utf-8 -*-
"""
Evaluate PPO vs best rule-based strategy on ONE pre-generated filtered dataset.

Usage examples (exactly ONE flag at a time):
  python eval_generic_vs_rules.py --n 50
  python eval_generic_vs_rules.py --m 3
  python eval_generic_vs_rules.py --X 4
  python eval_generic_vs_rules.py --arrival_rate 35
  python eval_generic_vs_rules.py --nb_f 0     # 0 corresponds to files with suffix 'nb_fdash'
  python eval_generic_vs_rules.py --nb_e 0     # 0 corresponds to files with suffix 'nb_edash'
"""

import argparse
import itertools
import time
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np

import ray
from ray.tune.registry import register_env
from ray.rllib.env import PettingZooEnv
from ray.rllib.algorithms.ppo.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from gymnasium.spaces import Box, Discrete, Dict as GymDict

# Torch / models
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.framework import try_import_torch
torch, nn = try_import_torch()
import torch.nn.functional as F

# ======== USER PATHS ========
REPO_ROOT = Path("/home/wakhe5/projects/def-adhaj/wakhe5/DRL-SmartScheduling")
CHECKPOINT_PATH = REPO_ROOT / "checkpoints/training_generic_model"
SYSTEM_TIMES_CSV  = REPO_ROOT / "final_system_times_40000.csv"

WORK_DIR   = REPO_ROOT / "comparison_pipeline_work"
REPORTS_DIR = REPO_ROOT / "reports"
WORK_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ======== EVAL SETTINGS ========
PPO_EPISODES = 1
RULE_EPISODES = 1
RANDOM_SEED = 42

PARAMS_ORDER = ["n", "m", "X", "arrival_rate", "nb_f", "nb_e"]

# ======== CLI ========
def parse_args():
    p = argparse.ArgumentParser(description="Evaluate PPO vs best rule-based on a pre-generated filtered dataset.")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--m", type=int, default=None)
    p.add_argument("--X", type=int, default=None)
    p.add_argument("--arrival_rate", type=int, default=None)
    p.add_argument("--nb_f", type=int, default=None)
    p.add_argument("--nb_e", type=int, default=None)
    args = p.parse_args()

    # Ensure exactly ONE param is provided
    provided = [(k, getattr(args, k)) for k in PARAMS_ORDER if getattr(args, k) is not None]
    if len(provided) != 1:
        raise SystemExit("You must pass exactly ONE parameter (e.g., --n 50).")
    return args

# ======== PYTHONPATH & ENV IMPORT ========
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from environment.env import RMS_env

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
            csv_file_name_of_final_system_time=str(SYSTEM_TIMES_CSV.name),
        )
    )

# ======== FILE DISCOVERY (no data regeneration) ========
def _value_label_for_filename(param: str, val: int) -> str:
    # nb_f/nb_e: 0 is stored as "dash" in filenames
    if param in ("nb_f", "nb_e") and val == 0:
        return "dash"
    return str(val)

def _pick_latest(glob_pattern: str) -> Optional[Path]:
    candidates = sorted(WORK_DIR.glob(glob_pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None

def find_filtered_pair(param: str, value: int) -> Tuple[Path, Path]:
    """
    Find the most recent (instances, jobs) pair whose filenames include the suffix:
      instances_filtered_{param}{label}_*.csv
      jobs_filtered_{param}{label}_*.csv
    where label = 'dash' for nb_f/nb_e == 0, else the value as-is.
    """
    label = _value_label_for_filename(param, value)
    inst_pattern = f"instances_filtered_{param}{label}_*.csv"
    jobs_pattern = f"jobs_filtered_{param}{label}_*.csv"

    inst_path = _pick_latest(inst_pattern)
    jobs_path = _pick_latest(jobs_pattern)

    if not inst_path or not jobs_path:
        # help message: show a few available matching-ish files
        msg_lines = [f"No pre-generated filtered files found for {param}={value} (label={label}).",
                     f"Looked for: {inst_pattern} and {jobs_pattern} in {WORK_DIR}",
                     "Here are a few existing filtered files:"]
        sample = sorted(WORK_DIR.glob("instances_filtered_*.csv"))[:10]
        for p in sample:
            msg_lines.append(f"  - {p.name}")
        raise FileNotFoundError("\n".join(msg_lines))

    return inst_path, jobs_path

# ======== MODELS ========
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
        x = F.relu(self.fc1(obs)); x = F.relu(self.fc2(x)); x = F.relu(self.fc3(x))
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
        x = F.relu(self.fc1(obs)); x = F.relu(self.fc2(x)); x = F.relu(self.fc3(x))
        self._features = x
        logits = self.fc4(x)
        inf_mask = torch.clamp((1.0 - mask) * -1e9, min=-1e9, max=0.0)
        return logits + inf_mask, state

    def value_function(self):
        return torch.squeeze(self.value_branch(self._features), -1)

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

# ======== EVAL HELPERS ========
def run_one_pass_ppo(algo, env_pz) -> float:
    env = env_pz.env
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
    best_cost = float("inf")
    best_pair = (None, None)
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
                    action = r_idx if agent == "RCF" else s_idx
                env.step(action)
            costs.append(env.total_tardiness_cost)
        avg_cost = float(np.mean(costs))
        if avg_cost < best_cost:
            best_cost = avg_cost
            best_pair = (r_idx, s_idx)
    return best_cost, best_pair

def _filter_suffix(filters: Dict) -> str:
    parts = []
    for k in PARAMS_ORDER:
        v = filters.get(k)
        if v is None:
            continue
        if k in ("nb_f", "nb_e") and v == 0:
            parts.append(f"{k}dash")
        else:
            parts.append(f"{k}{v}")
    return "_".join(parts) if parts else "all"

def write_report(filters: Dict, n_instances: int,
                 ppo_score: float,
                 best_rule_cost: float, best_pair: Tuple[int, int],
                 out_dir: Path):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suffix = _filter_suffix(filters)
    txt_path = out_dir / f"report_generic_vs_rules_{suffix}_{stamp}.txt"
    csv_path = out_dir / f"best_rule_summary_{suffix}_{stamp}.csv"

    lines = []
    lines.append("Generic PPO vs Best Rule-based Strategy\n")
    lines.append(f"Date: {time.ctime()}\n")
    lines.append("Fixed parameter:\n")
    for k in PARAMS_ORDER:
        v = filters.get(k)
        if v is not None:
            label = "0 or -" if (k in ("nb_f","nb_e") and v == 0) else str(v)
            lines.append(f"  - {k}: {label}\n")
    lines.append(f"\nNumber of test instances matched: {n_instances}\n")
    lines.append(f"\nPPO score (avg total tardiness): {ppo_score:.3f}\n")
    lines.append(f"Best rule-based strategy: RCF=A{best_pair[0]+1}, SCD=A{best_pair[1]+1}\n")
    lines.append(f"Best rule score (avg total tardiness): {best_rule_cost:.3f}\n")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    import csv as _csv
    with open(csv_path, "w", newline="") as f:
        writer = _csv.DictWriter(f, fieldnames=[
            "n", "m", "X", "arrival_rate", "nb_f", "nb_e",
            "num_instances",
            "ppo_score",
            "best_rcf_rule", "best_scd_rule", "best_rule_score",
        ])
        writer.writeheader()
        writer.writerow({
            "n": filters.get("n"),
            "m": filters.get("m"),
            "X": filters.get("X"),
            "arrival_rate": filters.get("arrival_rate"),
            "nb_f": filters.get("nb_f"),
            "nb_e": filters.get("nb_e"),
            "num_instances": n_instances,
            "ppo_score": round(ppo_score, 6),
            "best_rcf_rule": f"A{best_pair[0]+1}",
            "best_scd_rule": f"A{best_pair[1]+1}",
            "best_rule_score": round(best_rule_cost, 6),
        })

    print(f"\nReport written to: {txt_path}")
    print(f"CSV summary written to: {csv_path}")

def main():
    args = parse_args()

    # Identify which single param/value was provided
    fixed = [(k, getattr(args, k)) for k in PARAMS_ORDER if getattr(args, k) is not None][0]
    param, value = fixed

    # 1) Locate pre-generated filtered files
    instances_f, jobs_f = find_filtered_pair(param, value)
    print(f"Using filtered files:\n  - {instances_f.name}\n  - {jobs_f.name}")

    # 2) Register env bound to those files
    def env_creator(_):
        return make_eval_env(instances_f, jobs_f)
    register_env("RMS_eval", env_creator)

    # 3) ray + PPO restore + evaluation
    ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)
    try:
        algo = build_ppo()
        env_pz = make_eval_env(instances_f, jobs_f)
        ppo_score = run_one_pass_ppo(algo, env_pz)
        print(f"PPO (avg total tardiness): {ppo_score:.3f}")

        best_rule_cost, best_pair = run_rules_grid(make_eval_env, instances_f, jobs_f)
        print(f"Best rule: RCF=A{best_pair[0]+1}, SCD=A{best_pair[1]+1} -> {best_rule_cost:.3f}")
    finally:
        ray.shutdown()

    # 4) we cannot know n_instances without reading the instances CSV; do a quick count
    import pandas as pd
    df_filtered = pd.read_csv(instances_f)
    filters = {k: None for k in PARAMS_ORDER}
    filters[param] = value

    write_report(
        filters=filters,
        n_instances=len(df_filtered),
        ppo_score=ppo_score,
        best_rule_cost=best_rule_cost,
        best_pair=best_pair,
        out_dir=REPORTS_DIR,
    )

if __name__ == "__main__":
    main()
