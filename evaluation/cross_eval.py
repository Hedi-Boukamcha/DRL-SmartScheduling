# cross_eval.py
# -*- coding: utf-8 -*-

import argparse
import csv
from pathlib import Path
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import ray
from ray.tune.registry import register_env
from ray.rllib.env import PettingZooEnv
from ray.rllib.algorithms.ppo.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from gymnasium.spaces import Box, Discrete, Dict as GymDict
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from tqdm import tqdm

# ----------------------------
# Custom Torch models
# ----------------------------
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

# ----------------------------
# CLI
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Cross-evaluate RLlib PPO checkpoints across RMS complexities.")
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--system-times-csv", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("cross_eval_results.csv"))
    p.add_argument("--eval", action="append", required=True,
                   help=("Format: train=<Small|Medium|Hard|Generic>,"
                         "ckpt=<checkpoint_path>,tests=<Small|Medium|Hard[, ...]>"))
    p.add_argument("--max-episodes", type=int, default=None)
    return p.parse_args()

def parse_eval_spec(spec: str):
    """
    Parse a spec like:
      "train=Generic,ckpt=/path/to/ckpt,tests=Small,Medium,Hard"

    This function allows commas inside the tests list by splitting the head and
    taking everything after 'tests=' as a single value.
    """
    parts = {}

    spec = spec.strip()
    if not spec:
        raise ValueError("Empty --eval spec")

    if "tests=" in spec:
        head, _, tail = spec.partition("tests=")  # tail may contain commas
        # parse head by comma-separated key=value
        for item in head.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Bad token in --eval (missing '='): {item!r} within {spec!r}")
            k, v = item.split("=", 1)
            parts[k.strip().lower()] = v.strip()
        parts["tests"] = tail.strip()
    else:
        # no tests= provided (unexpected), fall back to simple parsing
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Bad token in --eval (missing '='): {item!r} within {spec!r}")
            k, v = item.split("=", 1)
            parts[k.strip().lower()] = v.strip()

    # normalize values
    norm = {"small": "Small", "medium": "Medium", "hard": "Hard", "generic": "Generic"}

    if "train" not in parts or "ckpt" not in parts or "tests" not in parts:
        raise ValueError(f"--eval must include train=..., ckpt=..., tests=... ; got {spec!r}")

    train = norm.get(parts["train"].lower(), parts["train"])
    ckpt = Path(parts["ckpt"])
    tests = [norm.get(t.strip().lower(), t.strip()) for t in parts["tests"].split(",") if t.strip()]

    if not tests:
        raise ValueError(f"No tests found in --eval: {spec!r}")

    return train, ckpt, tests

# ----------------------------
# Env + PPO loader
# ----------------------------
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

# ----------------------------
# Evaluation loop
# ----------------------------
def run_eval_once(algo, env_pz, episodes: int, seed: int):
    """
    Run evaluation and return the list of per-episode total tardiness costs.
    """
    env = env_pz.env
    np.random.seed(seed)
    costs = []

    for _ in tqdm(range(episodes), desc="Episodes", ncols=100):
        env.reset(seed=seed)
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

    return costs

# ----------------------------
# Main
# ----------------------------
def main():
    args = parse_args()
    RMS_env = import_env(args.repo_root)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_rows = []

    ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)

    try:
        # Build full job list for progress bar
        jobs = []
        for spec in args.eval:
            train_complexity, ckpt_path, test_list = parse_eval_spec(spec)
            for test_complexity in test_list:
                jobs.append((train_complexity, ckpt_path, test_complexity))

        # Collect per-episode costs by test set and training origin
        # costs_by_test[<TestComplexity>] = {
        #   "Generic": [...],
        #   "Small": [...],
        #   "Medium": [...],
        #   "Hard": [...]
        # }
        costs_by_test = { "Small": {}, "Medium": {}, "Hard": {} }

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        with tqdm(total=len(jobs), desc="Cross-evaluation", ncols=100) as pbar:
            for train_complexity, ckpt_path, test_complexity in jobs:
                model_label = train_complexity  # keep as "Small|Medium|Hard|Generic"

                # Build algo for this checkpoint
                def env_creator(_):
                    dummy = args.data_root / "instances_small_test_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv"
                    dummy_jobs = args.data_root / "jobs_small_test_per_type_all_n_m_X_arrival_rate_nb_f_nb_e.csv"
                    return make_eval_env(RMS_env, dummy, dummy_jobs, args.system_times_csv)
                register_env("RMS_eval", env_creator)
                algo = build_ppo(ckpt_path)

                # Locate test instance files
                instances_csv = args.data_root / f"instances_{test_complexity.lower()}_test_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv"
                jobs_csv = args.data_root / f"jobs_{test_complexity.lower()}_test_per_type_all_n_m_X_arrival_rate_nb_f_nb_e.csv"
                n_instances = len(pd.read_csv(instances_csv))
                episodes = n_instances if args.max_episodes is None else min(args.max_episodes, n_instances)

                env_pz = make_eval_env(RMS_env, instances_csv, jobs_csv, args.system_times_csv)

                # Run evaluation -> per-episode costs
                costs = run_eval_once(algo, env_pz, episodes=episodes, seed=args.seed)
                mean_cost = float(np.mean(costs)) if costs else float("nan")

                # Store
                if test_complexity in costs_by_test:
                    costs_by_test[test_complexity][model_label] = costs
                else:
                    costs_by_test[test_complexity] = { model_label: costs }

                # keep summary row
                out_rows.append({
                    "model": "Generic" if train_complexity == "Generic" else "Specific",
                    "train_complexity": train_complexity,
                    "test_complexity": test_complexity,
                    "cost": f"{mean_cost:.6f}",
                })

                pbar.set_postfix(train=train_complexity, test=test_complexity, mean=f"{mean_cost:.3f}")
                pbar.update(1)

        # write overall summary CSV (means)
        with args.out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["model", "train_complexity", "test_complexity", "cost"])
            w.writeheader()
            w.writerows(out_rows)

        # ---------- Build one CSV per test set with all models side-by-side ----------
        out_dir = args.out.parent
        for test_complexity, runs in costs_by_test.items():
            # We want: Generic, Small, Medium, Hard columns (any missing -> NaN)
            gen = np.asarray(runs.get("Generic", []), dtype=float)
            sm  = np.asarray(runs.get("Small",   []), dtype=float)
            md  = np.asarray(runs.get("Medium",  []), dtype=float)
            hd  = np.asarray(runs.get("Hard",    []), dtype=float)

            # Align to the shortest length > 0 if multiple are present
            lengths = [len(x) for x in [gen, sm, md, hd] if len(x) > 0]
            if not lengths:
                continue  # nothing to write for this test set
            n = min(lengths)

            def trunc(a):
                return a[:n] if len(a) >= n and n > 0 else np.full(n, np.nan)

            gen_t = trunc(gen)
            sm_t  = trunc(sm)
            md_t  = trunc(md)
            hd_t  = trunc(hd)

            df = pd.DataFrame({
                "episode": np.arange(1, n+1, dtype=int),
                "generic_cost": gen_t,
                "small_model_cost": sm_t,
                "medium_model_cost": md_t,
                "hard_model_cost": hd_t,
            })

            # Diffs vs generic
            df["diff1"] = df["generic_cost"] - df["small_model_cost"]
            df["diff2"] = df["generic_cost"] - df["medium_model_cost"]
            df["diff3"] = df["generic_cost"] - df["hard_model_cost"]

            # % diffs vs generic (guard divide-by-zero)
            denom = df["generic_cost"].replace(0.0, np.nan)
            df["diff_pct1"] = df["diff1"] / denom * 100.0
            df["diff_pct2"] = df["diff2"] / denom * 100.0
            df["diff_pct3"] = df["diff3"] / denom * 100.0

            out_csv = out_dir / f"per_instance_generic_vs_specific_all_models_{test_complexity.lower()}_{timestamp}.csv"
            df.to_csv(out_csv, index=False)

        print(f"\nSaved summary results to: {args.out.resolve()}")
        print(f"Per-instance multi-model CSVs written next to it (one per test set).")

    finally:
        ray.shutdown()

if __name__ == "__main__":
    main()
