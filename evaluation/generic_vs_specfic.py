# infer_generic_on_specific.py
# -*- coding: utf-8 -*-

import argparse
import numpy as np
import pandas as pd
import time
from pathlib import Path

import ray
from ray.tune.registry import register_env
from ray.rllib.env import PettingZooEnv
from ray.rllib.algorithms.ppo.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from gymnasium.spaces import Box, Discrete, Dict as GymDict

from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.framework import try_import_torch
torch, nn = try_import_torch()
import torch.nn.functional as F

# ======== USER CONFIG ========
REPO_ROOT = Path("/home/wakhe5/projects/def-adhaj/wakhe5/DRL-SmartScheduling")
CHECKPOINT_PATH = REPO_ROOT / "checkpoints/training_generic_model"
SYSTEM_TIMES_CSV = REPO_ROOT / "final_system_times_40000.csv"

# You must have these CSVs named like:
# - instances_small_test_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv
# - jobs_small_test_per_type_all_n_m_X_arrival_rate_nb_f_nb_e.csv
SPECIFIC_TEST_DATA_PATH = REPO_ROOT / "new_instances"

# PPO inference parameters
PPO_EPISODES = 1
RANDOM_SEED = 42

# ======== CLI ========
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--complexity", choices=["small", "medium", "hard"], required=True,
                   help="Which specific model dataset to evaluate PPO on.")
    return p.parse_args()

# ======== CUSTOM MODELS ========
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

class CustomModelSCD(CustomModelRCF):
    pass

# ======== ENV IMPORT ========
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

# ======== PPO LOADING ========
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

# ======== EVALUATION ========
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

# ======== MAIN ========
def main():
    args = parse_args()
    complexity = args.complexity

    # Find test files
    instances_csv = SPECIFIC_TEST_DATA_PATH / f"instances_{complexity}_test_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv"
    jobs_csv      = SPECIFIC_TEST_DATA_PATH / f"jobs_{complexity}_test_per_type_all_n_m_X_arrival_rate_nb_f_nb_e.csv"
    if not instances_csv.exists() or not jobs_csv.exists():
        raise FileNotFoundError(f"Missing test files for {complexity}:\n - {instances_csv}\n - {jobs_csv}")

    # Register env
    def env_creator(_):
        return make_eval_env(instances_csv, jobs_csv)
    register_env("RMS_eval", env_creator)

    ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)
    try:
        algo = build_ppo()
        env_pz = make_eval_env(instances_csv, jobs_csv)
        score = run_one_pass_ppo(algo, env_pz)
        print(f"✅ PPO score on {complexity} dataset: {score:.3f}")
    finally:
        ray.shutdown()

if __name__ == "__main__":
    main()

# generate_slurm_jobs.py

complexities = ["small", "medium", "hard"]

slurm_template = """#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --time=72:00:00
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --account=def-adhaj
#SBATCH --mail-user=wael.khemakhem.1@ulaval.ca
#SBATCH --mail-type=FAIL
#SBATCH --job-name=generic_vs_rules_{complexity}
#SBATCH --output=./outputs/logs_generic_vs_specific_{complexity}.out

module load python/3.10
module load gcc arrow/17.0.0

# Création d'un environnement propre
source ~/projects/def-adhaj/wakhe5/rllib_env/bin/activate

echo "Using Python: $(which python)"
echo "Ray version: $(python -c 'import ray; print(ray.__version__)')"

# Démarrer Ray sans dashboard
export RAY_DASHBOARD_HOST=127.0.0.1
export PYTHONWARNINGS="ignore::DeprecationWarning"

# Lancer le script
python ./specific_vs_generic.py --complexity {complexity}

# Désactivation
deactivate
"""

# Génération des fichiers
for c in complexities:
    filename = f"slurm_generic_vs_specific_{c}.sh"
    with open(filename, "w") as f:
        f.write(slurm_template.format(complexity=c))

print("SLURM job scripts successfully generated for: small, medium, hard.")
