import os
import sys
import warnings

# ---- Quiet mode (must be set BEFORE any heavy imports) ---------------------
# Silence TensorFlow's CUDA factory probing (the cuDNN/cuBLAS lines), gRPC,
# and Python deprecation/user warnings. PYTHONWARNINGS propagates into Ray
# worker subprocesses too.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Make the repo root importable so `environment.*` / `training.*` resolve when this
# script is launched as `python training/PPO_training_rllib.py` (which would only
# add `training/` to sys.path otherwise).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import pandas as pd
import numpy as np
from ray.tune.registry import register_env
from ray.rllib.env import PettingZooEnv
from environment.env import RMS_env
from ray.tune.logger import UnifiedLogger
from ray.rllib.models import ModelCatalog
from ray.rllib.algorithms.ppo.ppo import PPOConfig
from ray.rllib.models.catalog import ModelCatalog
from tqdm import tqdm  # For progress bar
import ray
import os
import tempfile
from datetime import datetime
import torch.nn.functional as F
from  gymnasium.spaces import Box, Discrete, Dict, MultiBinary
from training.custom_dist_mnt import BernoulliMNT
from ray.rllib.algorithms.callbacks import DefaultCallbacks
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.framework import try_import_torch
torch, nn = try_import_torch()


class CustomModelRCF(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        # Define the network layers for RCF
        self.fc1 = nn.Linear(obs_space['observation'].shape[0], model_config["fcnet_hiddens"][0])
        self.fc2 = nn.Linear(model_config["fcnet_hiddens"][0], model_config["fcnet_hiddens"][1])
        self.fc3 = nn.Linear(model_config["fcnet_hiddens"][1], model_config["fcnet_hiddens"][2])
        self.fc4 = nn.Linear(model_config["fcnet_hiddens"][2], num_outputs)
        

        # Define a separate layer for the value function
        self.value_branch = nn.Linear(model_config["fcnet_hiddens"][2], 1)

    def forward(self, input_dict, state, seq_lens):
        # Extract observation and action mask
        observation = input_dict["obs"]["observation"]
        action_mask = input_dict["obs"]["action_mask"]


        # Forward pass through the network
        x = F.relu(self.fc1(observation))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        self._features = x  # Save features for value function
        logits = self.fc4(x)

        # Apply the action mask
        inf_mask = torch.clamp((1.0 - action_mask) * -1e9, min=-1e9, max=0.0)
        masked_logits = logits + inf_mask

        return masked_logits, state

    def value_function(self):
        return torch.squeeze(self.value_branch(self._features), -1)

class CustomModelSCD(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        # Define the network layers for SCD
        self.fc1 = nn.Linear(obs_space['observation'].shape[0], model_config["fcnet_hiddens"][0])
        self.fc2 = nn.Linear(model_config["fcnet_hiddens"][0], model_config["fcnet_hiddens"][1])
        self.fc3 = nn.Linear(model_config["fcnet_hiddens"][1], model_config["fcnet_hiddens"][2])
        self.fc4 = nn.Linear(model_config["fcnet_hiddens"][2], num_outputs)
        # Define a separate layer for the value function
        self.value_branch = nn.Linear(model_config["fcnet_hiddens"][2], 1)

    def forward(self, input_dict, state, seq_lens):

        # Extract observation and action mask
        observation = input_dict["obs"]["observation"]
        action_mask = input_dict["obs"]["action_mask"]

        # Forward pass through the network
        x = F.relu(self.fc1(observation))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        self._features = x  # Save features for value function
        logits = self.fc4(x)


        # Apply the action mask
        inf_mask = torch.clamp((1.0 - action_mask) * -1e9, min=-1e9, max=0.0)
        masked_logits = logits 

        return masked_logits, state

    def value_function(self):
        return torch.squeeze(self.value_branch(self._features), -1)


class CustomModelMNT(TorchModelV2, nn.Module):
    """
    MNT actor-critic backbone (Notes_Agent_Maintenance_v4.docx §3.5.5).

    Input: 580-dim padded vector (RUL matrix + WIP/BF stats + binary masks).
    Output: m_max * X_max = 400 raw logits — sigmoid + Bernoulli sampling is done
    inside the registered `BernoulliMNT` action distribution, which also reads the
    `action_mask` / `force_mask` keys stored on `self._last_obs_dict`.
    """
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        # Defensive: RLlib may forward num_outputs as a 1-tuple for non-Discrete
        # action spaces. Flatten to an int.
        if not isinstance(num_outputs, int):
            num_outputs = int(np.prod(num_outputs))

        hiddens = model_config["fcnet_hiddens"]
        self.fc1 = nn.Linear(obs_space['observation'].shape[0], hiddens[0])
        self.fc2 = nn.Linear(hiddens[0], hiddens[1])
        self.fc3 = nn.Linear(hiddens[1], hiddens[2])
        self.fc4 = nn.Linear(hiddens[2], num_outputs)
        self.value_branch = nn.Linear(hiddens[2], 1)
        self._last_obs_dict = None

    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]
        observation = obs["observation"]
        # Stash for the custom Bernoulli distribution (action_mask + force_mask).
        self._last_obs_dict = obs

        x = F.relu(self.fc1(observation))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        self._features = x
        logits = self.fc4(x)
        return logits, state

    def value_function(self):
        return torch.squeeze(self.value_branch(self._features), -1)

# Define your custom callback class
class CustomMetricCallbacks(DefaultCallbacks):
    def on_episode_end(self, *, worker, base_env, policies, episode, **kwargs):
        # Assuming you are interested in an attribute from the environment called 'custom_metric_value'
        env = base_env.get_sub_environments()[0].env  # Access the actual environment instance
        if hasattr(env, 'total_tardiness_cost'):
            # Retrieve the custom metric value from the environment
            total_tardiness_cost = env.total_tardiness_cost

            # Log the custom metric to the episode (it will be available in the evaluation results)
            episode.custom_metrics["total_tardiness_cost"] = total_tardiness_cost
        
        else:
            print("Warning: The environment does not have the attribute 'total_tardiness_cost'")

def custom_log_creator(custom_path, custom_str):

    timestr = datetime.today().strftime("%Y-%m-%d_%H-%M-%S")
    logdir_prefix = "{}_{}".format(custom_str, timestr)

    def logger_creator(config):

        if not os.path.exists(custom_path):
            os.makedirs(custom_path)
        logdir = tempfile.mkdtemp(prefix=logdir_prefix, dir=custom_path)
        return UnifiedLogger(config, logdir, loggers=None)

    return logger_creator

parser = argparse.ArgumentParser()
# ENV RUNNERS (sampling)
parser.add_argument(
    "--num-env-runners",
    type=int,
    default=2,
    help="Number of environment runners to use for training."
)
parser.add_argument(
    "--num-envs-per-env-runner",
    type=int,
    default=1,
    help="Number of vectorized environments per environment runner."
)
parser.add_argument(
    "--num-cpus-per-env-runner",
    type=int,
    default=1,
    help="Number of CPUs to allocate per environment runner."
)

# LEARNERS (apprentissage/distributed training)
parser.add_argument(
    "--num-learners",
    type=int,
    default=1,
    help="Number of learner workers (distributed training)."
)
parser.add_argument(
    "--num-gpus-per-learner",
    type=int,
    default=0,
    help="Number of GPUs to allocate per learner."
)
parser.add_argument(
    "--num-cpus-per-learner",
    type=int,
    default=1,
    help="Number of CPUs to allocate per learner."
)

# TRAINING BATCHES
parser.add_argument(
    "--train-batch-size",
    type=int,
    default=512,
    help="Total train batch size."
)

# GAMMA
parser.add_argument(
    "--gamma",
    type=float,
    default=0.98,
    help="Discount factor for the reward (gamma)."
)

# LR par policy
parser.add_argument(
    "--learning-rate-rcf",
    type=float,
    default=1e-5,
    help="Learning rate for the RCF policy."
)
parser.add_argument(
    "--learning-rate-scd",
    type=float,
    default=1e-6,
    help="Learning rate for the SCD policy."
)
parser.add_argument(
    "--learning-rate-mnt",
    type=float,
    default=1e-5,
    help="Learning rate for the MNT policy."
)

# MNT / RUL hyperparameters (Notes_Agent_Maintenance_v4.docx §2, §3.3)
parser.add_argument("--rul-init", type=int, default=20,
                    help="Initial RUL value RUL0 (§2.1; try 10 or 20).")
parser.add_argument("--degradation-prob", type=float, default=0.5,
                    help="Per-job RUL decrement probability p (§2.2).")
parser.add_argument("--tau-maint", type=float, default=5.0,
                    help="Maintenance duration coefficient τ (§3.3).")
parser.add_argument("--cm-cost", type=float, default=1.5,
                    help="Corrective maintenance cost CM (§3.3).")
parser.add_argument("--cbm-cost", type=float, default=0.5,
                    help="Preventive maintenance cost coefficient CBM (§3.3).")
parser.add_argument("--mnt-threshold-pct", type=float, default=0.3,
                    help="MNT judgment threshold as a fraction of RUL₀. MNT is consulted "
                         "iff any RUL[i][k] <= mnt_threshold_pct * RUL₀. A broken couple "
                         "(RUL = 0) always triggers it (forced corrective).")

# FCNET
parser.add_argument(
    "--fcnet-hiddens",
    nargs='+',
    type=int,
    default=[100, 100, 100],
    help="List of hidden layer sizes for the fully connected network."
)

# EVALUATION
parser.add_argument(
    "--evaluation-interval",
    type=int,
    default=1,
    help="How often to run evaluation (in training iterations)."
)
parser.add_argument(
    "--evaluation-duration",
    type=int,
    default=24,
    help="Number of episodes for each evaluation."
)
parser.add_argument(
    "--evaluation-num-env-runners",
    type=int,
    default=1,
    help="Number of environment runners to use for evaluation."
)

# PREFIX RESULTS
parser.add_argument(
    "--prefix-results",
    type=str,
    default="training_results_with_breakdowns_in_all_dataset",
    help="Prefix for the results directory."
)

args = parser.parse_args()



if __name__ == "__main__":
    args = parser.parse_args()


    # Initialize Ray
    ray.init(log_to_driver=True)
    # Define environment creators
    mnt_env_kwargs = dict(
        rul_init=args.rul_init,
        degradation_prob=args.degradation_prob,
        tau_maint=args.tau_maint,
        cm_cost=args.cm_cost,
        cbm_cost=args.cbm_cost,
        mnt_threshold_pct=args.mnt_threshold_pct,
    )

    def train_env_creator(_):
        return PettingZooEnv(
            RMS_env.env(
                instances_data_path='instances/80_train_instance_per_type_metadata.csv',
                setupTime=60,
                job_list_path="instances/80_train_instance_per_type.csv",
                **mnt_env_kwargs,
            )
        )

    def eval_env_creator(_):
        return PettingZooEnv(
            RMS_env.env(
                instances_data_path='instances/20_test_instance_per_type_metadata.csv',
                setupTime=60,
                job_list_path="instances/20_test_instance_per_type.csv",
                **mnt_env_kwargs,
            )
        )

    # Register environments
    register_env("RMS_train", train_env_creator)
    register_env("RMS_eval", eval_env_creator)

    ModelCatalog.register_custom_model("custom_model_rcf", CustomModelRCF)
    ModelCatalog.register_custom_model("custom_model_scd", CustomModelSCD)
    ModelCatalog.register_custom_model("custom_model_mnt", CustomModelMNT)
    ModelCatalog.register_custom_action_dist("bernoulli_mnt", BernoulliMNT)



    # Map agent to policy
    def agent_to_policy_map(agent_id):
        if agent_id in ("RCF", "SCD", "MNT"):
            return agent_id
        raise ValueError(f"Unknown agent type: {agent_id}")

    # Configure PPO algorithm
    config = (
        PPOConfig()
        # ===== ENVIRONNEMENT PRINCIPAL TRAINING =====
        .environment("RMS_train", disable_env_checking=True)
        .resources(num_gpus=0)
        # ===== ACCÉLÉRATION DES ROLLLOUTS (SAMPLING) PAR MULTI-CPUS ET MULTI-ENVS =====
        .env_runners(
            num_env_runners=args.num_env_runners,                     # E.g., 8, 16, 32 (nombre de workers sampling, = CPUs dédiés sampling)
            num_envs_per_env_runner=args.num_envs_per_env_runner,     # E.g., 4 ou 8 (vectorisation de l'environnement)
            num_cpus_per_env_runner=args.num_cpus_per_env_runner,     # E.g., 1 ou 2 par runner
            num_gpus_per_env_runner=0,                                # 0 sauf si l'env (gym) a besoin d'un GPU (rare)
            batch_mode="truncate_episodes",    
        )
        # ===== ACCÉLÉRATION APPRENTISSAGE (LEARNER) PAR MULTI-GPUS =====
        .learners(
            num_learners=args.num_learners,                           # E.g., nombre de GPU à utiliser pour learner (1 à 4+)
            num_gpus_per_learner=args.num_gpus_per_learner,           # Généralement 1 si modèle tient sur 1 GPU
            num_cpus_per_learner=args.num_cpus_per_learner,           # E.g., 2 ou 4 si tu veux du préprocessing rapide
            local_gpu_idx=0,                                          # Laisse à 0 si tu n’utilises qu’un seul learner/GPU par node
        )
        .exploration(
            exploration_config={
                "type": "StochasticSampling",  # Default pour PPO
            }
        )
        # ===== MULTI-AGENT CONFIG =====
        .multi_agent(
            policies={
                "RCF": (
                    None,
                    Dict({
                        "observation": Box(low=0.0, high=1.0, shape=(20,), dtype=np.float64),
                        "action_mask": Box(low=0, high=1, shape=(4,), dtype=np.int8)
                    }),
                    Discrete(4),
                    {
                        "model": {
                            "custom_model": "custom_model_rcf",
                        },
                        "lr": args.learning_rate_rcf,
                    },
                ),
                "SCD": (
                    None,
                    Dict({
                        "observation": Box(low=0.0, high=1.0, shape=(31,), dtype=np.float64),
                        "action_mask": Box(low=0, high=1, shape=(8,), dtype=np.int8)
                    }),
                    Discrete(8),
                    {
                        "model": {
                            "custom_model": "custom_model_scd",
                        },
                        "lr": args.learning_rate_scd,
                    },
                ),
                "MNT": (
                    None,
                    Dict({
                        "observation": Box(low=-1.0, high=1e6, shape=(580,), dtype=np.float64),
                        "action_mask": Box(low=0, high=1, shape=(400,), dtype=np.int8),
                        "force_mask": Box(low=0, high=1, shape=(400,), dtype=np.int8),
                    }),
                    MultiBinary(400),
                    {
                        "model": {
                            "custom_model": "custom_model_mnt",
                            "custom_action_dist": "bernoulli_mnt",
                        },
                        "lr": args.learning_rate_mnt,
                    },
                ),
            },
            policy_mapping_fn=lambda agent_id, *args, **kwargs: agent_to_policy_map(agent_id),
        )
        # ===== CHOIX DU FRAMEWORK =====
        .framework("torch")
        # ===== PRÉTRAITEMENT (RECOMMANDÉ POUR ACCÉLÉRATION ET STABILITÉ) =====
        .experimental(_disable_preprocessor_api=True)
        # ===== PARAMÈTRES D’APPRENTISSAGE =====
        .training(
            gamma=args.gamma,
            train_batch_size=args.train_batch_size,                  # E.g., 4096, 8192, 16384 (augmente avec + de ressources)
            model={
                "fcnet_hiddens": args.fcnet_hiddens,
            },
        )
        # ===== API STACK (pas de RL module avancé) =====
        .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
        # ===== ÉVALUATION =====
        .evaluation(
            evaluation_interval=None,                   
            evaluation_duration=args.evaluation_duration,                   # e.g., 24 épisodes par éval
            evaluation_duration_unit="episodes",
            evaluation_parallel_to_training=False,                          # Sequential evaluation, sinon True si tu veux le faire en parallèle (conseillé pour Compute Canada)
            evaluation_config={
                "env": "RMS_eval",
                "explore": False,
            },
            evaluation_num_env_runners=args.evaluation_num_env_runners,     # E.g., 1 ou plus si tu veux évaluer + vite
        )
        .callbacks(CustomMetricCallbacks)
    )


    algo = config.build(logger_creator=custom_log_creator("ray_results", args.prefix_results))
    
    # reload pre-trained model
    # checkpoint_path = "/home/wael/myprojects/RMSWithRL/checkpoints/training_results_with_breakdowns_in_half_of_estimated_final_system_time"  # Replace with the correct path to your checkpoint
    # algo = config.build()
    # algo.restore(checkpoint_path)

    
    # Training parameters
    num_epochs = 5000
    epochs_for_decay = int(0.7 * num_epochs)  # 70% of total epochs (3500)
    initial_entropy = 0.01
    final_entropy = 0.001
    df = pd.DataFrame(columns=["average_ep_reward_RCF", "average_ep_reward_SCD", "average_ep_reward_MNT", "average_total_tardiness_cost"])
    csv_file_path = f"results_PPO_{args.prefix_results}.csv"

    best_total_tardiness_cost = float("inf")  # Start with infinity (no best value yet)

    # Training loop with entropy coefficient scheduling
    for epoch in tqdm(range(num_epochs), desc="Training Progress (epochs)"):
        # Compute the entropy coefficient based on the epoch
        if epoch < epochs_for_decay:
            # Linear decay of entropy coefficient
            entropy_coeff = initial_entropy - (epoch / epochs_for_decay) * (initial_entropy - final_entropy)
        else:
            # Keep it at the final value for the last 30% of epochs
            entropy_coeff = final_entropy

        # Update the algorithm with the new entropy coefficient
        algo.config["entropy_coeff"] = entropy_coeff

        from tqdm import tqdm

        completed_episodes = 0
        target_episodes = 12000

        # Initialize tqdm progress bar
        pbar = tqdm(total=target_episodes, desc="Training Progress (episodes)")

        while completed_episodes < target_episodes:
            result = algo.train()
            episodes_this_iter = result["env_runners"]["episodes_this_iter"]
            completed_episodes += episodes_this_iter
            pbar.update(episodes_this_iter)

        pbar.close()


        # Run evaluation
        eval_results = algo.evaluate()
        total_tardiness_cost = []
        total_SCD_rewards = []
        total_RCF_rewards = []
        total_MNT_rewards = []
        # Load the environment for inference
        env = eval_env_creator(None)

        # Run inference
        env.reset()
        env = env.env

        for _ in tqdm(range(4000), desc="Testing Progress (episodes)"):
            env.reset(seed=42)
            for agent in env.agent_iter():
                observation, reward, termination, truncation, info= env.last()

                if termination or truncation:
                    action = None
                else:
                    policy_id = agent_to_policy_map(agent)
                    policy = algo.get_policy(policy_id)
                    obs_wrapped = {
                        "observation": observation["observation"],
                        "action_mask": observation["action_mask"],
                    }
                    if agent == "MNT":
                        obs_wrapped["force_mask"] = observation["force_mask"]
                    action, _, _ = policy.compute_single_action(
                        obs_wrapped,
                        explore=False,
                    )
                env.step(action)
            total_RCF_rewards.append(sum(env.list_of_RCF_rewards)/len(env.list_of_RCF_rewards))
            total_SCD_rewards.append(sum(env.list_of_SCD_rewards)/len(env.list_of_SCD_rewards))
            total_MNT_rewards.append(sum(env.list_of_MNT_rewards)/len(env.list_of_MNT_rewards) if env.list_of_MNT_rewards else 0.0)
            total_tardiness_cost.append(env.total_tardiness_cost)
        print("Mean Total Tardiness Cost:", sum(total_tardiness_cost) / len(total_tardiness_cost))

        current_tardiness_cost = sum(total_tardiness_cost) / len(total_tardiness_cost)

        df = pd.concat([df, pd.DataFrame([{
        "average_ep_reward_RCF": sum(total_RCF_rewards)/len(total_RCF_rewards),
        "average_ep_reward_SCD": sum(total_SCD_rewards)/len(total_SCD_rewards),
        "average_ep_reward_MNT": sum(total_MNT_rewards)/len(total_MNT_rewards),
        "average_total_tardiness_cost": current_tardiness_cost
        }])], ignore_index=True)
        df.to_csv(csv_file_path, index=False)

        # Check if this is the best value so far
        if current_tardiness_cost < best_total_tardiness_cost:
            best_total_tardiness_cost = current_tardiness_cost
            checkpoint_path = algo.save(f"checkpoints/{args.prefix_results}")
            print(f"New best tardiness cost: {best_total_tardiness_cost:.6f}.")

    # Shutdown Ray
    ray.shutdown()