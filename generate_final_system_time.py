import ray
import numpy as np
import torch
import pandas as pd
from ray.tune.registry import register_env
from ray.rllib.env import PettingZooEnv
from RMSEnvironment.env import RMS_env, RMS_env_with_action_mask
from ray.rllib.models import ModelCatalog
from ray.rllib.algorithms.ppo.ppo import PPOConfig
from ray.rllib.models.catalog import ModelCatalog
from tqdm import tqdm  # For progress bar
import ray
import torch.nn.functional as F
from  gymnasium.spaces import Box, Discrete, Dict  
import matplotlib.pyplot as plt

import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.framework import try_import_torch
torch, nn = try_import_torch()

import os


# Ensure the 'dist' directory exists
output_dir = "evaulation_plots"
os.makedirs(output_dir, exist_ok=True)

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
        masked_logits = logits + inf_mask



        return masked_logits, state

    def value_function(self):
        return torch.squeeze(self.value_branch(self._features), -1)
    

# Register the custom models used in training
ModelCatalog.register_custom_model("custom_model_rcf", CustomModelRCF)
ModelCatalog.register_custom_model("custom_model_scd", CustomModelSCD)

# Map agent to policy
def agent_to_policy_map(agent_id):
    if agent_id == "RCF":
        return "RCF"
    elif agent_id == "SCD":
        return "SCD"
    else:
        raise ValueError(f"Unknown agent type: {agent_id}")
    
# Register the environment
def eval_env_creator(args):
    return PettingZooEnv(
        RMS_env.env(
                instances_data_path='new_instances/2_extreme_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv',
                setupTime=60,
                job_list_path="new_instances/2_extreme_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e.csv",
                breakdown_on=False,
                delay_percentage=10, 
                delta_percentage=2, 
                fraction=20,
                csv_file_name_of_final_system_time="final_system_times_40000.csv",
        )
    )

register_env("RMS_eval", eval_env_creator)


# Initialize Ray
ray.init()

# Configure A2C algorithm
config = (
    PPOConfig()
    .environment("RMS_eval", disable_env_checking=True)
    .resources(num_gpus=1)
    # ===== ACCÉLÉRATION DES ROLLLOUTS (SAMPLING) PAR MULTI-CPUS ET MULTI-ENVS =====
    .env_runners(
            num_env_runners=2,                     # E.g., 8, 16, 32 (nombre de workers sampling, = CPUs dédiés sampling)
            num_envs_per_env_runner=1,     # E.g., 4 ou 8 (vectorisation de l'environnement)
            num_cpus_per_env_runner=1,     # E.g., 1 ou 2 par runner
            num_gpus_per_env_runner=0,                                # 0 sauf si l'env (gym) a besoin d'un GPU (rare)
            batch_mode="truncate_episodes",    
    )
        # ===== ACCÉLÉRATION APPRENTISSAGE (LEARNER) PAR MULTI-GPUS =====
    .learners(
            num_learners=1,                           # E.g., nombre de GPU à utiliser pour learner (1 à 4+)
            num_gpus_per_learner=1,           # Généralement 1 si modèle tient sur 1 GPU
            num_cpus_per_learner=1,           # E.g., 2 ou 4 si tu veux du préprocessing rapide
            local_gpu_idx=0,                                          # Laisse à 0 si tu n’utilises qu’un seul learner/GPU par node
    )
    .multi_agent(
    policies={
        "RCF": (
            None,
            Dict(
            {
            "observation": Box(low=0.0, high=1.0, shape=(20,), dtype=np.float64),
            "action_mask": Box(low=0, high=1, shape=(4,), dtype=np.int8)  # Action mask for RCF with 4 possible actions
            }),
            Discrete(4),
            {
                "model": {
                    "custom_model": "custom_model_rcf",  # Specify the custom model for RCF
                },
            },
        ),
        "SCD": (
            None,
            Dict(
            {
            "observation":Box(low=0.0, high=1.0, shape=(31,), dtype=np.float64),
            "action_mask": Box(low=0, high=1, shape=(8,), dtype=np.int8)  # Action mask for SCD with 8 possible actions

            }),
            Discrete(8),
            {
                "model": {
                    "custom_model": "custom_model_scd",  # Specify the custom model for SCD
                },
            },

        ),
    },
        policy_mapping_fn=lambda agent_id, *args, **kwargs: agent_to_policy_map(agent_id),
    )
    .framework("torch")
    .experimental(_disable_preprocessor_api=True)
    .training(
            gamma=0.98,
            model={
                "fcnet_hiddens": [100, 100, 100],
            },
            
        )
    .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
)

# Load the trained model from the checkpoint
checkpoint_path = "checkpoints/training_results_with_breakdowns_in_all_dataset"  # Replace with the correct path to your checkpoint
ppo_algo = config.build()
ppo_algo.restore(checkpoint_path)

# Load the environment for inference
env_rl = eval_env_creator(None)

# Run inference
env_rl = env_rl.env


list_final_system_time_per_instance = []

for _ in tqdm(range(3600), desc="Running inference episodes"):
    RCF_episode_reward = 0
    for agent in env_rl.agent_iter():
        observation, reward, termination, truncation, info= env_rl.last()

        if termination or truncation:
                action = None
        else:
            policy_id = agent_to_policy_map(agent)
            policy = ppo_algo.get_policy(policy_id)
            # Compute action using the policy
            # Wrap observation to match the expected format
            obs_wrapped = {
                "observation": observation["observation"].astype(np.float64),
                "action_mask": observation["action_mask"]
            }
            # Compute action using the policy
            action, _, _ = policy.compute_single_action(
                obs_wrapped,
                explore=False  # Disable exploration during inference
            )


        env_rl.step(action)
    
    list_final_system_time_per_instance.append((env_rl.instance_id, env_rl.number_of_machines, env_rl.number_of_modes, env_rl.number_of_jobs, env_rl.lambda_arrival_rate , env_rl.nb_e, env_rl.nb_f ,env_rl.system_time))
    env_rl.reset(seed=42)




# Exemple : list_final_system_time = [(1, 123.4), (2, 150.8), ...]
df = pd.DataFrame(list_final_system_time_per_instance, columns=['instance_id', 'number_of_machines', 'number_of_modes', 'number_of_jobs', 'lambda_arrival_rate', 'nb_e', 'nb_f', 'final_system_time'])

# Enregistrer en CSV
df.to_csv('final_system_times_3600_extreme_instances.csv', index=False)