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
output_dir = "actions_distributions"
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
            instances_data_path='instances/All_test_Inst_pd_generated.csv',
            setupTime=60,
            job_list_path="instances/all_test_instances_generated.csv",
            breakdown_on=True,
            # save_features=False
        )
    )

def eval_env_creator_for_rules(args):
    return PettingZooEnv(
        RMS_env.env(
            instances_data_path='instances/All_test_Inst_pd_generated.csv',
            setupTime=60,
            job_list_path="instances/all_test_instances_generated.csv",
            breakdown_on=True,
            # save_features=False
        )
    )

register_env("RMS_eval", eval_env_creator)

# Initialize Ray
ray.init()

# Configure A2C algorithm
config = (
    PPOConfig()
    .environment("RMS_eval", disable_env_checking=True)
    .env_runners(num_env_runners=2 ,batch_mode="truncate_episodes")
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
checkpoint_path = "checkpoints/of_training_with_rules_actions_with_breakdowns_new_with_generated_instances_with_new_reward_no_normalization_correct_breakdowns_exploration"  # Replace with the correct path to your checkpoint
ppo_algo = config.build()
ppo_algo.restore(checkpoint_path)


# Load the environment for inference
env_rl = eval_env_creator(None)

env_rule_based = eval_env_creator_for_rules(None)
# Run inference
env_rl.reset()
env_rl = env_rl.env

# Initialize counters for actions for both policies
rcf_action_counts = {i: 0 for i in range(4)}  # RCF has 4 possible actions (0, 1, 2, 3)
scd_action_counts = {i: 0 for i in range(8)}  # SCD has 8 possible actions (0, 1, 2, 3, 4, 5, 6, 7)

rl_total_tardiness_cost = []

for _ in tqdm(range(240)):
    RCF_episode_reward = 0
    env_rl.reset(seed=42)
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
            # Update action counts for each policy
            if policy_id == "RCF":
                rcf_action_counts[action] += 1
            elif policy_id == "SCD":
                scd_action_counts[action] += 1


        env_rl.step(action)
    
    rl_total_tardiness_cost.append(env_rl.total_tardiness_cost)
#rules_based_inference
# Run inference
env_rule_based.reset()
env_rule_based =env_rule_based.env

rcf_rule, scd_rule = 1, 1
rule_based_total_tardiness_cost = []
# Run evaluation for 24 episodes
for _ in tqdm(range(240)):
    env_rule_based.reset(seed=42)
    for agent in env_rule_based.agent_iter():
        observation, reward, termination, truncation, info = env_rule_based.last()
        if termination or truncation:
            action = None
        else:
            mask = observation["action_mask"]  # Get the action mask

            # Choose action based on rule
            if agent == "RCF":
                action = rcf_rule  # Use the rule if it is allowed
            elif agent == "SCD":
                action = scd_rule  # Use the rule if it is allowed

        env_rule_based.step(action)
    env_rule_based.close()
    rule_based_total_tardiness_cost.append(env_rule_based.total_tardiness_cost)

# Create a DataFrame with the two lists as columns
df = pd.DataFrame({'rule based tardiness cost': rule_based_total_tardiness_cost, 'rl algo tardiness cost': rl_total_tardiness_cost})


# Add the index as a column named 'instance_idx'
df.reset_index(inplace=True)
df.rename(columns={'index': 'instance_idx'}, inplace=True)

# Save the DataFrame to a CSV file
df.to_csv('results/comparison_for_new_architecture.csv', index=False)

# Calculate and print the mean tardiness cost
print("Mean Total Tardiness Cost for rule based:", sum(rule_based_total_tardiness_cost) / len(rule_based_total_tardiness_cost))

# Calculate and print the mean tardiness cost
print("Mean Total Tardiness Cost for rl agent:", sum(rl_total_tardiness_cost) / len(rl_total_tardiness_cost))

# Calculate action percentages for RCF
rcf_total_actions = sum(rcf_action_counts.values())
rcf_action_percentages = {action: (count / rcf_total_actions) * 100 for action, count in rcf_action_counts.items()}

# Calculate action percentages for SCD
scd_total_actions = sum(scd_action_counts.values())
scd_action_percentages = {action: (count / scd_total_actions) * 100 for action, count in scd_action_counts.items()}

# Define legends for actions
rcf_action_legend = {
    "A1": "Select the production mode with the largest total unit tardiness cost",
    "A2": "Select the production mode with the largest average unit tardiness cost",
    "A3": "Select the production mode with the largest number of jobs in buffer",
    "A4": "Select the production mode with the minimum average safe time"
}

scd_action_legend = {
    "A1": "Select the job with the maximum unit tardiness cost",
    "A2": "Select the job with the maximum tardiness cost factor",
    "A3": "Select the job with the minimum safe time",
    "A4": "Select the job with the earliest due date",
    "A5": "Select the job using First-In-First-Out (FIFO) strategy",
    "A6": "Select the job with the shortest processing time (SPT)",
    "A7": "Select the job with the longest processing time (LPT)",
    "A8": "Select the job with the highest estimated utilization rate (u'j)"
}

# Plot pie chart for RCF actions and save to 'dist' directory
plt.figure(figsize=(10, 5))
plt.pie(
    rcf_action_percentages.values(),
    labels=[f"A{a+1}" for a in rcf_action_percentages.keys()],
    autopct='%1.1f%%',
    startangle=140
)
plt.title("RCF Action Distribution")
plt.legend(
    labels=[f"A{a+1}: {rcf_action_legend[f'A{a+1}']}" for a in rcf_action_percentages.keys()],
    loc="best",
    bbox_to_anchor=(1.05, 1)
)
plt.savefig(os.path.join(output_dir, "RCF_Action_Distribution.png"), bbox_inches="tight")  # Save the RCF action distribution plot
plt.close()  # Close the figure to free memory

# Plot pie chart for SCD actions and save to 'dist' directory
plt.figure(figsize=(10, 5))
plt.pie(
    scd_action_percentages.values(),
    labels=[f"A{a+1}" for a in scd_action_percentages.keys()],
    autopct='%1.1f%%',
    startangle=140
)
plt.title("SCD Action Distribution")
plt.legend(
    labels=[f"A{a+1}: {scd_action_legend[f'A{a+1}']}" for a in scd_action_percentages.keys()],
    loc="best",
    bbox_to_anchor=(1.05, 1)
)
plt.savefig(os.path.join(output_dir, "SCD_Action_Distribution.png"), bbox_inches="tight")  # Save the SCD action distribution plot
plt.close()  # Close the figure to free memory

# Shut down Ray
ray.shutdown()
