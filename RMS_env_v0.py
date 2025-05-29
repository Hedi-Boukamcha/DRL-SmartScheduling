from RMSEnvironment.env import RMS_env
from tqdm import tqdm
env = RMS_env.env(instances_data_path='instances/All_test_Inst_pd_generated.csv',
                    setupTime=60,
                    job_list_path="instances/all_test_instances_generated.csv",
                    breakdown_on=True,
                    delay_percentage=5, 
                    delta_percentage=2, 
                    fraction=2,
                    csv_file_name_of_final_system_time="final_system_times.csv",
                    )
i = 0
total_tardiness_cost = []
for _ in tqdm(range(240)):
    RCF_episode_reward = 0
    env.reset(seed=42)
    for agent in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()

        if termination or truncation:
            action = None
        else:
            mask = observation["action_mask"]
            action = env.action_space(agent).sample(mask)

        env.step(action)
    env.close()
    total_tardiness_cost.append(env.total_tardiness_cost)
print(sum(total_tardiness_cost)/len(total_tardiness_cost))