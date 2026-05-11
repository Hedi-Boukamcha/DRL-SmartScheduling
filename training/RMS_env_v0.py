from environment.env import RMS_env
from tqdm import tqdm
# REMOVED: Section 4.4 stochastic mode unavailability — kwargs `breakdown_on`,
# `delay_percentage`, `delta_percentage`, `fraction` removed (replaced by RUL model,
# see Notes_Agent_Maintenance_v4.docx §1).
env = RMS_env.env(instances_data_path='instances/All_test_Inst_pd_generated.csv',
                    setupTime=60,
                    job_list_path="instances/all_test_instances_generated.csv",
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