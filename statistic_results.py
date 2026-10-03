import numpy as np
import glob
from math import fabs
import statistics as stats

# specific_folder = '/home/wei/humanoid_social_navigation/benchmarks/logs/dwa_differential/seed_1/final_test_episodes_generalization/*.npz'
# specific_folder = '/home/wei/tmpc/environment/log_env/copy/*.npz'
# specific_folder = '/home/wei/humanoid_social_navigation/benchmarks/CrowdNav_DSRNN/data/dummy/test_23580/trajectory_23580/*.npz'
# specific_folder = '/home/wei/humanoid_social_navigation/benchmarks/CrowdNav_HEIGHT/log_trajectory/*.npz'
# specific_folder = '/home/wei/quadruped_social_navigation/DRL_dynamic_navigation/logs/drl_vo_mix_differential_random_radius/seed_1/final_test_episodes_418/*.npz'
# specific_folder = '/home/wei/quadruped_social_navigation/DRL_dynamic_navigation/logs/td3_lstm_mix_differential/seed_1/final_test_episodes_304/*.npz'
# specific_folder = '/home/wei/humanoid_social_navigation/hierarchical_G1/logs/run_xxx/crowd_navigation_lidar/2026-06-26_11-13-55/eval_2580-994/eval_episodes/*.npz'
specific_folder = '/home/wei/humanoid_social_navigation/hierarchical_G1/logs/run_xxx/crowd_navigation_lidar/2026-06-26_11-13-55/eval_2580-978-generalization/eval_episodes/*.npz'
# specific_folder = '/home/wei/humanoid_social_navigation/benchmarks/safe-interactive-crowdnav/results_sicnav-np/hallway_bottleneck_N_4/trajectory/*.npz'
file_list = glob.glob(specific_folder)

count_success = 0
count_timeout = 0
nav_time = []
for file_name in file_list:
    nav_count = 0
    if ('fail' not in file_name) and ('fall' not in file_name):
        count_success = count_success + 1
        nav_data = np.load(file_name)
        for i in range(nav_data['robot'].shape[0]):
            if fabs(nav_data['robot'][i][0]) > 50.0:
                break
            nav_count += 1
        nav_time.append(nav_count * 0.2)
    else:
        fail_time = nav_data['robot'].shape[0]
        # print(nav_data['robot'].shape)
        nav_data = np.load(file_name)
        for i in range(nav_data['robot'].shape[0]):
            if fabs(nav_data['robot'][i][0]) > 50.0:
                fail_time = i
                break
        if fail_time >= 200:
            count_timeout = count_timeout + 1
            
len_file_list = len(file_list)
if len_file_list > 0:
    print('success_rate: ', count_success / len(file_list))
print('collision_rate: ', (len_file_list - count_success - count_timeout) / len(file_list))
print('timeout_rate: ', count_timeout / len(file_list))

len_nav_time = len(nav_time)
if len_nav_time > 0:
    print('navigation time mean: ', stats.mean(nav_time))
    print('navigation time std: ', stats.stdev(nav_time))