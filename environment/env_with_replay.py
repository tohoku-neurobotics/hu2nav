import matplotlib.pyplot as plt
from matplotlib import collections as mc
import numpy as np
import random

import gymnasium as gym
from gymnasium import spaces

from numpy.linalg import norm
from .human import Human
from .robot import Robot
from .state import ObservableState
from policy.orca import ORCA
from policy.sfm import SFM

from math import atan2, hypot, sqrt, cos, sin, fabs, inf, ceil
from time import sleep, time
from C_library.motion_plan_lib_opt import *

class CrowdSim(gym.Env):

    n_laser = 1800
    laser_angle_resolute = 0.003490659
    laser_min_range = 0.27
    laser_max_range = 6.0
    square_width = 10.0
    action_range = np.array([[0.0, -1.0],
                             [0.5,  1.0]], dtype=np.float32)
    # goal_action_dim = 4
    goal_action_dim = 4  # goal state (2), last action (2), global ego-agent pose (3) and it is optional
    robot_dim = 9
    frame_stack = 6
    obstacle_dim = 5

    def __init__(self, human_policy='replay', eval=False, seed=None, render_mode=None):
        super(CrowdSim, self).__init__()
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        # human policy: orca, sfm, and replay (real-world pedestrian datasets)
        self.human_policy = human_policy
        if (not human_policy == 'orca') and (not human_policy == 'sfm') and (not human_policy == 'replay'):
            raise NotImplementedError(human_policy)
        self.render_mode = render_mode
        self.random_human_v_pref = False
        # last-time distance from the robot to the goal
        self.goal_distance_last = None
        self.eval = eval
        
        # scan_intersection, each line connects the robot and the end of each laser beam
        self.scan_intersection = np.zeros((self.n_laser, 2, 2), dtype=np.float32) # used for visualization

        # laser state
        self.scan_current = self.laser_max_range * np.ones(self.n_laser, dtype=np.float32)

        self.scan_last = np.zeros((self.frame_stack - 1, self.n_laser), dtype=np.float32)
        self.lidar_obs = np.zeros((1, self.frame_stack, self.n_laser), dtype=np.float32)
        
        self.global_time = 0.0
        self.global_step = 0
        self.time_limit = 50
        self.time_step = 0.2
        self.max_episode_step = int(self.time_limit / self.time_step)
        self.success_reward = 20.0
        self.collision_penalty = -20.0
        self.flip_yaw_action_penalty = -0.005
        self.discomfort_dist = 0.5
        self.discomfort_penalty_factor = 0.2  # 0.2
        self.action_rate_linear_penalty_factor = 0.005  # 0.005
        self.action_rate_angular_penalty_factor = 0.02  # 0.02
        self.spin_penalty_factor = 0.05  # 0.05
        self.goal_distance_factor = 4.0  # 4.0

        self.circle_radius = 4.0 # human distribution margin
        self.static_obstacle_area_x = 3.0 # static obstacle distribution area
        self.static_obstacle_area_y = 1.5 
        self.human_num_max = 4
        self.human_radius = 0.3
        self.static_obstacle_num_max = 3
        self.robot_visible_threshold = 1.5

        self.human_num = 0
        self.static_obstacle_num = 0

        self.humans = None
        self.human_policy_sfm = None
        self.human_v_pref = (0.5, 1.5)
        self.static_obstacles = None
        self.static_obstacles_sfm = None
        self.robot = Robot()
        self.robot.time_step = self.time_step
        self.robot.v_pref = self.action_range[1, 0]
        self.action_last = np.zeros(2) 

        if self.human_policy == 'replay':
            self.human_dataset = None  # if playing human trajectory dataset 
            # dataset_path = ['datasets/eth/replay_data_eth.txt', 
            #                 'datasets/eth/replay_data_eth_reverse.txt',
            #                 'datasets/ucy/zara01/replay_data_ucy.txt',
            #                 'datasets/ucy/zara01/replay_data_ucy_reverse.txt',
            #                 'datasets/ucy/zara02/replay_data_ucy.txt',
            #                 'datasets/ucy/zara02/replay_data_ucy_reverse.txt']
            dataset_path = ['datasets/eth/replay_data_eth.txt',
                            'datasets/eth/replay_data_eth_reverse.txt',]
            self.dataset = []
            for path in dataset_path:
                self.dataset.append(np.loadtxt(path))
            self.selected_dataset = self.dataset[0]
            self.dataset_frame_num = int(self.selected_dataset[-1, 0])
            self.dataset_start_frame_id = 0

            self.human_num_max = 7
            self.static_obstacle_num_max = 0

        self.position_noise = 0.03

        self.action_space = spaces.Box(
            low=self.action_range[0], 
            high=self.action_range[1], 
            dtype=np.float32
        )

        # 2. Define Observation Space
        # Using a Dict to combine the matrix and the vector
        self.observation_space = spaces.Dict({
            "lidar": spaces.Box(low=0.0, high=1.0, shape=(1, self.frame_stack, self.n_laser), dtype=np.float32),
            "goal_action": spaces.Box(low=-1.0, high=1.0, shape=(self.goal_action_dim,), dtype=np.float32),
            "robot": spaces.Box(low=-np.inf, high=np.inf, shape=(self.robot_dim,), dtype=np.float32),
            "obstacles": spaces.Box(low=-np.inf, high=np.inf, 
                                    shape=(self.human_num_max + self.static_obstacle_num_max, self.obstacle_dim), 
                                    dtype=np.float32)
        })

        # Rendering objects
        self.fig = None
        self.ax = None

    def generate_random_static_obstacle(self):
        self.static_obstacle_num = int(np.random.randint(self.static_obstacle_num_max, size=1)[0] + 1)
        self.static_obstacles = np.zeros((self.static_obstacle_num, 3), dtype=np.float32)
        while True:
            positions_x = np.random.uniform(-self.static_obstacle_area_x, self.static_obstacle_area_x, 
                                            (self.static_obstacle_num, 1))
            positions_y = np.random.uniform(-self.static_obstacle_area_y, self.static_obstacle_area_y, 
                                            (self.static_obstacle_num, 1))
            radiuses = np.random.uniform(0.2, 0.4, (self.static_obstacle_num, 1))
            collision = False
            for i in range(self.static_obstacle_num):
                temp = False
                for j in range(i + 1, self.static_obstacle_num):
                    # allow 0.1m overlap
                    if hypot(positions_x[i, 0] - positions_x[j, 0], \
                             positions_y[i, 0] - positions_y[j, 0]) <= radiuses[i, 0] + radiuses[j, 0] - 0.1:
                        collision = True
                        temp = True
                        break
                if temp:
                    break
            if not collision:
                self.static_obstacles = np.hstack((positions_x, positions_y, radiuses))
                break
        if self.human_policy == 'sfm':
            self.static_obstacles_sfm = []
            for i in range(self.static_obstacle_num):
                x_center = self.static_obstacles[i, 0]
                y_center = self.static_obstacles[i, 1]
                half_size = self.static_obstacles[i, 2]
                x_min = x_center - half_size
                x_max = x_center + half_size
                y_min = y_center - half_size
                y_max = y_center + half_size
                self.static_obstacles_sfm.append([x_min, x_max, y_min, y_max])

    def generate_random_human_position(self):
        self.human_num = int(np.random.randint(self.human_num_max, size=1)[0] + 1)
        self.humans = [None] * self.human_num
        for i in range(self.human_num):
            self.humans[i] = self.generate_circle_crossing_human()

        if self.human_policy == 'orca':
            for i in range(self.human_num):
                human_policy = ORCA()
                human_policy.time_step = self.time_step
                human_policy.max_speed = self.humans[i].v_pref
                human_policy.radius = self.humans[i].radius
                human_policy.max_robot_speed = self.robot.v_pref
                self.humans[i].set_policy(human_policy)
        elif self.human_policy == 'sfm':
            initial_state_numpy = self.get_agent_state(init_state=True)
            self.human_policy_sfm = SFM(initial_state_numpy, obs=self.static_obstacles_sfm)

    def generate_circle_crossing_human(self):
        if self.static_obstacles is None:
            raise NotImplementedError(self.static_obstacles)
        human = Human()
        human.time_step = self.time_step

        human.radius = 0.3
        if self.random_human_v_pref:
            human.v_pref = np.random.uniform(*self.human_v_pref, 1)[0]
        else:
            human.v_pref = 1.0
        while True:
            angle = np.random.random() * np.pi * 2
            # add some noise to simulate all the possible cases robot could meet with human
            px_noise = (np.random.random() - 0.5) * human.v_pref
            py_noise = (np.random.random() - 0.5) * human.v_pref
            px = self.circle_radius * np.cos(angle) + px_noise
            py = self.circle_radius * np.sin(angle) + py_noise
            collide = False
            for agent in [self.robot] + self.humans:
                if agent is None:
                    continue
                min_dist = human.radius + agent.radius + self.discomfort_dist
                if norm((px - agent.px, py - agent.py)) < min_dist or \
                        norm((px - agent.gx, py - agent.gy)) < min_dist:
                    collide = True
                    break
            for static_obs in range(self.static_obstacle_num):
                min_dist = human.radius + self.static_obstacles[static_obs, 2] + self.discomfort_dist
                if norm((px - self.static_obstacles[static_obs, 0], 
                         py - self.static_obstacles[static_obs, 1])) < min_dist:
                    collide = True
                    break
            if not collide:
                # px, py, gx, gy, vx, vy, theta
                human_theta = atan2(-py - py, -px - px)
                human.set(px, py, -px, -py, 0, 0, human_theta)
                break
        return human
    
    def generate_human_position_from_dataset(self):
        self.selected_dataset = random.choice(self.dataset)
        min_dist = self.robot.radius + self.human_radius + self.discomfort_dist
        while True:
            collide = False
            dataset_start_frame_id_tmp = np.random.randint(self.dataset_frame_num, size=1)[0]
            # Find all rows where the first column equals dataset_start_frame_id_tmp
            matching_rows = self.selected_dataset[self.selected_dataset[:, 0] == dataset_start_frame_id_tmp]
            for row in matching_rows:
                if norm((self.robot.px - row[2], self.robot.py - row[3])) < min_dist:
                    collide = True
                    break
            if not collide:
                self.dataset_start_frame_id = dataset_start_frame_id_tmp
                break
        
    '''use c library to generate lidar scan, which is fast'''
    def get_lidar(self, human_circles, isReset=False):
        robot_pose_new = np.array([self.robot.px, self.robot.py, self.robot.theta], dtype=np.float32)
        scans_raw, scan_lines = cal_laser(human_circles, robot_pose_new)

        self.scan_intersection = np.zeros((self.n_laser, 2, 2), dtype=np.float32)
        scan_end = np.zeros((self.n_laser, 2), dtype=np.float32)
        for i in range(self.n_laser):
            ### used for visualization
            self.scan_intersection[i, 0, 0] = scan_lines[i, 0]
            self.scan_intersection[i, 0, 1] = scan_lines[i, 1]
            self.scan_intersection[i, 1, 0] = scan_lines[i, 2]
            self.scan_intersection[i, 1, 1] = scan_lines[i, 3]
            scan_end[i, :] = np.array([self.scan_intersection[i, 1, 0], self.scan_intersection[i, 1, 1]])
            ### used for visualization

        if isReset:
            self.scan_current = np.clip(scans_raw, self.laser_min_range, self.laser_max_range)
            for frame_idx in range(self.frame_stack - 1):
                self.scan_last[frame_idx] = np.copy(self.scan_current)
        else:
            for frame_idx in range(self.frame_stack - 2):
                self.scan_last[self.frame_stack - frame_idx - 2] = np.copy(self.scan_last[self.frame_stack - frame_idx - 3])
            self.scan_last[0] = np.copy(self.scan_current) 
            self.scan_current = np.clip(scans_raw, self.laser_min_range, self.laser_max_range) 

        lidar_obs = np.hstack((self.scan_current, self.scan_last.flatten()))
        self.lidar_obs = np.reshape(lidar_obs, (1, self.frame_stack, self.n_laser))
        self.lidar_obs[np.isnan(self.lidar_obs)] = self.laser_min_range

    def get_agent_state(self, init_state=False):
        agent_state_list = []
        for i in range(self.human_num):
            # px, py, vx, vy, gx, gy
            single_human_state = np.array([self.humans[i].px, self.humans[i].py, 
                                           self.humans[i].vx, self.humans[i].vy,   
                                           self.humans[i].gx, self.humans[i].gy], dtype=np.float32)
            if init_state:
                single_human_state[2] = 1.0   # human preferred speed
                single_human_state[3] = 0.0
            agent_state_list.append(single_human_state)
        # assuming the robot is static, px = gx, and py = gy
        state_robot = np.array([self.robot.px, self.robot.py, 0.0, 0.0, self.robot.px, self.robot.py], dtype=np.float32)
        agent_state_list.append(state_robot)  # the last state is from the robot
        agent_state_numpy = np.array(agent_state_list)
        return agent_state_numpy
    
    def filter_humans_far(self, humans_raw):
        robot = np.array([self.robot.px, self.robot.py], dtype=np.float32)
        humans_raw_xy = humans_raw[:, [2, 3]]
        distances = np.sqrt(np.sum((humans_raw_xy - robot) ** 2, axis=1))
        sorted_indices = np.argsort(distances)
        humans_filtered = humans_raw[sorted_indices[:self.human_num_max]]
        return humans_filtered
    
    def get_ostacle_states(self):
        obstacle_states = 100.0 * np.ones((self.human_num_max + self.static_obstacle_num_max, self.obstacle_dim), dtype=np.float32)
        if self.human_policy == 'replay':
            frame_id = (self.dataset_start_frame_id + self.global_step) % self.dataset_frame_num
            matching_rows = self.selected_dataset[self.selected_dataset[:, 0] == frame_id]
            human_num = matching_rows.shape[0]
            if human_num > self.human_num_max:  # keep only self.human_num_max humans that are closest to the robot
                matching_rows = self.filter_humans_far(matching_rows)
                human_num = self.human_num_max
            for i in range(human_num):
                obstacle_states[i] = np.array([matching_rows[i, 2], matching_rows[i, 3], self.human_radius, 
                                               matching_rows[i, 4], matching_rows[i, 5]], dtype=np.float32)
        else:
            for i in range(self.human_num):
                obstacle_states[i] = np.array([self.humans[i].px, self.humans[i].py, self.humans[i].radius, 
                                               self.humans[i].vx, self.humans[i].vy], dtype=np.float32)
            for j in range (self.static_obstacle_num):
                obstacle_states[self.human_num + j] = np.array([self.static_obstacles[j, 0], 
                                                                self.static_obstacles[j, 1],
                                                                self.static_obstacles[j, 2],
                                                                0.0, 0.0])
        return obstacle_states

    def step(self, action):
        if self.human_policy == 'orca':
            human_actions = np.zeros((self.human_num, 2), dtype=np.float32)
            for i in range(self.human_num):
                # observation for humans is always coordinates
                ob = [other_human.get_observable_state() for other_human in self.humans if other_human != self.humans[i]]
                for k in range(self.static_obstacle_num):
                    ob.append(ObservableState(
                            self.static_obstacles[k, 0], 
                            self.static_obstacles[k, 1], 
                            0.0, 0.0, self.static_obstacles[k, 2])
                            )
                if self.robot_visible_threshold * hypot(self.robot.vx, self.robot.vy) < hypot(self.humans[i].vx, self.humans[i].vy):
                    ob.append(ObservableState(self.robot.px, self.robot.py, self.robot.vx, self.robot.vy, self.robot.radius))
                    action_temp = self.humans[i].act(ob, has_robot=True)
                    human_actions[i] = np.array([action_temp[0], action_temp[1]], dtype=np.float32)
                else:
                    action_temp = self.humans[i].act(ob)
                    human_actions[i] = np.array([action_temp[0], action_temp[1]], dtype=np.float32)
        elif self.human_policy == 'sfm':
            human_actions = self.human_policy_sfm.predict()
        
        robot_theta = self.robot.theta + action[1] * self.time_step
        translation = action[0] * self.time_step
        robot_x = self.robot.px + translation * cos(robot_theta)
        robot_y = self.robot.py + translation * sin(robot_theta)

        if robot_theta > np.pi:
            robot_theta -= (2.0 * np.pi)
        elif robot_theta < -np.pi:
            robot_theta += (2.0 * np.pi)
        
        actual_linear_v = hypot(robot_x - self.robot.px, robot_y - self.robot.py) / self.time_step
        actual_angular_v = (robot_theta - self.robot.theta) / self.time_step

        self.global_time += self.time_step
        self.global_step += 1

        # update states
        self.robot.update_states(robot_x, robot_y, robot_theta, [actual_linear_v, actual_angular_v])
        
        if self.human_policy != 'replay':
            for i in range(self.human_num):
                self.humans[i].update_states(human_actions[i])
            # update human states for sfm
            if self.human_policy == 'sfm':
                agent_state = self.get_agent_state()
                self.human_policy_sfm.update(agent_state)

        obstacle_states = self.get_ostacle_states()
        # get new laser scan and grid map
        self.get_lidar(obstacle_states[:, :3]) 

        dx = self.robot.gx - self.robot.px
        dy = self.robot.gy - self.robot.py
        theta = self.robot.theta
        y_rel = dy * cos(theta) - dx * sin(theta)
        x_rel = dy * sin(theta) + dx * cos(theta)
        goal_dist = self.robot.get_goal_distance()
        goal_orient = atan2(y_rel, x_rel)
        
        # if reaching goal
        if self.eval:
            reaching_goal = goal_dist < (self.robot.radius - 0.0)
        else:
            reaching_goal = goal_dist < (self.robot.radius - 0.1)

        terminated = False
        truncated = False

        info = {'success': False,
                'collision': False,
                'out_area': False,
                'timeout': False,
                'fall': False}

        out_area = False
        # collision detection between the robot and humans
        collision = False
        dmin = self.scan_current.min()
        if dmin <= self.robot.radius:
            if norm(action) > 0.1:
                collision = True
        
        if action.shape[0] == 4:  
            if action[2]:
                terminated = True
                info['fall'] = True
                collision = True
            if action[3]: # truncated because humanoid locomotion truncates
                truncated = True
                info['timeout'] = True

        if reaching_goal:
            r_main = self.success_reward
        elif collision:
            r_main = self.collision_penalty
        elif (dmin - self.robot.radius) < self.discomfort_dist:
            if dmin - self.robot.radius > 0.0:
                r_main = self.discomfort_penalty_factor * np.clip(np.log((dmin - self.robot.radius) / self.discomfort_dist), -10.0, 0.0)
            else:
                r_main = 0.0
        else:
            r_main = self.goal_distance_factor * (self.goal_distance_last - goal_dist)
        r_spin = -self.spin_penalty_factor * action[1] ** 2 
        dv = (action[0] - self.action_last[0]) / self.action_range[1, 0]
        dw = (action[1] - self.action_last[1]) / self.action_range[1, 1]
        r_action_rate = -self.action_rate_linear_penalty_factor * dv * dv - self.action_rate_angular_penalty_factor * dw * dw
        r_time = -0.025
        reward = r_main + r_spin + r_action_rate + r_time

        self.action_last = np.array([action[0], action[1]], dtype=np.float32)
        self.goal_distance_last = goal_dist
        if collision:
            terminated = True
            info['collision'] = True
        elif out_area:
            terminated = True
            info['out_area'] = True
        elif reaching_goal:
            terminated = True
            info['success'] = True
        elif self.global_step == self.max_episode_step:
            if action.shape[0] == 2:  # no humanoid used
                truncated = True
                info['timeout'] = True
        
        if self.human_policy != 'replay':
            for i, human in enumerate(self.humans):
                # let humans move circularly from two points
                if human.reached_destination():
                    self.humans[i].gx = -self.humans[i].gx
                    self.humans[i].gy = -self.humans[i].gy

        

        # get the observation
        goal_action = np.array([goal_dist / self.square_width, goal_orient / np.pi, 
                                self.action_last[0] / self.action_range[1, 0],
                                self.action_last[1] / self.action_range[1, 1]], dtype=np.float32)

        robot_state = np.array([self.robot.px, self.robot.py, 
                                self.robot.vx, self.robot.vy, self.robot.radius, 
                                self.robot.gx, self.robot.gy, self.robot.v_pref, self.robot.theta], dtype=np.float32)
        
        obs = {
            "lidar": self.lidar_obs,
            "goal_action": goal_action,
            "robot": robot_state,
            "obstacles": obstacle_states
        }

        # px, py, gx, gy, linear velocity, angular velocity, orientation
        log_robot = np.array([self.robot.px, self.robot.py, self.robot.gx, self.robot.gy, action[0], action[1], self.robot.theta], dtype=np.float32)
        # px, py, radius
        log_obstacles = obstacle_states[:, :3]
        self.log_env['robot'][self.global_step % self.max_episode_step] = log_robot
        self.log_env['obstacles'][self.global_step % self.max_episode_step] = log_obstacles
        info['log_env'] = self.log_env
        
        return obs, reward, terminated, truncated, info
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.global_time = 0.0
        self.global_step = 0
        self.action_last = np.zeros(2)
        self.static_obstacles = None
        self.log_env = {}

        # px, py, gx, gy, vx, vy, theta
        self.robot.set(-self.circle_radius, 0.0, self.circle_radius, 0.0, 0.0, 0.0, 0.0)
        
        self.goal_distance_last = self.robot.get_goal_distance()

        # 3,5 save
        # np.random.seed(5)
        if self.human_policy == 'replay':
            self.generate_human_position_from_dataset()
        else:
            self.generate_random_static_obstacle()  # generate static obstacles at first
            self.generate_random_human_position()

        obstacle_states = self.get_ostacle_states()
        self.get_lidar(obstacle_states[:, :3], isReset=True) 

        dx = self.robot.gx - self.robot.px
        dy = self.robot.gy - self.robot.py
        theta = self.robot.theta
        y_rel = dy * cos(theta) - dx * sin(theta)
        x_rel = dy * sin(theta) + dx * cos(theta)
        goal_dist = hypot(x_rel, y_rel)
        goal_orient = atan2(y_rel, x_rel)
        
        goal_action = np.array([goal_dist / self.square_width, goal_orient / np.pi, 
                                self.action_last[0] / self.action_range[1, 0],
                                self.action_last[1] / self.action_range[1, 1]], dtype=np.float32)

        info = {'success': False,
                'collision': False,
                'out_area': False,
                'timeout': False,}
        
        robot_state = np.array([self.robot.px, self.robot.py, 
                                self.robot.vx, self.robot.vy, self.robot.radius, 
                                self.robot.gx, self.robot.gy, self.robot.v_pref, self.robot.theta], dtype=np.float32)
        obs = {
            "lidar": self.lidar_obs,
            "goal_action": goal_action,
            "robot": robot_state,
            "obstacles": obstacle_states
        }

        
        self.log_env = {'robot': -100.0 * np.ones((self.max_episode_step, 7), dtype=np.float32),
                        'obstacles': -100.0 * np.ones((self.max_episode_step, self.human_num_max + self.static_obstacle_num_max, 3), 
                                                      dtype=np.float32)}
        # px, py, gx, gy, linear velocity, angular velocity, orientation
        log_robot = np.array([self.robot.px, self.robot.py, self.robot.gx, self.robot.gy, 0.0, 0.0, self.robot.theta], dtype=np.float32)
        # px, py, radius
        log_obstacles = obstacle_states[:, :3]
        self.log_env['robot'][self.global_step] = log_robot
        self.log_env['obstacles'][self.global_step] = log_obstacles
        info['log_env'] = self.log_env

        return obs, info

    def render(self):
        if self.render_mode is None:
            return

        # Initialize the figure only once
        if self.fig is None:
            if self.render_mode == "human":
                plt.ion()  # Interactive mode on
            self.fig, self.ax = plt.subplots(figsize=(6, 6))
        
        self.ax.clear() # Clear the previous frame
        
        # --- Your Matplotlib Code Integration ---
        self.ax.set_xlim(-5.0, 5.0)
        self.ax.set_ylim(-5.0, 5.0)
        self.ax.set_aspect('equal') # Ensure circles don't look like ovals

        # Draw Humans
        if self.human_policy == 'replay':
            obstacle_states = self.get_ostacle_states()
            for obs in obstacle_states:
                if fabs(obs[0]) > 50.0:
                    break
                else:
                    human_circle = plt.Circle((obs[0], obs[1]), obs[2], fill=False, color='b')
                    self.ax.add_artist(human_circle)
        else:
            for human in self.humans:
                human_circle = plt.Circle(human.get_position(), human.radius, fill=False, color='b')
                self.ax.add_artist(human_circle)

        # Draw Robot
        self.ax.add_artist(plt.Circle(self.robot.get_position(), self.robot.radius, fill=True, color='r'))

        # Draw Obstacles
        for i in range(self.static_obstacle_num):
            obstacle = plt.Circle(
                (self.static_obstacles[i, 0], self.static_obstacles[i, 1]), 
                self.static_obstacles[i, 2],
                fill=True, color='c'
            )
            self.ax.add_artist(obstacle)

        # Draw Text/Time
        self.ax.text(-4.5, -4.5, f"{self.global_time:.2f}", fontsize=15)

        # Draw Robot Direction Arrow
        x, y, theta = self.robot.px, self.robot.py, self.robot.theta
        dx, dy = cos(theta), sin(theta)
        self.ax.arrow(x, y, dx, dy, width=0.01, length_includes_head=True, 
                      head_width=0.15, head_length=0.3, fc='r', ec='r')

        # Draw Laser Scans
        lines = [self.scan_intersection[ii] for ii in range(0, self.n_laser, 36)]
        lc = mc.LineCollection(lines, colors='gray', linewidths=0.5, alpha=0.5)
        self.ax.add_collection(lc)
        # ----------------------------------------

        if self.render_mode == "human":
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            plt.pause(0.001)
        elif self.render_mode == "rgb_array":
            # Convert the Matplotlib figure to a numpy RGB array (for video logging)
            self.fig.canvas.draw()
            return np.array(self.fig.canvas.renderer.buffer_rgba())

    def close(self):
        """Cleanup when the environment is closed"""
        if self.fig is not None:
            plt.close(self.fig)

