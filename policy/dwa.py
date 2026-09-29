import numpy as np

from math import hypot, cos, sin, fabs

from environment.env_wrapper import MultiEnvManager

class DWA:
    def __init__(self, env: MultiEnvManager):
        self.env = env
        self.num_envs = env.num_envs
        self.action_range = np.array([[0.0, -1.0], [0.5,  1.0]], dtype=np.float32)
        self.time_step = 0.2
        self.robot_radius = 0.3
        self.robot_goal = [4.0, 0.0]
        self.generate_action_choices()

    def generate_action_choices(self):
        action_resolution = [0.05, 0.1]
        action_num = [int((self.action_range[1, 0] - self.action_range[0, 0]) / action_resolution[0]) + 1,
                      int((self.action_range[1, 1] - self.action_range[0, 1]) / action_resolution[1]) + 1]
        action_choice_1 = np.linspace(self.action_range[0, 0], self.action_range[1, 0], num=action_num[0])
        action_choice_2 = np.linspace(self.action_range[0, 1], self.action_range[1, 1], num=action_num[1])
        action_choice_dim = action_num[0] * action_num[1]
        action_choices = np.zeros((action_num[0], action_num[1], 2), dtype=np.float32)
        for i in range(action_num[0]):
            for j in range(action_num[1]):
                action_choices[i, j, :] = np.array([action_choice_1[i], action_choice_2[j]]) 
        self.action_choices = np.reshape(action_choices, (action_choice_dim, 2))

    def cal_dwa_action(self, robot_state, obstacle_states):
        # robot_state: [px, py, orientation]
        # obstacle_states: [x, y, radius, vx, vy]
        # dwa calculate action
        action_dwa_all = np.zeros((self.num_envs, 2), dtype=np.float32)
        dwa_horizon = 5

        for idx in range(self.num_envs):
            action_cost = 99999.9
            action_dwa = np.zeros(2, dtype=np.float32)
            
            for i in range(self.action_choices.shape[0]):
                robot_vel = self.action_choices[i]
                
                robot_x = robot_state[idx, 0]
                robot_y = robot_state[idx, 1]
                robot_theta = robot_state[idx, 8]
                collision = False
                dis_obst = 99999.9
                robot_theta = robot_theta + robot_vel[1] * self.time_step
                if robot_theta > np.pi:
                    robot_theta -= (2.0 * np.pi)
                elif robot_theta < -np.pi:
                    robot_theta += (2.0 * np.pi)
                for j in range(dwa_horizon):
                    # differential model
                    robot_x = robot_x + robot_vel[0] * self.time_step * cos(robot_theta)
                    robot_y = robot_y + robot_vel[0] * self.time_step * sin(robot_theta)
                    # differential model

                    # distance to obstacles
                    for obst in obstacle_states[idx]:
                        if fabs(obst[0]) > 50.0:
                            break
                        obst_x = obst[0] + (j + 1) * obst[3] * self.time_step
                        obst_y = obst[1] + (j + 1) * obst[4] * self.time_step
                  
                        dis_obst_temp = hypot(obst_x - robot_x, obst_y - robot_y)
                        if dis_obst_temp <= obst[2] + self.robot_radius:
                            collision = True
                            break
                        dis_obst = min(dis_obst, dis_obst_temp)

                    if collision:
                        break

                if collision:
                    continue
                dis_goal = hypot(self.robot_goal[0] - robot_x, self.robot_goal[1] - robot_y)
                
                action_cost_temp = 1.0 / (dis_obst + 0.8) + dis_goal * 0.2
                if action_cost > action_cost_temp:
                    action_cost = action_cost_temp
                    action_dwa = robot_vel

            action_dwa_all[idx] = action_dwa
        return action_dwa_all