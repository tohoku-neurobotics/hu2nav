import torch
import torch.nn as nn
from torch.nn.functional import softmax, relu
from torch.nn import Parameter

def mlp(input_dim, mlp_dims, last_relu=False):
    layers = []
    mlp_dims = [input_dim] + mlp_dims
    for i in range(len(mlp_dims) - 1):
        layers.append(nn.Linear(mlp_dims[i], mlp_dims[i + 1]))
        if i != len(mlp_dims) - 2 or last_relu:
            layers.append(nn.ReLU())
    net = nn.Sequential(*layers)
    return net

class EncoderObstacles(nn.Module):
    def __init__(self, robot_state_dim, human_state_dim, X_dim):
        """ The current code might not be compatible with models trained with previous version
        """
        super().__init__()
        # design choice
        self.num_layer = 2
        self.robot_state_dim = robot_state_dim
        self.human_state_dim = human_state_dim
        self.X_dim = X_dim

        wr_dims = [64, self.X_dim]
        wh_dims = [64, self.X_dim]
        self.w_r = mlp(robot_state_dim, wr_dims, last_relu=True)
        self.w_h = mlp(human_state_dim, wh_dims, last_relu=True)
        self.w_a = Parameter(torch.randn(self.X_dim, self.X_dim))

        # TODO: try other dim size
        embedding_dim = self.X_dim
        self.Ws = torch.nn.ParameterList()
        for i in range(self.num_layer):
            if i == 0:
                self.Ws.append(Parameter(torch.randn(self.X_dim, embedding_dim)))
            elif i == self.num_layer - 1:
                self.Ws.append(Parameter(torch.randn(embedding_dim, embedding_dim)))
            else:
                self.Ws.append(Parameter(torch.randn(embedding_dim, self.X_dim)))

    def forward(self, robot_state, obstacle_states):
        # compute feature matrix X
        # (batch_size, num_envs, robot_state_dim) 
        robot_state_embedings = self.w_r(robot_state)
        obstacle_states_embedings = self.w_h(obstacle_states)
        X = torch.cat([robot_state_embedings, obstacle_states_embedings], dim=-2)

        H = X
        next_H = X

        for i in range(self.num_layer):
            A = torch.matmul(torch.matmul(H, self.w_a), H.permute(0, 2, 1))
            A = softmax(A, dim=2)
            next_H = relu(torch.matmul(torch.matmul(A, H), self.Ws[i]))
            H = next_H

        return next_H
