import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class EncoderLidar(nn.Module):
    def __init__(self, obs_shape, encoder_lidar_out_dim, hidden_dim=512):
        super(EncoderLidar, self).__init__()
        
        self.obs_shape = obs_shape

        self.conv1 = nn.Conv2d(1, 32, kernel_size=(2, 20), stride=(1, 10))
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 5))
        
        self.conv2 = nn.Conv2d(32, 32, kernel_size=(2, 2), stride=(1, 1))
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2))
        
        # Flatten and dense layers after convolution
        self.flatten_size = self._get_flatten_size(obs_shape)

        self.out_feature = nn.Sequential(
            nn.Linear(self.flatten_size, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, encoder_lidar_out_dim)
            )

        # self.flatten_size = np.prod(obs_shape)
        # self.out_feature = nn.Sequential(
        #     nn.Linear(self.flatten_size, 512),
        #     nn.ELU(),
        #     nn.Linear(512, 256),
        #     nn.ELU(),
        #     nn.Linear(256, 128),
        #     nn.ELU(),
        #     nn.Linear(128, encoder_lidar_out_dim)
        # )
    
    def _get_flatten_size(self, obs_shape):
        # Function to determine the size after the convolution and pooling
        temp_input = torch.zeros(1, *obs_shape)
        temp_output = self.pool2(self.conv2(self.pool1(self.conv1(temp_input))))
        return temp_output.numel()
    
    def forward(self, lidar_input, detach=False):
        lidar_input = lidar_input.view(lidar_input.size(0), *self.obs_shape)
        
        # Pass through convolutional layers
        x = F.relu(self.conv1(lidar_input))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        
        # Flatten the output of the convolutional layers
        x = x.view(x.size(0), -1)

        if detach:
            x = x.detach()
        
        return self.out_feature(x)

        # lidar_input = lidar_input.view(lidar_input.size(0), self.flatten_size)
        # x = self.out_feature(lidar_input)
        # if detach:
        #     x = x.detach()
        # return x