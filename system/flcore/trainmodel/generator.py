
import torch
import torch.nn as nn

class TriggerGenerator(nn.Module):
    def __init__(self, input_channels=3, hidden_channels=32, epsilon=0.1):
        super(TriggerGenerator, self).__init__()
        self.epsilon = epsilon

        self.net = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, input_channels, kernel_size=3, padding=1),
            nn.Tanh() 
        )

    def forward(self, x):
        return self.net(x) * self.epsilon