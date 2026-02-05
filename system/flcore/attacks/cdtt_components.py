import torch
import torch.nn as nn
import torch.nn.functional as F


class TriggerGenerator(nn.Module):
    def __init__(self, input_channels=3, img_size=32):
        super(TriggerGenerator, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 16, 3, padding=1)
        self.conv4 = nn.Conv2d(16, input_channels, 3, padding=1)
        self.tanh = nn.Tanh() 

    def forward(self, x):
        out = F.relu(self.conv1(x))
        out = F.relu(self.conv2(out))
        out = F.relu(self.conv3(out))
        out = self.tanh(self.conv4(out))
        return out 

def feature_matching_loss(clean_feats, poison_feats):
    return F.mse_loss(poison_feats, clean_feats)

def perception_loss(noise):
    return torch.norm(noise, p=2)