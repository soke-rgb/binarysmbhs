import numpy as np

# For ML stuff
import torch
from torch import cuda, optim, Tensor
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, sampler
import torch.nn.functional as F
# from torch_utils import AverageMeter
import math
import matplotlib.pyplot as plt
from numpy import inf

    
class cnn1d(nn.Module):
    def __init__(self):
        super().__init__()

        # Convolutional feature extraction
        self.conv1 = nn.Conv1d(1, 32, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.conv4 = nn.Conv1d(128, 128, kernel_size=3, padding=1)

        # Normalization
        self.norm1 = nn.GroupNorm(8, 32)
        self.norm2 = nn.GroupNorm(8, 64)
        self.norm3 = nn.GroupNorm(8, 128)
        self.norm4 = nn.GroupNorm(8, 128)

        # Pooling
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(8)
        self.maxpool = nn.AdaptiveMaxPool1d(8)

        # Classification head
        self.fc1 = nn.Linear(128 * 8 * 2, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 2)

        self.dropout = nn.Dropout(0.2)
        self.activation = nn.LeakyReLU(0.01)

    def forward(self, x):

        # Accept (batch_size, sequence_length)
        # or (batch_size, 1, sequence_length)
        if x.ndim == 2:
            x = x.unsqueeze(1)

        x = self.pool(self.activation(self.norm1(self.conv1(x))))
        x = self.pool(self.activation(self.norm2(self.conv2(x))))
        x = self.pool(self.activation(self.norm3(self.conv3(x))))
        x = self.activation(self.norm4(self.conv4(x)))

        # Combine average and maximum temporal features
        x = torch.cat(
            [self.avgpool(x), self.maxpool(x)],
            dim=1
        )

        x = torch.flatten(x, start_dim=1)

        x = self.dropout(self.activation(self.fc1(x)))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)

        return x


class cnn2d(nn.Module):
    def __init__(self):
        super(cnn2d, self).__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        self.bn1 = nn.BatchNorm2d(16)
        self.bn2 = nn.BatchNorm2d(32)
        self.bn3 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(64 * 28 * 10, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 2)

        self.activation = nn.LeakyReLU(0.01)

    def forward(self, x):
        x = self.pool(self.activation(self.bn1(self.conv1(x))))
        x = self.pool(self.activation(self.bn2(self.conv2(x))))
        x = self.pool(self.activation(self.bn3(self.conv3(x))))

        x = torch.flatten(x, start_dim=1)

        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)

        return x


class IrregularStem(nn.Module):
    """One token per observation; no interpolation or regular-grid FFT."""
    def __init__(self, d=128, period_min=8., period_max=3500., n_freq=32):
        super().__init__()
        periods = torch.logspace(math.log10(period_min), math.log10(period_max), n_freq)
        self.register_buffer('omega', 2*math.pi / periods)
        self.period_min = period_min
        self.embed = nn.Sequential(nn.Linear(4 + 2 * n_freq, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x, t, dy, mask):
        dt = torch.diff(t, dim=1, prepend=t[:, :1]).clamp_min(0)
        phase = t.float().unsqueeze(-1) * self.omega.float()
        features = torch.cat((x.unsqueeze(-1), dy.clamp_min(1e-8).log().unsqueeze(-1),
                              torch.log1p(dt/self.period_min).unsqueeze(-1),
                              torch.log1p(t/self.period_min).unsqueeze(-1),
                              phase.sin(), phase.cos()), dim=-1)
        return self.embed(features.masked_fill(mask.unsqueeze(-1), 0))
