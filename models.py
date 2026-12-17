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
        super().__init__() 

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

class PeriodicWhisper(nn.Module):
    def __init__(self, mode='spectrogram', d_model=128, heads=4, layers=4,
                 dropout=0.1, n_fft=256, hop=32, patch=8, period_min=8., period_max=128.):
        super().__init__()
        self.mode, self.patch = mode, patch
        if d_model % 2 or d_model % heads:
            raise ValueError('d_model must be even and divisible by heads')
        if mode == 'spectrogram':
            if n_fft < 8 or n_fft % 4 or not 0 < hop <= n_fft//2:
                raise ValueError('n_fft must be divisible by 4; 0 < hop <= n_fft/2')
            self.stem = SpectralStem(d_model, n_fft, hop)
        elif mode == 'raw':
            # Nonoverlapping learned patches, directly from the measured values.
            # self.stem = nn.Conv1d(1, d_model, kernel_size=patch, stride=patch)
            self.stem = nn.Sequential(
                nn.Conv1d(1, 64, kernel_size=7, padding=3),
                nn.GELU(),
                nn.Conv1d(64, d_model, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, 
                          padding=1),
                nn.GELU(),
            )
        elif mode == 'irregular':
            self.stem = IrregularStem(d_model, period_min, period_max)
        else:
            raise ValueError(mode)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, heads, 4*d_model, dropout,
                                       activation='gelu', batch_first=True, norm_first=True)
            for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        self.pool = nn.Linear(d_model, 1)
        self.classifier = nn.Sequential(nn.Linear(d_model, d_model//2), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(d_model//2, 1))

    def forward(self, x, t=None, dy=None, mask=None):
        if self.mode == 'spectrogram':
            z = self.stem(x)
        elif self.mode == 'raw':
            # Pad the final partial patch; no whole padding tokens in regular mode.
            # z = self.stem(F.pad(x[:, None, :], (0, (-x.shape[1]) % self.patch))).transpose(1, 2)
            z = self.stem(x.unsqueeze(1)).transpose(1, 2)
        else:
            z = self.stem(x, t, dy, mask)
        if self.mode != 'irregular':
            z = z + sinusoidal_positions(z.shape[1], z.shape[2], z.device).to(z.dtype)
        for block in self.blocks:
            z = block(z, src_key_padding_mask=mask)
        z = self.norm(z)
        scores = self.pool(z).squeeze(-1).float()
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        weights = scores.softmax(dim=1).to(z.dtype)
        pooled = (weights.unsqueeze(-1) * z).sum(dim=1)
        return self.classifier(pooled).squeeze(-1)  # logits, not probabilities

    @torch.no_grad()
    def initialize_whisper(self):
        """Optional actual transfer from Whisper-tiny (no speech decoder).
        Only attention/MLP/norm weights transfer; the new stem/head stay random.
        Requires transformers and access to Hugging Face weights.
        """
        from transformers import WhisperModel
        src = WhisperModel.from_pretrained('openai/whisper-tiny').encoder
        if len(self.blocks) != len(src.layers) or self.norm.normalized_shape != (384,):
            raise ValueError('Whisper-tiny requires d_model=384, heads=6, layers=4')
        for dst, layer in zip(self.blocks, src.layers):
            attn = layer.self_attn
            q, k, v = attn.q_proj, attn.k_proj, attn.v_proj
            dst.self_attn.in_proj_weight.copy_(torch.cat([q.weight, k.weight, v.weight]))
            biases = [p.bias if p.bias is not None else torch.zeros(p.out_features, dtype=p.weight.dtype)
                      for p in (q, k, v)]
            dst.self_attn.in_proj_bias.copy_(torch.cat(biases))
            dst.self_attn.out_proj.load_state_dict(attn.out_proj.state_dict())
            dst.linear1.load_state_dict(layer.fc1.state_dict())
            dst.linear2.load_state_dict(layer.fc2.state_dict())
            dst.norm1.load_state_dict(layer.self_attn_layer_norm.state_dict())
            dst.norm2.load_state_dict(layer.final_layer_norm.state_dict())
        self.norm.load_state_dict(src.layer_norm.state_dict())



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


