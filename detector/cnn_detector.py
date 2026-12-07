"""Small binary temporal CNN for the D3 landmark window format."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from detector.motion_baseline import check_windows


@dataclass(frozen=True)
class CNNConfig:
    channels: tuple = (32, 64, 64)
    kernels: tuple = (5, 3, 3)
    dropout: float = 0.2
    velocity: bool = False

    def __post_init__(self):
        object.__setattr__(self, 'channels', tuple(self.channels))
        object.__setattr__(self, 'kernels', tuple(self.kernels))
        if (not self.channels or len(self.channels) != len(self.kernels)
                or any(type(n) is not int or n < 1 for n in (*self.channels, *self.kernels))
                or any(n % 2 == 0 for n in self.kernels) or not 0 <= self.dropout < 1
                or type(self.velocity) is not bool):
            raise ValueError('Require positive channels, odd kernels, boolean velocity, and dropout in [0, 1)')


class CNNDetector(nn.Module):
    score_type = 'stroke_probability'
    detector_type = 'cnn'

    def __init__(self, config=CNNConfig()):
        super().__init__()
        self.config = config
        channels = 92 * (2 if config.velocity else 1)
        layers = []
        for width, kernel in zip(config.channels, config.kernels):
            layers.extend((nn.Conv1d(channels, width, kernel, padding=kernel // 2),
                           nn.GroupNorm(1, width), nn.ReLU(), nn.Dropout(config.dropout)))
            channels = width
        self.temporal = nn.Sequential(*layers)
        self.classifier = nn.Linear(channels, 1)

    @property
    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def forward(self, landmarks, valid, timestamps):
        if (landmarks.ndim != 4 or landmarks.shape[2:] != (23, 3) or landmarks.shape[1] < 2
                or not landmarks.is_floating_point() or valid.dtype != torch.bool
                or valid.shape != landmarks.shape[:-1] or timestamps.shape != landmarks.shape[:2]):
            raise ValueError('Expected landmarks (B,T>=2,23,3), boolean masks (B,T,23), and timestamps (B,T)')
        dt = timestamps.diff(dim=1)
        if not torch.isfinite(timestamps).all() or (dt <= 0).any():
            raise ValueError('Window timestamps must be finite and increasing')
        if (valid & ~torch.isfinite(landmarks).all(dim=-1)).any():
            raise ValueError('Valid landmarks must be finite')
        frame_mask = valid.any(dim=2)
        if not frame_mask.any(dim=1).all():
            raise ValueError('Each window must contain valid coordinates')
        coords = torch.where(valid[..., None], landmarks, 0)
        features = [coords.flatten(2), valid.to(coords.dtype)]
        if self.config.velocity:
            pairs = valid[:, 1:] & valid[:, :-1]
            velocity = coords.diff(dim=1) / dt.to(coords.dtype)[..., None, None]
            velocity = torch.where(pairs[..., None], velocity, 0)
            features.extend([torch.cat((torch.zeros_like(coords[:, :1]), velocity), dim=1).flatten(2),
                             torch.cat((torch.zeros_like(valid[:, :1]), pairs), dim=1).to(coords.dtype)])
        x = torch.cat(features, dim=2).transpose(1, 2)
        if not torch.isfinite(x).all():
            raise ValueError('Nonfinite temporal input features')
        encoded = self.temporal(x)
        pooled = (encoded * frame_mask[:, None, :]).sum(dim=2) / frame_mask.sum(dim=1, keepdim=True)
        return self.classifier(pooled).squeeze(1)

    def score(self, landmarks, valid, timestamps, batch_size=128):
        check_windows(landmarks, valid, timestamps)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('Inference batch size must be a positive integer')
        device = next(self.parameters()).device
        scores = []
        previous_mode = self.training
        self.eval()
        try:
            with torch.inference_mode():
                for start in range(0, len(landmarks), batch_size):
                    batch = slice(start, start + batch_size)
                    x = torch.as_tensor(landmarks[batch], dtype=torch.float32, device=device)
                    mask = torch.as_tensor(valid[batch], device=device)
                    pts = torch.as_tensor(timestamps[batch], dtype=torch.float64, device=device)
                    scores.append(self(x, mask, pts).sigmoid().cpu().numpy())
        finally:
            self.train(previous_mode)
        return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)
