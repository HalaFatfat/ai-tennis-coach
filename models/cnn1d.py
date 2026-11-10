# B2 – 1D CNN classifier – Person B
"""
Temporal 1D CNN for stroke classification.

Input  (B, 64, 23, C)  -- dataset layout: time, joint, coordinate
  -> permute(0, 2, 3, 1) -> (B, 23, C, 64)
  -> reshape            -> (B, 23*C, 64)   channel j*C + c = joint j, coord c
  -> n x [Conv1d -> BatchNorm1d -> ReLU -> Dropout]   (convolution over time)
  -> mean over time -> Linear -> (B, 12) logits

    python -m models.cnn1d      # layout self-check + parameter count
"""

import torch
from torch import nn

NUM_FRAMES = 64
NUM_JOINTS = 23
NUM_CLASSES = 12

DEFAULT_CONFIG = {
    "in_coords": 3,
    "channels": [64, 64, 128],
    "kernel_size": 5,
    "dropout": 0.3,
    "pool_every": 0,
}


def to_channels_first(x):
    """(B, T, J, C) -> (B, J*C, T). Channel j*C + c holds joint j, coordinate c.

    The permute keeps time on the last axis; a plain reshape of (B, T, J, C)
    would mix time steps into the channel axis.
    """
    b, t, j, c = x.shape
    return x.permute(0, 2, 3, 1).reshape(b, j * c, t)


def check_layout(num_coords=3, num_frames=NUM_FRAMES, num_joints=NUM_JOINTS):
    """Verify out[b, j*C + c, t] == x[b, t, j, c] for every index."""
    b = 2
    t_idx = torch.arange(num_frames).view(1, -1, 1, 1)
    j_idx = torch.arange(num_joints).view(1, 1, -1, 1)
    c_idx = torch.arange(num_coords).view(1, 1, 1, -1)
    b_idx = torch.arange(b).view(-1, 1, 1, 1)
    # Unique code per (b, t, j, c)
    x = (b_idx * 1_000_000 + t_idx * 10_000 + j_idx * 10 + c_idx).float()
    out = to_channels_first(x)
    assert out.shape == (b, num_joints * num_coords, num_frames), out.shape
    for bb in range(b):
        for t in range(num_frames):
            for j in range(num_joints):
                for c in range(num_coords):
                    assert out[bb, j * num_coords + c, t] == x[bb, t, j, c]
    # Same check, vectorised, via the expected codes
    expected = (b_idx.view(-1, 1, 1) * 1_000_000
                + torch.arange(num_frames).view(1, 1, -1) * 10_000
                + (torch.arange(num_joints * num_coords) // num_coords).view(1, -1, 1) * 10
                + (torch.arange(num_joints * num_coords) % num_coords).view(1, -1, 1)).float()
    assert torch.equal(out, expected)
    return True


_LAYOUT_CHECKED = set()


class CNN1D(nn.Module):
    def __init__(self, in_coords=3, channels=(64, 64, 128), kernel_size=5, dropout=0.3,
                 pool_every=0, num_joints=NUM_JOINTS, num_frames=NUM_FRAMES,
                 num_classes=NUM_CLASSES):
        super().__init__()
        if in_coords not in (2, 3):
            raise ValueError("in_coords must be 2 or 3")
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd (keeps sequence length)")
        if len(channels) < 1:
            raise ValueError("need at least one block")
        if in_coords not in _LAYOUT_CHECKED:
            check_layout(in_coords, num_frames, num_joints)
            _LAYOUT_CHECKED.add(in_coords)

        self.in_coords = in_coords
        self.num_joints = num_joints
        self.num_frames = num_frames

        layers = []
        prev = num_joints * in_coords
        for i, ch in enumerate(channels):
            layers += [
                nn.Conv1d(prev, ch, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(ch),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            if pool_every and (i + 1) % pool_every == 0 and i + 1 < len(channels):
                layers.append(nn.MaxPool1d(2))
            prev = ch
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev, num_classes)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (self.num_frames, self.num_joints, self.in_coords):
            raise ValueError(f"Expected (B, {self.num_frames}, {self.num_joints}, "
                             f"{self.in_coords}), got {tuple(x.shape)}")
        h = self.features(to_channels_first(x))
        return self.classifier(h.mean(dim=-1))


def build_cnn1d(**config):
    """Build from a plain config dict (as saved in checkpoints).

    The fully resolved config (defaults filled in, plain Python types) is
    attached as model.config so checkpoints do not depend on future defaults.
    """
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown CNN1D settings: {sorted(unknown)}")
    cfg = {**DEFAULT_CONFIG, **config}
    cfg = {
        "in_coords": int(cfg["in_coords"]),
        "channels": [int(c) for c in cfg["channels"]],
        "kernel_size": int(cfg["kernel_size"]),
        "dropout": float(cfg["dropout"]),
        "pool_every": int(cfg["pool_every"]),
    }
    model = CNN1D(**{**cfg, "channels": tuple(cfg["channels"])})
    model.config = cfg
    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for c in (3, 2):
        print(f"layout check C={c}: passed" if check_layout(c) else "FAILED")
    for c in (3, 2):
        m = build_cnn1d(in_coords=c)
        out = m(torch.randn(4, NUM_FRAMES, NUM_JOINTS, c))
        print(f"default CNN1D (C={c}): {count_parameters(m):,} parameters, "
              f"input (4, 64, 23, {c}) -> output {tuple(out.shape)}")
    print(build_cnn1d())
