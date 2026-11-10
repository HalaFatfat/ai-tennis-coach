# B3 – ST-GCN classifier – Person B
"""
Small spatio-temporal graph convolutional network (ST-GCN, Yan et al. 2018)
for stroke classification.

Input (B, 64, 23, C) -- dataset layout: time, joint, coordinate
  -> permute(0, 3, 1, 2) -> (B, C, T, V)
  -> BatchNorm over (V*C) input channels
  -> n x [graph conv -> BN -> ReLU -> temporal conv (k=9) -> BN -> Dropout, + residual, ReLU]
  -> mean over time and joints -> Linear -> (B, 12) logits

Graph: MediaPipe pose connections restricted to the 23 kept joints
(array index = MediaPipe ID - 10, nose = 0), plus nose-shoulder edges.
The final edge list is stored in model.config["edges"], so a model rebuilt
from a checkpoint uses the saved edges and never imports mediapipe.

    python -m models.stgcn                                  # graph + layout checks, parameter count
    python -m models.stgcn --check-checkpoint runs/b3/X/best.pt
"""

import argparse
import sys
from collections import deque

import numpy as np
import torch
from torch import nn

NUM_FRAMES = 64
NUM_JOINTS = 23
NUM_CLASSES = 12
JOINT_IDS = [0] + list(range(11, 33))          # MediaPipe IDs of the kept joints
ID_TO_IDX = {mp_id: i for i, mp_id in enumerate(JOINT_IDS)}
HIP_IDS = (23, 24)
# The nose's MediaPipe edges all go to face points (IDs 1-10) that cleaning
# dropped, so it would be isolated. We connect it to both shoulders instead
# (a symmetric choice that keeps the head attached to the upper body).
NOSE_EDGE_IDS = [(0, 11), (0, 12)]
# Left/right MediaPipe pairs, same as models.dataset.mirror()
LR_PAIRS_IDS = [(i, i + 1) for i in range(11, 33, 2)]

DEFAULT_CONFIG = {
    "in_coords": 3,
    "channels": [32, 32, 64, 64],
    "temporal_kernel": 9,
    "dropout": 0.3,
    "partition": "spatial",
    "edge_importance": False,
    "edges": None,   # None -> read from mediapipe when building a new model
}
PARTITION_NAMES = {"spatial": ["root", "centripetal", "centrifugal"], "uniform": ["uniform"]}


# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------

def mediapipe_edges():
    """Edges (array indices) from mediapipe's pose connections + nose-shoulder edges."""
    from mediapipe.tasks.python.vision import PoseLandmarksConnections

    edges = set()
    for conn in PoseLandmarksConnections.POSE_LANDMARKS:
        a, b = int(conn.start), int(conn.end)
        if a in ID_TO_IDX and b in ID_TO_IDX:
            edges.add(tuple(sorted((ID_TO_IDX[a], ID_TO_IDX[b]))))
    for a, b in NOSE_EDGE_IDS:
        edges.add(tuple(sorted((ID_TO_IDX[a], ID_TO_IDX[b]))))
    return [list(e) for e in sorted(edges)]


def validate_edges(edges):
    out = set()
    for e in edges:
        if len(e) != 2:
            raise ValueError(f"Bad edge {e}")
        a, b = int(e[0]), int(e[1])
        if not (0 <= a < NUM_JOINTS and 0 <= b < NUM_JOINTS) or a == b:
            raise ValueError(f"Bad edge {e}")
        out.add(tuple(sorted((a, b))))
    return [list(e) for e in sorted(out)]


def neighbours(edges):
    nb = [[] for _ in range(NUM_JOINTS)]
    for a, b in edges:
        nb[a].append(b)
        nb[b].append(a)
    return nb


def is_connected(edges):
    nb, seen, queue = neighbours(edges), {0}, deque([0])
    while queue:
        for j in nb[queue.popleft()]:
            if j not in seen:
                seen.add(j)
                queue.append(j)
    return len(seen) == NUM_JOINTS


def hop_distance_to_hips(edges):
    """d(joint) = fewest hops to either hip (IDs 23, 24); both hips have d = 0."""
    nb = neighbours(edges)
    d = np.full(NUM_JOINTS, -1, dtype=np.int64)
    queue = deque()
    for h in HIP_IDS:
        d[ID_TO_IDX[h]] = 0
        queue.append(ID_TO_IDX[h])
    while queue:
        i = queue.popleft()
        for j in nb[i]:
            if d[j] < 0:
                d[j] = d[i] + 1
                queue.append(j)
    if (d < 0).any():
        raise ValueError("Graph is not connected to the hips")
    return d


def build_adjacency(edges, partition="spatial"):
    """Return float32 array (K, V, V) with A[k, j, i] = weight from sender j to receiver i.

    Normalisation as in the original ST-GCN (normalize_digraph): column i of
    (A + I) is divided by its sum (degree of i + 1). "uniform" -> K = 1, that
    matrix. "spatial" -> K = 3, the same entries split by hop distance to the
    hips: d(j) == d(i) root, d(j) < d(i) centripetal, d(j) > d(i) centrifugal.
    """
    a = np.zeros((NUM_JOINTS, NUM_JOINTS), dtype=np.float64)
    for i, j in edges:
        a[i, j] = a[j, i] = 1.0
    a_hat = a + np.eye(NUM_JOINTS)
    norm = a_hat / a_hat.sum(axis=0, keepdims=True)
    if partition == "uniform":
        return norm[None].astype(np.float32)
    if partition != "spatial":
        raise ValueError(f"partition must be 'spatial' or 'uniform', got {partition!r}")
    d = hop_distance_to_hips(edges)
    parts = np.zeros((3, NUM_JOINTS, NUM_JOINTS), dtype=np.float64)
    for i in range(NUM_JOINTS):          # receiver
        for j in range(NUM_JOINTS):      # sender (neighbour or self)
            if a_hat[j, i] == 0:
                continue
            k = 0 if d[j] == d[i] else (1 if d[j] < d[i] else 2)
            parts[k, j, i] = norm[j, i]
    assert np.allclose(parts.sum(0), norm)
    return parts.astype(np.float32)


def lr_permutation():
    perm = list(range(NUM_JOINTS))
    for a, b in LR_PAIRS_IDS:
        ia, ib = ID_TO_IDX[a], ID_TO_IDX[b]
        perm[ia], perm[ib] = ib, ia
    return np.array(perm)


def symmetry_check(adjacency):
    """For each partition k: is A_k unchanged by swapping left/right joints (P A Pᵀ == A)?"""
    p = lr_permutation()
    return [bool(np.array_equal(ak[p][:, p], ak)) for ak in adjacency]


# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------

def to_nctv(x):
    """(B, T, V, C) -> (B, C, T, V)."""
    return x.permute(0, 3, 1, 2)


def check_layout(num_coords=3, num_frames=NUM_FRAMES, num_joints=NUM_JOINTS):
    """Every input value encodes its own (b, t, v, c); verify out[b, c, t, v] == x[b, t, v, c]."""
    b = 2
    bi = torch.arange(b).view(-1, 1, 1, 1)
    ti = torch.arange(num_frames).view(1, -1, 1, 1)
    vi = torch.arange(num_joints).view(1, 1, -1, 1)
    ci = torch.arange(num_coords).view(1, 1, 1, -1)
    x = (bi * 1_000_000 + ti * 10_000 + vi * 10 + ci).float()
    out = to_nctv(x)
    assert out.shape == (b, num_coords, num_frames, num_joints), out.shape
    expected = (torch.arange(b).view(-1, 1, 1, 1) * 1_000_000
                + torch.arange(num_frames).view(1, 1, -1, 1) * 10_000
                + torch.arange(num_joints).view(1, 1, 1, -1) * 10
                + torch.arange(num_coords).view(1, -1, 1, 1)).float()
    assert torch.equal(out, expected)
    for bb in range(b):
        for t in range(0, num_frames, 7):
            for v in range(num_joints):
                for c in range(num_coords):
                    assert out[bb, c, t, v] == x[bb, t, v, c]
    return True


_LAYOUT_CHECKED = set()


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

class GraphConv(nn.Module):
    """1x1 conv to K*out channels, then aggregate over neighbours with A[k]."""

    def __init__(self, in_ch, out_ch, k):
        super().__init__()
        self.k, self.out_ch = k, out_ch
        self.conv = nn.Conv2d(in_ch, out_ch * k, kernel_size=1)

    def forward(self, x, a):
        n, _, t, v = x.shape
        x = self.conv(x).view(n, self.k, self.out_ch, t, v)
        return torch.einsum("nkctv,kvw->nctw", x, a).contiguous()


class STGCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k, temporal_kernel, dropout, edge_importance, a_shape):
        super().__init__()
        self.gcn = GraphConv(in_ch, out_ch, k)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.tcn = nn.Conv2d(out_ch, out_ch, (temporal_kernel, 1), padding=(temporal_kernel // 2, 0))
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)
        if in_ch == out_ch:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1), nn.BatchNorm2d(out_ch))
        self.importance = nn.Parameter(torch.ones(a_shape)) if edge_importance else None

    def forward(self, x, a):
        if self.importance is not None:
            a = a * self.importance
        y = self.relu(self.bn1(self.gcn(x, a)))
        y = self.dropout(self.bn2(self.tcn(y)))
        return self.relu(y + self.residual(x))


class STGCN(nn.Module):
    def __init__(self, edges, in_coords=3, channels=(32, 32, 64, 64), temporal_kernel=9,
                 dropout=0.3, partition="spatial", edge_importance=False,
                 num_frames=NUM_FRAMES, num_joints=NUM_JOINTS, num_classes=NUM_CLASSES):
        super().__init__()
        if in_coords not in (2, 3):
            raise ValueError("in_coords must be 2 or 3")
        if temporal_kernel % 2 != 1:
            raise ValueError("temporal_kernel must be odd (keeps sequence length)")
        if not channels:
            raise ValueError("need at least one block")
        if not is_connected(edges):
            raise ValueError("skeleton graph is not connected")
        if in_coords not in _LAYOUT_CHECKED:
            check_layout(in_coords, num_frames, num_joints)
            _LAYOUT_CHECKED.add(in_coords)

        self.in_coords, self.num_frames, self.num_joints = in_coords, num_frames, num_joints
        adjacency = torch.from_numpy(build_adjacency(edges, partition))
        # Not persistent: the adjacency is rebuilt from config["edges"], not from state_dict.
        self.register_buffer("A", adjacency, persistent=False)
        k = adjacency.shape[0]

        self.data_bn = nn.BatchNorm1d(num_joints * in_coords)
        blocks, prev = [], in_coords
        for ch in channels:
            blocks.append(STGCNBlock(prev, ch, k, temporal_kernel, dropout, edge_importance,
                                     tuple(adjacency.shape)))
            prev = ch
        self.blocks = nn.ModuleList(blocks)
        self.classifier = nn.Linear(prev, num_classes)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (self.num_frames, self.num_joints, self.in_coords):
            raise ValueError(f"Expected (B, {self.num_frames}, {self.num_joints}, "
                             f"{self.in_coords}), got {tuple(x.shape)}")
        x = to_nctv(x)                                       # (B, C, T, V)
        n, c, t, v = x.shape
        x = x.permute(0, 3, 1, 2).reshape(n, v * c, t)        # (B, V*C, T)
        x = self.data_bn(x)
        x = x.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()  # back to (B, C, T, V)
        for block in self.blocks:
            x = block(x, self.A)
        return self.classifier(x.mean(dim=(2, 3)))


def build_stgcn(**config):
    """Build from a plain config dict. Sets model.config to the fully resolved
    settings (plain Python types), including the edge list. If config has no
    "edges", they are read from mediapipe; otherwise the given edges are used
    and mediapipe is not imported."""
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown STGCN settings: {sorted(unknown)}")
    cfg = {**DEFAULT_CONFIG, **config}
    edges = mediapipe_edges() if cfg["edges"] is None else validate_edges(cfg["edges"])
    cfg = {
        "in_coords": int(cfg["in_coords"]),
        "channels": [int(c) for c in cfg["channels"]],
        "temporal_kernel": int(cfg["temporal_kernel"]),
        "dropout": float(cfg["dropout"]),
        "partition": str(cfg["partition"]),
        "edge_importance": bool(cfg["edge_importance"]),
        "edges": [[int(a), int(b)] for a, b in edges],
    }
    model = STGCN(**{**cfg, "channels": tuple(cfg["channels"])})
    model.config = cfg
    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------

def print_graph_report():
    edges = mediapipe_edges()
    print(f"== edges ({len(edges)}; array index (MediaPipe ID)):")
    for a, b in edges:
        tag = "  <- added (nose-shoulder)" if a == 0 else ""
        print(f"  {a:2d}-{b:2d}  ({JOINT_IDS[a]:2d}-{JOINT_IDS[b]:2d}){tag}")
    print("connected:", is_connected(edges))
    d = hop_distance_to_hips(edges)
    print("== hop distance d to nearest hip (MediaPipe ID: d):")
    print("  " + ", ".join(f"{JOINT_IDS[i]}:{d[i]}" for i in range(NUM_JOINTS)))
    for strategy in ("spatial", "uniform"):
        adj = build_adjacency(edges, strategy)
        sizes = {name: int((adj[k] > 0).sum()) for k, name in enumerate(PARTITION_NAMES[strategy])}
        colsum = adj.sum(axis=(0, 1))
        print(f"== partition '{strategy}': K={adj.shape[0]}, non-zero entries per partition {sizes}, "
              f"column sums over partitions min/max {colsum.min():.6f}/{colsum.max():.6f}")
        sym = symmetry_check(adj)
        for name, ok in zip(PARTITION_NAMES[strategy], sym):
            print(f"  symmetry (left/right swap) {name:12s}: {'PASS' if ok else 'FAIL'}")
    return edges


def check_checkpoint(path):
    """Rebuild from a saved checkpoint WITHOUT mediapipe, then compare its adjacency
    with a freshly built model that reads mediapipe."""
    from models.train import load_checkpoint

    model, ckpt = load_checkpoint(path, "cpu")
    print(f"reloaded {path}: mediapipe imported during reload: {'mediapipe' in sys.modules}")
    saved_cfg = ckpt["config"]["model_config"]
    fresh_cfg = {k: v for k, v in saved_cfg.items() if k != "edges"}
    fresh = build_stgcn(**fresh_cfg)  # reads mediapipe
    same_edges = fresh.config["edges"] == saved_cfg["edges"]
    same_a = torch.equal(model.A.cpu(), fresh.A.cpu())
    print(f"  saved edges == mediapipe edges: {same_edges}; adjacency {tuple(model.A.shape)} "
          f"identical to freshly built model: {same_a}; 'A' in state_dict: {'A' in ckpt['state_dict']}")
    return same_edges and same_a


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-checkpoint", nargs="*")
    args = parser.parse_args()
    if args.check_checkpoint:
        ok = all([check_checkpoint(p) for p in args.check_checkpoint])
        print("ALL ADJACENCY CHECKS PASSED" if ok else "ADJACENCY CHECK FAILED")
        sys.exit(0 if ok else 1)

    print_graph_report()
    for c in (3, 2):
        print(f"layout check C={c}: {'passed' if check_layout(c) else 'FAILED'}")
    for c in (3, 2):
        for part, imp in (("spatial", False), ("uniform", False), ("spatial", True)):
            m = build_stgcn(in_coords=c, partition=part, edge_importance=imp)
            out = m(torch.randn(4, NUM_FRAMES, NUM_JOINTS, c))
            print(f"STGCN C={c} partition={part:7s} edge_importance={imp!s:5s}: "
                  f"{count_parameters(m):,} parameters, (4, 64, 23, {c}) -> {tuple(out.shape)}")
    print(build_stgcn())
