# B2–B4 – training and tuning – Person B
"""
Model-agnostic training on the train split with model selection on val.
The test split is never loaded here (testing happens once, in B5).

Model contract: input (B, 64, 23, C) float32 -> output (B, 12) logits.
Add a model by adding one entry to MODEL_REGISTRY: name -> builder(**config).

    python -m models.train train --model cnn1d --seed 42 --run-name cnn1d_s42
    python -m models.train train --model cnn1d --overfit-batch 32 --run-name overfit
    python -m models.train summarize runs/b2/cnn1d_s42 runs/b2/cnn1d_s43
    python -m models.train verify runs/b2/cnn1d_s42

Outputs in <out-dir>/<run-name>/: best.pt (weights + full config, plain
Python types only), config.json, history.json.
"""

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from models.cnn1d import build_cnn1d
from models.dataset import CLASS_NAMES, NUM_CLASSES, REPO_ROOT, get_dataloaders
from models.stgcn import build_stgcn

MODEL_REGISTRY = {
    "cnn1d": build_cnn1d,
    "stgcn": build_stgcn,
}

# B2-B4 only ever touch these splits. Test is reserved for B5.
TRAINING_SPLITS = ("train", "val")
CHECKPOINT_FORMAT = 1


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device(name="auto"):
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def git_info():
    def run(*cmd):
        return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    try:
        commit = run("git", "rev-parse", "HEAD") or None
        dirty = bool(run("git", "status", "--porcelain", "--untracked-files=no"))
    except OSError:
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty": dirty}


def assert_plain(obj, path="config"):
    """Raise if obj contains anything but str/int/float/bool/None/list/dict."""
    if obj is None or type(obj) in (str, int, float, bool):
        return
    if type(obj) is list:
        for i, v in enumerate(obj):
            assert_plain(v, f"{path}[{i}]")
        return
    if type(obj) is dict:
        for k, v in obj.items():
            if type(k) is not str:
                raise TypeError(f"{path}: non-str key {k!r}")
            assert_plain(v, f"{path}.{k}")
        return
    raise TypeError(f"{path}: non-plain type {type(obj).__name__}")


def is_better(cand, best):
    """Higher val macro-F1; tie -> lower val loss; tie -> keep the earlier epoch."""
    if best is None:
        return True
    if cand["val_macro_f1"] != best["val_macro_f1"]:
        return cand["val_macro_f1"] > best["val_macro_f1"]
    return cand["val_loss"] < best["val_loss"]


def disable_dropout(model):
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            m.p = 0.0


@torch.no_grad()
def evaluate(model, loader, device):
    """Return val loss (plain CE, no smoothing), accuracy, macro-F1."""
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    total, n, preds, labels = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += ce(logits, y).item()
        n += len(y)
        preds.append(logits.argmax(1).cpu())
        labels.append(y.cpu())
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    return {
        "val_loss": total / n,
        "val_accuracy": float(accuracy_score(labels, preds)),
        "val_macro_f1": float(f1_score(labels, preds, labels=list(range(NUM_CLASSES)),
                                       average="macro", zero_division=0)),
    }


def build_model(model_name, model_config):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {model_name!r}; registry: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[model_name](**model_config)


def load_checkpoint(path, device="cpu"):
    """Rebuild a model from best.pt. Returns (model, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device)  # default settings (weights_only=True)
    cfg = ckpt["config"]
    if cfg["class_names"] != list(CLASS_NAMES):
        raise ValueError("Checkpoint class order differs from models.dataset.CLASS_NAMES")
    model = build_model(cfg["model"], cfg["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def train(args):
    seed_everything(args.seed)
    device = pick_device(args.device)
    data_cfg = {"use_z": args.use_z, "handedness": args.handedness,
                "mirror_aug_p": 0.0 if args.overfit_batch else args.mirror_aug_p}
    model_cfg = {**json.loads(args.model_args), "in_coords": 3 if args.use_z else 2}

    train_loader, val_loader = get_dataloaders(
        batch_size=args.batch_size, seed=args.seed, splits=TRAINING_SPLITS, **data_cfg)
    assert {train_loader.dataset.split, val_loader.dataset.split} == set(TRAINING_SPLITS)

    model = build_model(args.model, model_cfg).to(device)
    # Builders may attach their fully resolved settings as model.config
    model_cfg = dict(getattr(model, "config", model_cfg))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    label_smoothing = 0.0 if args.overfit_batch else args.label_smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    config = {
        "format_version": CHECKPOINT_FORMAT,
        "model": args.model,
        "model_config": model_cfg,
        "num_parameters": n_params,
        "data": {**data_cfg, "num_frames": 64, "num_joints": 23,
                 "splits_used": list(TRAINING_SPLITS)},
        "training": {"optimizer": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay,
                     "batch_size": args.batch_size, "max_epochs": args.max_epochs,
                     "patience": args.patience, "label_smoothing": label_smoothing,
                     "selection": "max val_macro_f1; tie: min val_loss; tie: earlier epoch",
                     "overfit_batch": args.overfit_batch},
        "seed": args.seed,
        "device": str(device),
        "class_names": list(CLASS_NAMES),
        "torch_version": str(torch.__version__),
        **git_info(),
    }
    out_dir = Path(args.out_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {args.run_name}: model={args.model} params={n_params:,} device={device} "
          f"train={len(train_loader.dataset)} val={len(val_loader.dataset)}")
    print("config:", json.dumps({k: config[k] for k in ("model_config", "data", "training", "seed")}))

    if args.overfit_batch:
        return overfit(model, train_loader, optimizer, criterion, device, args, config, out_dir)

    history, best, best_state, since_best = [], None, None, 0
    for epoch in range(1, args.max_epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
        row = {"epoch": epoch, "train_loss": total / n, **evaluate(model, val_loader, device),
               "seconds": round(time.time() - t0, 2)}
        if not math.isfinite(row["train_loss"]):
            raise FloatingPointError(f"Non-finite train loss at epoch {epoch}")
        improved = is_better(row, best)
        if improved:
            best = dict(row)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            since_best = 0
        else:
            since_best += 1
        row["is_best"] = improved
        history.append(row)
        print(f"epoch {epoch:3d} train_loss {row['train_loss']:.4f} val_loss {row['val_loss']:.4f} "
              f"val_acc {row['val_accuracy']:.4f} val_f1 {row['val_macro_f1']:.4f}"
              f"{'  *' if improved else ''}", flush=True)
        if since_best >= args.patience:
            print(f"early stop: no improvement for {args.patience} epochs")
            break

    best_info = {k: best[k] for k in ("epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1")}
    config["best"] = best_info
    config["epochs_run"] = len(history)
    config["stopped_early"] = len(history) < args.max_epochs
    assert_plain(config)
    torch.save({"config": config, "state_dict": best_state}, out_dir / "best.pt")
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "history.json").write_text(json.dumps({"best": best_info, "history": history}, indent=2))
    print(f"best epoch {best_info['epoch']}: val_acc {best_info['val_accuracy']:.4f} "
          f"val_f1 {best_info['val_macro_f1']:.4f} val_loss {best_info['val_loss']:.4f}")
    print(f"saved {out_dir}/best.pt, config.json, history.json")
    return config


def overfit(model, train_loader, optimizer, criterion, device, args, config, out_dir):
    """Sanity check: fit one fixed batch, no dropout / augmentation / smoothing."""
    disable_dropout(model)
    gen = torch.Generator().manual_seed(args.seed)
    idx = torch.randperm(len(train_loader.dataset), generator=gen)[:args.overfit_batch]
    xs, ys = zip(*(train_loader.dataset[int(i)] for i in idx))
    x, y = torch.stack(xs).to(device), torch.stack(ys).to(device)
    print(f"overfit: batch of {len(y)} train clips, {len(torch.unique(y))} classes, "
          f"{args.overfit_steps} steps, dropout disabled")
    history = []
    for step in range(1, args.overfit_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        history.append({"step": step, "loss": loss.item()})
        if step in (1, 10, 25, 50) or step % 50 == 0:
            print(f"step {step:4d} loss {loss.item():.6f}")
    model.eval()
    with torch.no_grad():
        logits = model(x)
        eval_loss = nn.functional.cross_entropy(logits, y).item()
        acc = (logits.argmax(1) == y).float().mean().item()
    print(f"final train-mode loss {history[-1]['loss']:.6f}; eval-mode loss {eval_loss:.6f}, "
          f"accuracy {acc:.4f} on the batch")
    config["overfit_result"] = {"final_loss": history[-1]["loss"], "eval_loss": eval_loss, "eval_accuracy": acc}
    assert_plain(config)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "history.json").write_text(json.dumps({"history": history}, indent=2))
    return config


# ----------------------------------------------------------------------------
# Summaries and checkpoint verification
# ----------------------------------------------------------------------------

def summarize(run_dirs):
    rows = []
    for d in run_dirs:
        h = json.loads((Path(d) / "history.json").read_text())
        c = json.loads((Path(d) / "config.json").read_text())
        b = h["best"]
        rows.append((Path(d).name, c["seed"], b["epoch"], c["epochs_run"], b["val_accuracy"], b["val_macro_f1"]))
        print(f"{rows[-1][0]:28s} seed {c['seed']:3d}  best epoch {b['epoch']:3d} / {c['epochs_run']:3d} run  "
              f"val_acc {b['val_accuracy']:.4f}  val_macro_f1 {b['val_macro_f1']:.4f}")
    acc = np.array([r[4] for r in rows])
    f1 = np.array([r[5] for r in rows])
    ep = np.array([r[2] for r in rows])
    sd = (lambda a: a.std(ddof=1)) if len(rows) > 1 else (lambda a: float("nan"))
    print(f"{'mean ± sample std':28s} (n={len(rows)})        best epoch {ep.mean():.1f} ± {sd(ep):.1f}  "
          f"val_acc {acc.mean():.4f} ± {sd(acc):.4f}  val_macro_f1 {f1.mean():.4f} ± {sd(f1):.4f}")


def verify(run_dir, device="auto"):
    """Reload best.pt with default torch.load, rebuild, recompute val metrics."""
    run_dir = Path(run_dir)
    device = pick_device(device)
    model, ckpt = load_checkpoint(run_dir / "best.pt", device)
    cfg = ckpt["config"]
    assert_plain(cfg)
    (val_loader,) = get_dataloaders(batch_size=cfg["training"]["batch_size"], seed=cfg["seed"],
                                    splits=("val",), use_z=cfg["data"]["use_z"],
                                    handedness=cfg["data"]["handedness"])
    m = evaluate(model, val_loader, device)
    saved = cfg["best"]
    same = m["val_macro_f1"] == saved["val_macro_f1"] and m["val_accuracy"] == saved["val_accuracy"]
    print(f"{run_dir.name}: reloaded {cfg['model']} (epoch {saved['epoch']}, commit "
          f"{(cfg['git_commit'] or '?')[:7]}, dirty={cfg['git_dirty']}) on {device}: "
          f"val_f1 {m['val_macro_f1']:.6f} (saved {saved['val_macro_f1']:.6f}), "
          f"val_acc {m['val_accuracy']:.6f} (saved {saved['val_accuracy']:.6f}), "
          f"val_loss diff {abs(m['val_loss'] - saved['val_loss']):.2e} -> "
          f"{'MATCH' if same else 'MISMATCH'}")
    return same


def main():
    parser = argparse.ArgumentParser(description="Train / summarize / verify stroke classifiers")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train")
    t.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY))
    t.add_argument("--model-args", default="{}", help="JSON dict of model settings")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--use-z", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--handedness", choices=["none", "per_clip"], default="none")
    t.add_argument("--mirror-aug-p", type=float, default=0.0)
    t.add_argument("--label-smoothing", type=float, default=0.0)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--weight-decay", type=float, default=1e-2)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--max-epochs", type=int, default=200)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--device", default="auto")
    t.add_argument("--out-dir", default="runs/b2")
    t.add_argument("--run-name", required=True)
    t.add_argument("--overfit-batch", type=int, default=0,
                   help="sanity check: fit this many train clips only")
    t.add_argument("--overfit-steps", type=int, default=300)

    s = sub.add_parser("summarize")
    s.add_argument("run_dirs", nargs="+")

    v = sub.add_parser("verify")
    v.add_argument("run_dirs", nargs="+")
    v.add_argument("--device", default="auto")

    args = parser.parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "summarize":
        summarize(args.run_dirs)
    else:
        ok = all([verify(d, args.device) for d in args.run_dirs])
        print("ALL MATCH" if ok else "SOME MISMATCH")


if __name__ == "__main__":
    main()
