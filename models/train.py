# B2–B5 – training and tuning – Person B
"""
Model-agnostic training on the train split with model selection on val.
The test split is never loaded here (testing happens once, in B5, in models/evaluate.py).

B5 fixed-epoch mode (--fixed-epochs N --train-participants-file F): trains on an
explicit participant list for exactly N epochs with NO validation set, no early
stopping and no best-epoch selection, and saves the final-epoch weights as
final.pt. Only one Dataset (train role, exactly those participants) and one
DataLoader may be created; this is asserted. A cosine schedule keeps
T_max = --max-epochs (as tuned), not N.

    python -m models.train train --model cnn1d ... --max-epochs 300 --fixed-epochs 38 \
        --train-participants-file runs/b5/train_val_participants.json --run-name cnn1d_seed42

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

import models.dataset as dataset_module
from models.cnn1d import build_cnn1d
from models.dataset import (CLASS_NAMES, DEFAULT_STREAMS, NUM_CLASSES, REPO_ROOT, SPLITS_JSON,
                            TennisStrokeDataset, _make_loaders, get_dataloaders,
                            get_dataloaders_for_participants, validate_streams)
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
def evaluate(model, loader, device, return_outputs=False):
    """Return val loss (plain CE, no smoothing), accuracy, macro-F1.
    With return_outputs=True also return (probabilities, labels) as numpy arrays."""
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    total, n, preds, labels, probs = 0.0, 0, [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += ce(logits, y).item()
        n += len(y)
        preds.append(logits.argmax(1).cpu())
        labels.append(y.cpu())
        if return_outputs:
            probs.append(torch.softmax(logits, dim=1).cpu())
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    metrics = {
        "val_loss": total / n,
        "val_accuracy": float(accuracy_score(labels, preds)),
        "val_macro_f1": float(f1_score(labels, preds, labels=list(range(NUM_CLASSES)),
                                       average="macro", zero_division=0)),
    }
    if return_outputs:
        return metrics, (torch.cat(probs).numpy(), labels)
    return metrics


def load_participants_file(path):
    """JSON {"train": [...], "val": [...], optional "name"}. Refuses test players."""
    spec = json.loads(Path(path).read_text())
    train_ids, val_ids = list(spec["train"]), list(spec["val"])
    test_ids = set(json.loads(SPLITS_JSON.read_text())["test"])
    bad = sorted((set(train_ids) | set(val_ids)) & test_ids)
    assert not bad, f"Test players must never be used in training/validation: {bad}"
    return {"name": spec.get("name", Path(path).stem), "train": train_ids, "val": val_ids}


def stream_settings(args):
    """({} or {"streams": [...]}, number of streams). The key is only recorded when
    the streams differ from the default, so default runs keep their exact config."""
    streams = validate_streams(args.streams)
    return ({} if streams == DEFAULT_STREAMS else {"streams": list(streams)}), len(streams)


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
    if args.fixed_epochs:
        return train_fixed(args)
    if args.train_participants_file:
        raise ValueError("--train-participants-file is only used with --fixed-epochs")
    seed_everything(args.seed)
    device = pick_device(args.device)
    no_aug = bool(args.overfit_batch)
    geometric = args.geometric_aug and not no_aug
    data_cfg = {"use_z": args.use_z, "handedness": args.handedness,
                "mirror_aug_p": 0.0 if no_aug else args.mirror_aug_p,
                "scale_aug": geometric or (args.scale_aug and not no_aug),
                "rotate_aug": geometric or (args.rotate_aug and not no_aug),
                "time_jitter_aug": geometric or (args.time_jitter_aug and not no_aug)}
    stream_cfg, n_streams = stream_settings(args)
    data_cfg.update(stream_cfg)
    model_cfg = {**json.loads(args.model_args), "in_coords": (3 if args.use_z else 2) * n_streams}

    participants = load_participants_file(args.participants_file) if args.participants_file else None
    if participants is None:
        train_loader, val_loader = get_dataloaders(
            batch_size=args.batch_size, seed=args.seed, splits=TRAINING_SPLITS, **data_cfg)
    else:
        train_loader, val_loader = get_dataloaders_for_participants(
            participants["train"], participants["val"], batch_size=args.batch_size,
            seed=args.seed, **data_cfg)
    assert {train_loader.dataset.split, val_loader.dataset.split} == set(TRAINING_SPLITS)
    test_ids = set(json.loads(SPLITS_JSON.read_text())["test"])
    used = set(train_loader.dataset.participant_ids) | set(val_loader.dataset.participant_ids)
    assert not used & test_ids, f"Test players found in training/validation data: {sorted(used & test_ids)}"

    model = build_model(args.model, model_cfg).to(device)
    # Builders may attach their fully resolved settings as model.config
    model_cfg = dict(getattr(model, "config", model_cfg))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    label_smoothing = 0.0 if args.overfit_batch else args.label_smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    # Cosine length is always max_epochs (not the stopping epoch), so a later
    # fixed-epoch run follows exactly the same learning-rate curve.
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs)
                 if args.lr_schedule == "cosine" else None)
    schedule_cfg = ({"type": "cosine", "T_max": args.max_epochs, "eta_min": 0.0, "step": "per_epoch"}
                    if scheduler else {"type": "none"})

    data_info = {**data_cfg, "num_frames": 64, "num_joints": 23}
    if participants is None:
        data_info["splits_used"] = list(TRAINING_SPLITS)
    else:
        data_info["participants"] = {"name": participants["name"],
                                     "train": sorted(participants["train"]),
                                     "val": sorted(participants["val"])}
    config = {
        "format_version": CHECKPOINT_FORMAT,
        "model": args.model,
        "model_config": model_cfg,
        "num_parameters": n_params,
        "data": data_info,
        "training": {"optimizer": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay,
                     "batch_size": args.batch_size, "max_epochs": args.max_epochs,
                     "patience": args.patience, "label_smoothing": label_smoothing,
                     "lr_schedule": schedule_cfg,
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

    history, best, best_state, best_outputs, since_best = [], None, None, None, 0
    for epoch in range(1, args.max_epochs + 1):
        t0 = time.time()
        lr_epoch = optimizer.param_groups[0]["lr"]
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
        if scheduler is not None:
            scheduler.step()
        metrics, outputs = evaluate(model, val_loader, device, return_outputs=True)
        row = {"epoch": epoch, "train_loss": total / n, **metrics,
               "seconds": round(time.time() - t0, 2)}
        if scheduler is not None:
            row["lr"] = lr_epoch
        if not (math.isfinite(row["train_loss"]) and math.isfinite(row["val_loss"])):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {row}")
        improved = is_better(row, best)
        if improved:
            best = dict(row)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_outputs = outputs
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
    probs, labels = best_outputs
    np.savez(out_dir / "val_outputs.npz", probs=probs.astype(np.float32), labels=labels,
             video_paths=np.array(val_loader.dataset.video_paths),
             participant_ids=np.array(val_loader.dataset.participant_ids))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    # history.json is written last: its presence marks a finished run
    (out_dir / "history.json").write_text(json.dumps({"best": best_info, "history": history}, indent=2))
    print(f"best epoch {best_info['epoch']}: val_acc {best_info['val_accuracy']:.4f} "
          f"val_f1 {best_info['val_macro_f1']:.4f} val_loss {best_info['val_loss']:.4f}")
    print(f"saved {out_dir}/best.pt, val_outputs.npz, config.json, history.json")
    return config


# ----------------------------------------------------------------------------
# B5: fixed-epoch training on an explicit participant list, no validation set
# ----------------------------------------------------------------------------

class DataCreationRecorder:
    """Records every TennisStrokeDataset and DataLoader created inside the block."""

    def __enter__(self):
        self.datasets, self.loaders = [], []
        self._ds_init = TennisStrokeDataset.__init__
        self._dl_init = torch.utils.data.DataLoader.__init__
        rec, ds_init, dl_init = self, self._ds_init, self._dl_init

        def ds_wrapper(obj, *a, **k):
            ds_init(obj, *a, **k)
            rec.datasets.append(obj)

        def dl_wrapper(obj, *a, **k):
            dl_init(obj, *a, **k)
            rec.loaders.append(obj)

        TennisStrokeDataset.__init__ = ds_wrapper
        torch.utils.data.DataLoader.__init__ = dl_wrapper
        return self

    def __exit__(self, *exc):
        TennisStrokeDataset.__init__ = self._ds_init
        torch.utils.data.DataLoader.__init__ = self._dl_init
        return False

    def assert_only_train(self, participants):
        """Exactly one Dataset (train role, exactly these participants) and one DataLoader."""
        assert len(self.datasets) == 1, (
            f"Fixed-epoch mode must create exactly one Dataset, got {len(self.datasets)}: "
            f"{[d.split for d in self.datasets]}")
        ds = self.datasets[0]
        assert ds.split == "train", f"Fixed-epoch mode created a {ds.split!r} Dataset"
        assert set(ds.participant_ids) == set(participants), (
            "Training Dataset participants differ from the participant list")
        assert len(self.loaders) == 1 and self.loaders[0].dataset is ds, (
            f"Fixed-epoch mode must create exactly one DataLoader (on the train Dataset), "
            f"got {len(self.loaders)}")


def load_train_participants_file(path):
    """JSON {"train": [...], optional "name"}. No "val" key allowed; refuses test players."""
    spec = json.loads(Path(path).read_text())
    if "val" in spec or "test" in spec:
        raise ValueError("Fixed-epoch mode trains without a validation/test set; "
                         "the participants file may only contain 'train'")
    train_ids = list(spec["train"])
    assert len(train_ids) == len(set(train_ids)), "Duplicate participants in the training list"
    test_ids = set(json.loads(SPLITS_JSON.read_text())["test"])
    bad = sorted(set(train_ids) & test_ids)
    assert not bad, f"Test players must never be used in training: {bad}"
    return {"name": spec.get("name", Path(path).stem), "train": train_ids}


def train_fixed(args):
    """Train for exactly args.fixed_epochs epochs on an explicit participant list.
    No validation or test data is created; the final-epoch weights are saved."""
    if args.overfit_batch:
        raise ValueError("--overfit-batch cannot be combined with --fixed-epochs")
    if args.participants_file:
        raise ValueError("Use --train-participants-file (train list only) with --fixed-epochs")
    if not args.train_participants_file:
        raise ValueError("--fixed-epochs needs --train-participants-file")
    if not 1 <= args.fixed_epochs <= args.max_epochs:
        raise ValueError(f"--fixed-epochs must be in [1, --max-epochs={args.max_epochs}]")
    participants = load_train_participants_file(args.train_participants_file)

    seed_everything(args.seed)
    device = pick_device(args.device)
    geometric = args.geometric_aug
    data_cfg = {"use_z": args.use_z, "handedness": args.handedness,
                "mirror_aug_p": args.mirror_aug_p,
                "scale_aug": geometric or args.scale_aug,
                "rotate_aug": geometric or args.rotate_aug,
                "time_jitter_aug": geometric or args.time_jitter_aug}
    stream_cfg, n_streams = stream_settings(args)
    data_cfg.update(stream_cfg)
    model_cfg = {**json.loads(args.model_args), "in_coords": (3 if args.use_z else 2) * n_streams}

    with DataCreationRecorder() as recorder:
        # Same construction as build_participant_datasets() / _make_loaders() for the
        # train role, without building a validation Dataset.
        train_ds = dataset_module.TennisStrokeDataset(
            "train", args.use_z, args.handedness, args.mirror_aug_p, aug_seed=args.seed,
            scale_aug=data_cfg["scale_aug"], rotate_aug=data_cfg["rotate_aug"],
            time_jitter_aug=data_cfg["time_jitter_aug"], participants=participants["train"],
            **stream_cfg)
        (train_loader,) = _make_loaders([train_ds], args.batch_size, args.seed, 0)
        recorder.assert_only_train(participants["train"])
        test_ids = set(json.loads(SPLITS_JSON.read_text())["test"])
        assert not set(train_ds.participant_ids) & test_ids, "Test players in the training data"

        model = build_model(args.model, model_cfg).to(device)
        model_cfg = dict(getattr(model, "config", model_cfg))
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        # Cosine length stays max_epochs (as tuned in B4), not the fixed epoch count.
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs)
                     if args.lr_schedule == "cosine" else None)
        schedule_cfg = ({"type": "cosine", "T_max": args.max_epochs, "eta_min": 0.0, "step": "per_epoch"}
                        if scheduler else {"type": "none"})

        config = {
            "format_version": CHECKPOINT_FORMAT,
            "model": args.model,
            "model_config": model_cfg,
            "num_parameters": n_params,
            "data": {**data_cfg, "num_frames": 64, "num_joints": 23,
                     "participants": {"name": participants["name"],
                                      "train": sorted(participants["train"]), "val": []},
                     "num_train_clips": len(train_ds)},
            "training": {"optimizer": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay,
                         "batch_size": args.batch_size, "max_epochs": args.max_epochs,
                         "fixed_epochs": args.fixed_epochs, "patience": None,
                         "label_smoothing": args.label_smoothing, "lr_schedule": schedule_cfg,
                         "selection": "final epoch (fixed epoch count, no validation set)",
                         "overfit_batch": 0},
            "seed": args.seed,
            "device": str(device),
            "class_names": list(CLASS_NAMES),
            "torch_version": str(torch.__version__),
            **git_info(),
        }
        out_dir = Path(args.out_dir) / args.run_name
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"run {args.run_name}: model={args.model} params={n_params:,} device={device} "
              f"train={len(train_ds)} clips / {len(set(train_ds.participant_ids))} players, "
              f"NO validation set, {args.fixed_epochs} fixed epochs")
        print("config:", json.dumps({k: config[k] for k in ("model_config", "data", "training", "seed")}))

        history = []
        t_start = time.time()
        for epoch in range(1, args.fixed_epochs + 1):
            t0 = time.time()
            lr_epoch = optimizer.param_groups[0]["lr"]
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
            if scheduler is not None:
                scheduler.step()
            row = {"epoch": epoch, "train_loss": total / n, "lr": lr_epoch,
                   "seconds": round(time.time() - t0, 2)}
            if not math.isfinite(row["train_loss"]):
                raise FloatingPointError(f"Non-finite train loss at epoch {epoch}: {row}")
            history.append(row)
            print(f"epoch {epoch:3d} train_loss {row['train_loss']:.4f} lr {lr_epoch:.3g}", flush=True)
        # Nothing else (no val/test Dataset or DataLoader) was created during training.
        recorder.assert_only_train(participants["train"])

    final_info = {"epoch": len(history), "train_loss": history[-1]["train_loss"],
                  "train_seconds": round(time.time() - t_start, 1)}
    config["final"] = final_info
    config["epochs_run"] = len(history)
    assert_plain(config)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"config": config, "state_dict": state}, out_dir / "final.pt")
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    # history.json is written last: its presence marks a finished run
    (out_dir / "history.json").write_text(json.dumps({"final": final_info, "history": history}, indent=2))
    print(f"final epoch {final_info['epoch']}: train_loss {final_info['train_loss']:.4f}, "
          f"training time {final_info['train_seconds']:.1f}s")
    print(f"saved {out_dir}/final.pt, config.json, history.json")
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
    parts = cfg["data"].get("participants")
    if parts is None:
        (val_loader,) = get_dataloaders(batch_size=cfg["training"]["batch_size"], seed=cfg["seed"],
                                        splits=("val",), use_z=cfg["data"]["use_z"],
                                        handedness=cfg["data"]["handedness"],
                                        streams=cfg["data"].get("streams", DEFAULT_STREAMS))
    else:
        _, val_loader = get_dataloaders_for_participants(
            parts["train"], parts["val"], batch_size=cfg["training"]["batch_size"],
            seed=cfg["seed"], use_z=cfg["data"]["use_z"], handedness=cfg["data"]["handedness"],
            streams=cfg["data"].get("streams", DEFAULT_STREAMS))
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
    t.add_argument("--scale-aug", action="store_true", help="train-only random scale ±10%%")
    t.add_argument("--rotate-aug", action="store_true", help="train-only x-y rotation ±10 deg")
    t.add_argument("--time-jitter-aug", action="store_true",
                   help="train-only temporal crop up to 10%% in total, resampled to 64")
    t.add_argument("--geometric-aug", action="store_true",
                   help="shortcut: scale + rotate + time jitter")
    t.add_argument("--streams", nargs="+", default=list(DEFAULT_STREAMS),
                   choices=["joint", "bone", "motion"],
                   help="input streams stacked on the channel axis, in the order joint bone motion "
                        "(default: joint only = unchanged behaviour)")
    t.add_argument("--lr-schedule", choices=["none", "cosine"], default="none",
                   help="cosine length is always --max-epochs")
    t.add_argument("--participants-file",
                   help="JSON with explicit 'train' and 'val' participant lists (CV folds)")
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
    t.add_argument("--fixed-epochs", type=int, default=0,
                   help="B5: train exactly N epochs with no validation set; saves final.pt")
    t.add_argument("--train-participants-file",
                   help="B5: JSON with a 'train' participant list only (used with --fixed-epochs)")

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
