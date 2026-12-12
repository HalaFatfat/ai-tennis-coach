"""Development-only subdivision, window metrics, calibration and CNN fitting."""

import json
import math
import random
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from demo.annotation_session import Recording
from detector.dataset import Dataset, DatasetEntry, input_checksums
from detector.make_windows import WindowConfig, load_window_bundle
from detector.split_dataset import SCHEMA_VERSION, components, read_split_artifacts, validate_assignments
from detector.window_pipeline import ALGORITHM, SCHEMA, check_artifact


def load_development(root, version, run):
    """Validate published artifacts without opening any source videos or held-out D1 sessions."""
    base = root / 'datasets' / version
    d2, assignments = read_split_artifacts(base / 'splits')
    if d2['dataset_version'] != version or d2['schema_version'] != SCHEMA_VERSION:
        raise ValueError('D2 dataset version or schema mismatch')
    entries = [DatasetEntry(Recording(**row['recording']), None, None, row['reasons'])
               for row in d2['inputs'].values() if 'recording' in row]
    snapshot = Dataset(version, entries, d2['inputs'])
    validate_assignments(snapshot, assignments, d2['dataset_fingerprint'])
    development = {row['recording_id']: row for row in assignments if row['split'] == 'development'}
    grouped = [[set(entry.recording.recording_id for entry in group),
                set(entry.recording.player_id.casefold() for entry in group)] for group in components(snapshot)]
    groups = [(names, players) for names, players in grouped if names <= development.keys()]
    folder = base / 'windows' / run
    inputs = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))['inputs']
    digest = check_artifact(folder, inputs, {'windows.npz', 'windows.csv', 'quality.json'})
    if (inputs['schema'] != SCHEMA or inputs['algorithm'] != ALGORITHM or inputs['dataset_version'] != version
            or inputs['split_fingerprint'] != d2['split_fingerprint']):
        raise ValueError('D3 artifacts are incompatible with the current D2 split')
    if set(inputs['sources']) != development.keys() or set(inputs['annotations']) != development.keys():
        raise ValueError('D3 provenance must cover only development recordings')
    for name in development:
        evidence_folder = base / 'annotations' / name
        evidence = d2['inputs'][name]
        source = evidence['recording']
        if (inputs['annotations'][name] != evidence['checksums']
                or input_checksums(evidence_folder) != evidence['checksums']
                or inputs['sources'][name] != {'sha256': source['sha256'], 'timeline': source['timeline_sha256']}):
            raise ValueError(f'D3 provenance differs from D2 for {name}')
    tensors, rows = load_window_bundle(folder)
    fps = inputs['preprocessing']['fps']
    grid = WindowConfig(**inputs['window']).grid(fps)
    if (any(inputs[key] != value for key, value in grid.items())
            or tensors['landmarks'].shape[1] != grid['window_samples']
            or not np.allclose(np.diff(tensors['timestamps'], axis=1), 1 / fps, rtol=0, atol=1e-8)):
        raise ValueError('D3 tensor FPS or window geometry disagrees with its manifest')
    for i, row in enumerate(rows):
        entry = development.get(row['recording_id'])
        if (entry is None or row['split_fingerprint'] != d2['split_fingerprint']
                or any(row[key] != entry[key] for key in ('dataset_version', 'player_id', 'source_group_id'))):
            raise ValueError('D3 window does not belong to the verified development split')
        first, end = int(row['resampled_start']), int(row['resampled_end'])
        if (first < 0 or first % grid['stride_samples'] or end - first != grid['window_samples']
                or not math.isclose(float(row['start_time_s']), tensors['timestamps'][i, 0], rel_tol=0, abs_tol=1e-8)
                or not math.isclose(float(row['end_time_s']) - float(row['start_time_s']),
                                     grid['effective_duration'], rel_tol=0, abs_tol=1e-8)):
            raise ValueError('D3 window metadata has incompatible duration or stride')
    return tensors, rows, groups, dict(dataset_version=version, split_fingerprint=d2['split_fingerprint'],
                                       window_fingerprint=digest, pose_model_sha256=inputs['pose_model_sha256'],
                                       preprocessing=inputs['preprocessing'], window=inputs['window'])


def development_folds(groups, *, seed=42, fraction=1 / 3, validation_players=(), folds=1):
    """Return recording sets for deterministic holdout or grouped CV."""
    if len(groups) < 2:
        raise ValueError('Development needs at least two independent player/source groups')
    groups = sorted(groups, key=lambda group: sorted(group[0]))
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    groups = [groups[i] for i in order]
    if type(folds) is not int or folds < 1 or folds > len(groups):
        raise ValueError('Fold count must lie between 1 and the number of development groups')
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError('Validation fraction must lie in (0, 1)')
    requested = {player.strip().casefold() for player in validation_players}
    if validation_players:
        if folds != 1 or len(requested) != len(validation_players):
            raise ValueError('Explicit validation requires unique players and one fold')
        selected = {i for i, (_, players) in enumerate(groups) if requested & players}
        covered = set().union(*(groups[i][1] for i in selected))
        if covered != requested:
            raise ValueError(f'Validation players must be eligible complete groups: linked={sorted(covered - requested)}, '
                             f'missing={sorted(requested - covered)}')
        selections = [selected]
    elif folds > 1:
        buckets = [set() for _ in range(folds)]
        weights = [0] * folds
        for i in sorted(range(len(groups)), key=lambda index: -len(groups[index][1])):
            target = min(range(folds), key=lambda index: (weights[index], index))
            buckets[target].add(i)
            weights[target] += len(groups[i][1])
        selections = buckets
    else:
        # Choose the seeded prefix nearest the requested player fraction.
        target = sum(len(players) for _, players in groups) * fraction
        sizes = np.cumsum([len(players) for _, players in groups])[:-1]
        selections = [set(range(int(np.argmin(np.abs(sizes - target))) + 1))]
    if any(not part or len(part) == len(groups) for part in selections):
        raise ValueError('Development training and validation must both be nonempty')
    return [(set().union(*(names for i, (names, _) in enumerate(groups) if i not in part)),
             set().union(*(names for i, (names, _) in enumerate(groups) if i in part))) for part in selections]


def fold_indices(rows, recordings):
    return np.flatnonzero([row['recording_id'] in recordings for row in rows])


def class_counts(labels):
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError('Labels must be a one-dimensional binary array')
    return dict(negative=int((labels == 0).sum()), positive=int((labels == 1).sum()))


def require_classes(labels, role):
    counts = class_counts(labels)
    if not all(counts.values()):
        raise ValueError(f'{role} windows require both binary classes, got {counts}')
    return counts


def class_weight(training_labels):
    counts = require_classes(training_labels, 'Training')
    return counts['negative'] / counts['positive']


def window_metrics(labels, scores, threshold):
    require_classes(labels, 'Validation')
    if scores.shape != labels.shape or not np.isfinite(scores).all() or not math.isfinite(threshold):
        raise ValueError('Validation scores and threshold must be finite and aligned')
    positive = labels == 1
    predicted = scores >= threshold
    tp, fp = int((positive & predicted).sum()), int((~positive & predicted).sum())
    fn, tn = int((positive & ~predicted).sum()), int((~positive & ~predicted).sum())
    recall = tp / (tp + fn)
    return dict(precision=tp / (tp + fp) if tp + fp else 0.0, recall=recall,
                f1=2 * tp / (2 * tp + fp + fn), balanced_accuracy=(recall + tn / (tn + fp)) / 2,
                confusion_matrix=[[tn, fp], [fn, tp]], average_precision=float(average_precision_score(labels, scores)))


def select_threshold(labels, scores, objective='f1', candidates=None):
    """Optimize a predeclared window objective on development validation only."""
    require_classes(labels, 'Validation')
    if objective not in ('f1', 'balanced_accuracy') or scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError('Invalid calibration scores or objective')
    candidates = np.unique(scores if candidates is None else candidates)
    if not len(candidates) or not np.isfinite(candidates).all() or (candidates < 0).any():
        raise ValueError('Threshold candidates must be finite and nonnegative')
    order = np.argsort(scores, kind='stable')
    points = np.searchsorted(scores[order], candidates, side='left')
    positive = int(labels.sum())
    negative = len(labels) - positive
    positives_below = np.r_[0, np.cumsum(labels[order], dtype=np.int64)][points]
    tp = positive - positives_below
    tn = points - positives_below
    objective_values = (2 * tp / (positive + len(labels) - points) if objective == 'f1'
                        else (tp / positive + tn / negative) / 2)
    best = candidates[np.flatnonzero(objective_values == objective_values.max())[-1]]
    return float(best), window_metrics(labels, scores, float(best))


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    batch_size: int = 32
    learning_rate: float = 0.001
    epochs: int = 30
    patience: int = 5
    optimizer: str = 'adamw'
    weight_decay: float = 0.0001
    weighted_loss: bool = False

    def __post_init__(self):
        if (any(type(value) is not int or value < 1 for value in (self.batch_size, self.epochs, self.patience))
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not math.isfinite(self.weight_decay) or self.weight_decay < 0
                or self.optimizer not in ('adamw', 'sgd')):
            raise ValueError('Invalid training configuration')


def fit_cnn(model, data, train, validation, config=TrainingConfig(), device='cpu'):
    labels = data['labels']
    selections = (train,) if validation is None else (train, validation)
    for selection in selections:
        if (selection.ndim != 1 or selection.dtype.kind not in 'iu'
                or (selection < 0).any() or (selection >= len(labels)).any()
                or len(np.unique(selection)) != len(selection)):
            raise ValueError('Development indices must be unique integers within the window bundle')
    require_classes(labels[train], 'Training')
    if validation is None:
        if len(train) != len(labels):
            raise ValueError('Fixed refit requires every development window')
    else:
        if np.intersect1d(train, validation).size:
            raise ValueError('Training and validation indices overlap')
        require_classes(labels[validation], 'Validation')
    torch.manual_seed(config.seed)
    rng = torch.Generator().manual_seed(config.seed)
    model.to(device)
    optimizer_cls = torch.optim.AdamW if config.optimizer == 'adamw' else torch.optim.SGD
    optimizer = optimizer_cls(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    weight = class_weight(labels[train]) if config.weighted_loss else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=None if weight is None else torch.tensor(weight, device=device))
    val_criterion = nn.BCEWithLogitsLoss()

    def loader(indices, shuffle):
        fields = ('landmarks', 'valid', 'timestamps', 'labels')
        arrays = tuple(torch.as_tensor(data[key][indices]) for key in fields)
        return DataLoader(TensorDataset(*arrays), batch_size=config.batch_size, shuffle=shuffle,
                          generator=rng if shuffle else None)

    def epoch(batches, training):
        model.train(training)
        total, seen = 0.0, 0
        with torch.set_grad_enabled(training):
            for poses, valid, pts, targets in batches:
                logits = model(poses.to(device), valid.to(device), pts.to(device))
                loss = (criterion if training else val_criterion)(logits, targets.to(device=device, dtype=torch.float32))
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite binary detector loss')
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                total += float(loss.detach()) * len(targets)
                seen += len(targets)
        return total / seen

    train_batches = loader(train, True)
    val_batches = None if validation is None else loader(validation, False)
    best, best_state, best_epoch = math.inf, None, 0
    history = []
    for step in range(1, config.epochs + 1):
        train_loss = epoch(train_batches, True)
        if val_batches is None:
            history.append(dict(epoch=step, train_loss=train_loss))
            continue
        val_loss = epoch(val_batches, False)
        history.append(dict(epoch=step, train_loss=train_loss, validation_loss=val_loss))
        if val_loss < best:
            best, best_state, best_epoch = val_loss, deepcopy(model.state_dict()), step
        elif step - best_epoch >= config.patience:
            break
    model.eval()
    if val_batches is None:
        return dict(history=history, checkpoint_epoch=config.epochs, checkpoint_selection='fixed_final_epoch',
                    validation_metrics=None, optimizer_updates=len(train_batches) * config.epochs,
                    positive_weight=weight, parameter_count=model.parameter_count)
    model.load_state_dict(best_state)
    return dict(history=history, best_epoch=best_epoch, positive_weight=weight, parameter_count=model.parameter_count)
