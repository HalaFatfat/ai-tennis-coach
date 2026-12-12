"""D4 CLI and immutable detector artifacts. Training commands are for approved data."""

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sklearn
import torch

from demo.annotation_session import Interval, identifier, probe_video, source_sha256
from detector.cnn_detector import CNNConfig, CNNDetector
from detector.continuous import PreprocessConfig, extract_continuous, preprocess_continuous
from detector.dataset import fingerprint
from detector.detector_training import (
    TrainingConfig, class_counts, development_folds, fit_cnn, fold_indices, load_development,
    require_classes, select_threshold, window_metrics,
)
from detector.inference import PostprocessConfig, infer_continuous
from detector.make_windows import WindowConfig
from detector.motion_baseline import MotionConfig, MotionDetector
from detector.split_dataset import read_split_artifacts
from detector.window_pipeline import check_artifact, read_npz


SCHEMA = 2
ALGORITHM = 'binary-detector-v1'
FEATURE_CONTRACT = 'd3-a8-aspect-a3-hip-torso-23xyz-v1'


def check_compatibility(manifest, *, preprocessing, window, pose_model_sha256):
    expected = dict(preprocessing=asdict(preprocessing), window=asdict(window), pose_model_sha256=pose_model_sha256)
    if any(manifest['provenance'][key] != value for key, value in expected.items()):
        raise ValueError('Incompatible preprocessing, window configuration, or pose model checksum')


def validate_contract(provenance, postprocess, detector_type):
    pre = read_configuration(PreprocessConfig, provenance['preprocessing'])
    window = read_configuration(WindowConfig, provenance['window'])
    if window.grid(pre.fps)['window_samples'] < 2:
        raise ValueError('Checkpoint windows require at least two processing samples')
    if detector_type == 'cnn' and postprocess.threshold > 1:
        raise ValueError('CNN thresholds must be probabilities in [0, 1]')
    for key in ('split_fingerprint', 'window_fingerprint', 'pose_model_sha256'):
        value = provenance[key]
        if not isinstance(value, str) or len(value) != 64 or set(value) - set('0123456789abcdef'):
            raise ValueError(f'Invalid {key} in detector provenance')
    identifier(provenance['dataset_version'], 'Dataset version')


def read_configuration(cls, values):
    if not isinstance(values, dict) or set(values) != {field.name for field in fields(cls)}:
        raise ValueError(f'Missing or unexpected {cls.__name__} settings')
    return cls(**values)


def validate_calibration(calibration, post, approval):
    if isinstance(calibration, dict) and calibration.get('scope') == 'inherited_from_parent':
        keys = {'scope', 'threshold', 'source_training_fingerprint', 'source_approved_fingerprint',
                'inherited_postprocess'}
        if set(calibration) != keys or any(
            not isinstance(calibration[key], str) or len(calibration[key]) != 64
            or set(calibration[key]) - set('0123456789abcdef')
            for key in ('source_training_fingerprint', 'source_approved_fingerprint')
        ):
            raise ValueError('Invalid inherited calibration provenance')
        window_threshold = PostprocessConfig(calibration['threshold']).threshold
        inherited = read_configuration(PostprocessConfig, calibration['inherited_postprocess'])
        if approval is None:
            if post != PostprocessConfig(window_threshold):
                raise ValueError('Refit initialization settings differ from the inherited window threshold')
        elif (post != inherited or approval.get('basis') != 'inherited_development_temporal'
              or approval.get('scope') != 'inherited_development_validation'
              or approval.get('source_approved_fingerprint') != calibration['source_approved_fingerprint']
              or not isinstance(approval.get('parent_fingerprint'), str)
              or len(approval['parent_fingerprint']) != 64):
            raise ValueError('Approval differs from the inherited temporal configuration')
        return
    if (not isinstance(calibration, dict) or calibration.get('objective') not in ('f1', 'balanced_accuracy')
            or calibration.get('scope') != 'development_validation_windows'
            or not isinstance(calibration.get('window_metrics'), dict)):
        raise ValueError('Missing or invalid development window calibration')
    try:
        window_threshold = PostprocessConfig(calibration['threshold']).threshold
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Missing or invalid calibrated window threshold') from exc
    if approval is None:
        if post.threshold != window_threshold:
            raise ValueError('Unapproved threshold differs from window calibration')
    elif (not isinstance(approval, dict) or approval.get('basis') not in ('development_window', 'development_temporal')
          or approval.get('scope') != 'development_validation'
          or not isinstance(approval.get('parent_fingerprint'), str)
          or len(approval['parent_fingerprint']) != 64):
        raise ValueError('Missing or invalid inference approval provenance')


def publish(folder, manifest, weight_source):
    folder = Path(folder)
    if folder.exists():
        raise ValueError(f'Detector run already exists: {folder}. Use a new run ID')
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.d4-', dir=folder.parent) as temp:
        stage = Path(temp) / 'detector'
        stage.mkdir()
        outputs = {}
        if weight_source is not None:
            path = stage / 'weights.pt'
            if isinstance(weight_source, Path):
                shutil.copyfile(weight_source, path)
            else:
                torch.save(weight_source, path)
            outputs[path.name] = source_sha256(path)
        if 'outputs' in manifest and manifest['outputs'] != outputs:
            raise ValueError('Approved artifact differs from the original weights')
        manifest = dict(manifest, outputs=outputs)
        (stage / 'manifest.json').write_text(json.dumps(dict(manifest, fingerprint=fingerprint(manifest)), indent=2,
                                                       allow_nan=False), encoding='utf-8')
        stage.rename(folder)


def save_detector(folder, model, provenance, postprocess, *, development, calibration, training=None, frozen=False):
    validate_contract(provenance, postprocess, model.detector_type)
    validate_calibration(calibration, postprocess, None)
    weights = ({key: value.detach().cpu() for key, value in model.state_dict().items()}
               if model.detector_type == 'cnn' else None)
    manifest = dict(schema=SCHEMA, algorithm=ALGORITHM, feature_contract=FEATURE_CONTRACT,
                    detector_type=model.detector_type, score_type=model.score_type,
                    model=asdict(model.config), provenance=provenance, postprocess=asdict(postprocess),
                    development=development, calibration=calibration, training=training, frozen=frozen, approval=None,
                    dependencies=dict(torch=str(torch.__version__), numpy=np.__version__, sklearn=sklearn.__version__))
    publish(folder, manifest, weights)


def load_detector(folder, device='cpu', *, training_provenance=None, require_approved=False):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    digest = manifest.pop('fingerprint')
    if digest != fingerprint(manifest):
        raise ValueError('Detector manifest fingerprint mismatch')
    if (manifest['schema'] != SCHEMA or manifest['algorithm'] != ALGORITHM
            or manifest['feature_contract'] != FEATURE_CONTRACT):
        raise ValueError('Incompatible detector schema or feature contract')
    if training_provenance is not None and manifest['provenance'] != training_provenance:
        raise ValueError('Detector does not match the requested training provenance')
    kind = manifest['detector_type']
    post = read_configuration(PostprocessConfig, manifest['postprocess'])
    validate_contract(manifest['provenance'], post, kind)
    approval = manifest['approval']
    validate_calibration(manifest['calibration'], post, approval)
    inherited = manifest['calibration']['scope'] == 'inherited_from_parent'
    if inherited != (manifest['development'].get('mode') == 'full_development_refit'):
        raise ValueError('Refit membership and inherited calibration must be recorded together')
    if inherited:
        report = manifest['training']
        config = read_configuration(TrainingConfig, report['config'])
        history = report['history']
        if (kind != 'cnn' or report['checkpoint_selection'] != 'fixed_final_epoch'
                or report['validation_metrics'] is not None or 'best_epoch' in report
                or report['checkpoint_epoch'] != config.epochs or len(history) != config.epochs
                or any(set(row) != {'epoch', 'train_loss'} or row['epoch'] != i
                       or not np.isfinite(row['train_loss']) for i, row in enumerate(history, 1))):
            raise ValueError('Invalid fixed-epoch refit training history')
    if kind == 'cnn' and manifest['calibration']['threshold'] > 1:
        raise ValueError('CNN window threshold must be a probability')
    if require_approved and (approval is None or not manifest['frozen']):
        raise ValueError('Inference requires an approved, frozen detector artifact')
    if kind == 'motion' and not manifest['outputs']:
        model = MotionDetector(read_configuration(MotionConfig, manifest['model']))
    elif kind == 'cnn' and set(manifest['outputs']) == {'weights.pt'}:
        path = folder / 'weights.pt'
        if source_sha256(path) != manifest['outputs']['weights.pt']:
            raise ValueError('CNN weight checksum mismatch')
        model = CNNDetector(read_configuration(CNNConfig, manifest['model']))
        state = torch.load(path, map_location='cpu', weights_only=True)
        if not all(isinstance(value, torch.Tensor) and torch.isfinite(value).all() for value in state.values()):
            raise ValueError('CNN weights contain nonfinite or invalid tensors')
        model.load_state_dict(state)
        model.to(device).eval()
    else:
        raise ValueError('Unexpected detector type or weight inventory')
    if manifest['score_type'] != model.score_type:
        raise ValueError('Detector score type disagrees with checkpoint')
    return model, post, dict(manifest, fingerprint=digest)


def approve_detector(source, destination, postprocess, *, basis):
    """Fork immutable settings from an existing artifact without fitting or recalibrating."""
    _, _, manifest = load_detector(source)
    validate_contract(manifest['provenance'], postprocess, manifest['detector_type'])
    parent = manifest.pop('fingerprint')
    approval = dict(basis=basis, scope='development_validation', parent_fingerprint=parent)
    if basis == 'inherited_development_temporal':
        approval.update(scope='inherited_development_validation',
                        source_approved_fingerprint=manifest['calibration'].get('source_approved_fingerprint'))
    validate_calibration(manifest['calibration'], postprocess, approval)
    manifest.update(postprocess=asdict(postprocess), approval=approval, frozen=True)
    weights = Path(source) / 'weights.pt' if manifest['detector_type'] == 'cnn' else None
    publish(destination, manifest, weights)
    return dict(path=str(destination), approval=approval, postprocess=asdict(postprocess))


def fold_summary(rows, labels, groups, folds):
    players = {name: members for names, members in groups for name in names}
    return [dict(fold=i, **{
        role: dict(recordings=sorted(part), players=sorted(set().union(*(players[name] for name in part))),
                   classes=class_counts(labels[fold_indices(rows, part)]))
        for role, part in (('training', train), ('validation', val))}) for i, (train, val) in enumerate(folds)]


def restore_validation(development, rows, labels, groups):
    folds = development_folds(groups, seed=development['seed'], fraction=development['validation_fraction'],
                              validation_players=development['explicit_validation_players'],
                              folds=development['fold_count'])
    index = development['fold']
    if not 0 <= index < len(folds):
        raise ValueError('Saved development fold index is invalid')
    expected = fold_summary(rows, labels, groups, folds)[index]
    if any(development[role] != expected[role] for role in ('training', 'validation')):
        raise ValueError('Saved development subdivision disagrees with its configuration or input coverage')
    return folds[index][1]


def full_development_membership(rows, labels, groups):
    names = set().union(*(names for names, _ in groups))
    if not names or {row['recording_id'] for row in rows} != names:
        raise ValueError('Refit windows must cover exactly the verified development recordings')
    return dict(mode='full_development_refit',
                training=fold_summary(rows, labels, groups, [(names, set())])[0]['training'],
                validation=None)


def verify_training_membership(manifest, rows, labels, groups):
    development = manifest['development']
    if development.get('mode') == 'full_development_refit':
        if development != full_development_membership(rows, labels, groups):
            raise ValueError('Saved refit membership differs from verified development windows')
        report = manifest['training']
        batches = (len(labels) + report['config']['batch_size'] - 1) // report['config']['batch_size']
        if report['optimizer_updates'] != batches * report['checkpoint_epoch']:
            raise ValueError('Refit optimizer update count differs from the saved training inventory')
        return None
    return restore_validation(development, rows, labels, groups)


def window_decision_threshold(manifest):
    approval = manifest['approval']
    if approval and approval['basis'] == 'development_window':
        return manifest['postprocess']['threshold']
    return manifest['calibration']['threshold']


def configured_postprocess(args, threshold, previous=None):
    settings = asdict(previous or PostprocessConfig(threshold))
    settings['threshold'] = threshold
    for name in ('smoothing_seconds', 'min_duration', 'merge_gap', 'release_threshold'):
        value = getattr(args, name)
        if value is not None:
            settings[name] = value
    return PostprocessConfig(**settings)


def infer_for_detector(model, poses, manifest, *, preprocessing, window, pose_model_sha256,
                       recording_id=None, development_postprocess=None):
    check_compatibility(manifest, preprocessing=preprocessing, window=window, pose_model_sha256=pose_model_sha256)
    if float(poses['fps']) != preprocessing.fps:
        raise ValueError('Processing FPS differs from detector checkpoint')
    if development_postprocess is None and (manifest['approval'] is None or not manifest['frozen']):
        raise ValueError('Inference requires an approved, frozen detector artifact')
    post = development_postprocess or read_configuration(PostprocessConfig, manifest['postprocess'])
    return infer_continuous(model, poses, post, window, recording_id=recording_id,
                            window_threshold=window_decision_threshold(manifest))


def validation_scores(model, tensors, val):
    values = model.score(*(tensors[key][val] for key in ('landmarks', 'valid', 'timestamps')))
    if not np.isfinite(values).all():
        raise ValueError('Some validation windows cannot be scored. Check pose coverage and motion settings')
    return values


def refit_cnn(args, output, tensors, rows, groups, provenance):
    if output.exists():
        raise ValueError(f'Detector run already exists: {output}. Use a new run ID')
    split, _ = read_split_artifacts(output.parent.parent / 'splits')
    if not split['frozen'] or split['split_fingerprint'] != provenance['split_fingerprint']:
        raise ValueError('Full-development refit requires the verified frozen split')
    source = output.parent / identifier(args.from_run, 'Parent training run ID')
    approved = output.parent / identifier(args.inherit_from_run, 'Parent approved run ID')
    _, _, original = load_detector(source, args.device, training_provenance=provenance)
    _, post, frozen = load_detector(approved, args.device, training_provenance=provenance, require_approved=True)
    if (original['detector_type'] != 'cnn' or original['approval'] is not None
            or frozen['approval']['basis'] != 'development_temporal'
            or frozen['approval']['parent_fingerprint'] != original['fingerprint']
            or any(original[key] != frozen[key] for key in ('model', 'development', 'calibration', 'training', 'outputs'))):
        raise ValueError('Refit requires matching original CNN training and temporal approval artifacts')
    labels = tensors['labels']
    restore_validation(original['development'], rows, labels, groups)
    development = full_development_membership(rows, labels, groups)
    training = original['training']
    config = read_configuration(TrainingConfig, dict(training['config'], epochs=training['best_epoch']))
    torch.manual_seed(config.seed)
    model = CNNDetector(read_configuration(CNNConfig, original['model']))
    initial = {name: hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
               for name, value in model.state_dict().items()}
    report = dict(config=asdict(config), initialization='random_from_seed', device=args.device,
                  initialization_fingerprint=fingerprint(initial),
                  **fit_cnn(model, tensors, np.arange(len(labels)), None, config, args.device))
    calibration = dict(scope='inherited_from_parent', threshold=original['calibration']['threshold'],
                       inherited_postprocess=asdict(post), source_training_fingerprint=original['fingerprint'],
                       source_approved_fingerprint=frozen['fingerprint'])
    save_detector(output, model, provenance, PostprocessConfig(calibration['threshold']),
                  development=development, calibration=calibration, training=report)
    return dict(path=str(output), training=report, development=development, calibration=calibration)


def run_development(args, root, output):
    identifier(args.window_run, 'D3 run ID')
    tensors, rows, groups, provenance = load_development(root, args.dataset_version, args.window_run)
    labels = tensors['labels']
    if args.action == 'refit-cnn':
        return refit_cnn(args, output, tensors, rows, groups, provenance)
    if args.action in ('validate', 'threshold', 'infer-development'):
        model, post, manifest = load_detector(output, args.device, training_provenance=provenance)
        selected = verify_training_membership(manifest, rows, labels, groups)
        if selected is None:
            if args.action != 'validate':
                raise ValueError('Refitted detector has no independent validation partition')
            return dict(fingerprint=manifest['fingerprint'], development=manifest['development'],
                        validation_metrics=None)
        if args.action == 'infer-development':
            base = root / 'datasets' / args.dataset_version
            processed = base / 'landmarks' / args.window_run / 'processed'
            window_inputs = json.loads((base / 'windows' / args.window_run / 'manifest.json').read_text(encoding='utf-8'))['inputs']
            processed_inputs = json.loads((processed / 'manifest.json').read_text(encoding='utf-8'))['inputs']
            digest = check_artifact(processed, processed_inputs, {f'{name}.npz' for name in window_inputs['sources']})
            if digest != window_inputs['processed_fingerprint']:
                raise ValueError('Processed landmarks differ from the D3 window provenance')
            if args.event_threshold is not None:
                post = configured_postprocess(args, args.event_threshold, post)
                validate_contract(provenance, post, model.detector_type)
            pre = read_configuration(PreprocessConfig, provenance['preprocessing'])
            window = read_configuration(WindowConfig, provenance['window'])
            return {name: infer_for_detector(model, read_npz(processed / f'{name}.npz'), manifest,
                                             preprocessing=pre, window=window,
                                             pose_model_sha256=provenance['pose_model_sha256'], recording_id=name,
                                             development_postprocess=post) for name in sorted(selected)}
        val = fold_indices(rows, selected)
        scores = validation_scores(model, tensors, val)
        if args.action == 'threshold':
            threshold, metrics = select_threshold(labels[val], scores, args.objective, args.threshold_candidate)
            return dict(proposed_threshold=threshold, objective=args.objective, window_metrics=metrics)
        threshold = window_decision_threshold(manifest)
        return dict(threshold=threshold, window_metrics=window_metrics(labels[val], scores, threshold))

    folds = development_folds(groups, seed=args.seed, fraction=args.validation_fraction,
                              validation_players=args.validation_player, folds=args.folds)
    summaries = fold_summary(rows, labels, groups, folds)
    if args.action == 'subdivide':
        return summaries
    if not 0 <= args.fold_index < len(folds):
        raise ValueError('Fold index is outside the development subdivision')
    if output.exists():
        raise ValueError(f'Detector run already exists: {output}. Use a new run ID')
    training, validation = (fold_indices(rows, part) for part in folds[args.fold_index])
    require_classes(labels[training], 'Training')
    require_classes(labels[validation], 'Validation')
    development = dict(summaries[args.fold_index], seed=args.seed, fold_count=args.folds,
                       validation_fraction=args.validation_fraction, explicit_validation_players=args.validation_player)
    if args.action == 'calibrate-motion':
        model = MotionDetector(MotionConfig(args.motion_quantile, args.wrist_weight, args.min_transitions))
        report = None
    else:
        config = TrainingConfig(args.seed, args.batch_size, args.learning_rate, args.epochs, args.patience,
                                args.optimizer, args.weight_decay, args.weighted_loss)
        torch.manual_seed(config.seed)
        model = CNNDetector(CNNConfig(tuple(args.channels), tuple(args.kernels), args.dropout, args.velocity))
        report = dict(config=asdict(config), **fit_cnn(model, tensors, training, validation, config, args.device))
    scores = validation_scores(model, tensors, validation)
    threshold, metrics = select_threshold(labels[validation], scores, args.objective, args.threshold_candidate)
    post = configured_postprocess(args, threshold)
    calibration = dict(objective=args.objective, scope='development_validation_windows', window_metrics=metrics,
                       candidates=args.threshold_candidate,
                       threshold=threshold)
    save_detector(output, model, provenance, post, development=development, calibration=calibration,
                  training=report, frozen=args.freeze)
    return dict(path=str(output), calibration=calibration, development=development, training=report)


def run_inference(args, output):
    if args.video is None or args.pose_model is None:
        raise ValueError('Inference requires --video and --pose-model')
    model, _, manifest = load_detector(output, args.device, require_approved=True)
    pre = PreprocessConfig(**manifest['provenance']['preprocessing'])
    window = WindowConfig(**manifest['provenance']['window'])
    pose_digest = source_sha256(args.pose_model)
    check_compatibility(manifest, preprocessing=pre, window=window, pose_model_sha256=pose_digest)
    timeline = probe_video(args.video, args.ffprobe)
    if any(not 0 < frame < len(timeline.timestamps) for frame in args.cut_frame):
        raise ValueError('Cut frame lies outside the source timeline')
    raw = extract_continuous(args.video, timeline, args.pose_model, cut_threshold=pre.cut_threshold,
                             reset_frames=args.cut_frame, max_source_gap=pre.max_source_gap)
    poses = preprocess_continuous(raw, pre, excluded=[Interval(*bounds) for bounds in args.exclude])
    result = infer_for_detector(model, poses, manifest, preprocessing=pre, window=window,
                                pose_model_sha256=pose_digest, recording_id=args.recording_id or args.video.stem)
    return dict(checkpoint_fingerprint=manifest['fingerprint'], preprocessing=asdict(pre), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('subdivide', 'calibrate-motion', 'train-cnn', 'refit-cnn', 'validate', 'threshold',
                                           'validate-checkpoint', 'approve', 'infer-development', 'infer'))
    parser.add_argument('--collection-root', required=True, type=Path)
    parser.add_argument('--dataset-version', required=True)
    parser.add_argument('--window-run', default='baseline')
    parser.add_argument('--run', default='baseline')
    parser.add_argument('--from-run', help='Existing run to preserve when approving a new artifact')
    parser.add_argument('--inherit-from-run', help='Frozen CNN providing inference settings for refit-cnn')
    parser.add_argument('--approved-threshold', type=float)
    parser.add_argument('--approval-basis', choices=('development_window', 'development_temporal',
                                                     'inherited_development_temporal'))
    parser.add_argument('--event-threshold', type=float, help='Trial event threshold for development inference only')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-fraction', type=float, default=1 / 3)
    parser.add_argument('--validation-player', action='append', default=[])
    parser.add_argument('--folds', type=int, default=1)
    parser.add_argument('--fold-index', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--objective', choices=('f1', 'balanced_accuracy'), default='f1')
    parser.add_argument('--threshold-candidate', action='append', type=float)
    parser.add_argument('--motion-quantile', type=float, default=0.9)
    parser.add_argument('--wrist-weight', type=float, default=0.75)
    parser.add_argument('--min-transitions', type=int, default=2)
    parser.add_argument('--channels', nargs='+', type=int, default=[32, 64, 64])
    parser.add_argument('--kernels', nargs='+', type=int, default=[5, 3, 3])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--velocity', action='store_true')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--optimizer', choices=('adamw', 'sgd'), default='adamw')
    parser.add_argument('--weight-decay', type=float, default=0.0001)
    parser.add_argument('--weighted-loss', action='store_true')
    parser.add_argument('--smoothing-seconds', type=float)
    parser.add_argument('--min-duration', type=float)
    parser.add_argument('--merge-gap', type=float)
    parser.add_argument('--release-threshold', type=float)
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--pose-model', type=Path)
    parser.add_argument('--ffprobe', default=shutil.which('ffprobe') or 'ffprobe')
    parser.add_argument('--recording-id')
    parser.add_argument('--cut-frame', type=int, action='append', default=[])
    parser.add_argument('--exclude', type=int, nargs=2, action='append', default=[])
    args = parser.parse_args()
    try:
        version = identifier(args.dataset_version, 'Dataset version')
        run = identifier(args.run, 'Detector run ID')
        root = args.collection_root.resolve()
        output = root / 'datasets' / version / 'detectors' / run
        if args.action == 'validate-checkpoint':
            _, _, result = load_detector(output, args.device)
        elif args.action == 'approve':
            if args.from_run is None or args.approved_threshold is None or args.approval_basis is None:
                raise ValueError('Approval requires --from-run, --approved-threshold, and --approval-basis')
            original = output.parent / identifier(args.from_run, 'Parent detector run ID')
            _, previous, _ = load_detector(original)
            post = configured_postprocess(args, args.approved_threshold, previous)
            result = approve_detector(original, output, post, basis=args.approval_basis)
        elif args.action == 'infer':
            result = run_inference(args, output)
        else:
            result = run_development(args, root, output)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
