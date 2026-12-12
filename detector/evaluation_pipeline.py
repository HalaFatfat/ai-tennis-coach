"""Explicit development calibration and frozen held-out evaluation for D5."""

import argparse
import json
import shutil
from dataclasses import asdict
from importlib.metadata import version as mediapipe_package_version
from pathlib import Path

import cv2
import numpy as np
import scipy

from demo.annotation_session import Recording, identifier, source_sha256
from detector.continuous import PreprocessConfig, extract_continuous, preprocess_continuous
from detector.dataset import Dataset, DatasetEntry, fingerprint, inspect_recording
from detector.detector_training import load_development
from detector.evaluate_detector import (
    MATCHING, REGION_POLICY, REGION_POLICY_DETAILS, build_reference, evaluate_events, identify_predictions,
    validate_threshold,
)
from detector.inference import PostprocessConfig
from detector.make_windows import WindowConfig
from detector.run_detector import (
    infer_for_detector, load_detector, read_configuration, restore_validation, validate_contract,
    verify_training_membership,
)
from detector.split_dataset import read_split_artifacts, validate_assignments, write_csv
from detector.window_pipeline import ALGORITHM as D3_ALGORITHM, artifact_stage, check_artifact, read_npz


SCHEMA = 2
INFERENCE_PROTOCOL = 'continuous_annotation_independent_v1'
OFFICIAL_FILES = {'ground_truth.csv', 'evaluation_regions.csv', 'raw_predictions.json', 'evaluated_predictions.csv', 'matched.csv',
                  'unmatched_predictions.csv', 'missed_strokes.csv', 'metrics.csv', 'stroke_family.csv',
                  'coverage.json', 'comparison.json'}
DEVELOPMENT_FILES = {'development_trials.json', 'development_predictions.json'}
METRIC_DEFINITIONS = dict(
    precision='TP / (TP + FP)', recall='TP / (TP + FN)', f1='2 TP / (2 TP + FP + FN)',
    matched_iou='Mean and median IoU of one-to-one matched pairs using evaluated prediction fragments',
    boundary_error='Mean absolute prediction-to-annotation boundary difference, seconds, over matched pairs',
    durations='Sum of half-open event durations; overlapping predictions contribute separately',
    fp_per_reviewed_minute='60 FP / eligible reviewed seconds', missed_stroke_rate='FN / (TP + FN)',
    undefined='JSON null and blank CSV cell, with explicit reason and event counts',
    aggregation='Pooled micro metrics from sums of recording-local TP, FP and FN',
)


def snapshot(base, version):
    manifest, rows = read_split_artifacts(base / 'splits')
    if manifest['dataset_version'] != version:
        raise ValueError('D2 snapshot dataset version mismatch')
    entries = [DatasetEntry(Recording(**item['recording']), None, None, item['reasons'])
               for item in manifest['inputs'].values() if 'recording' in item]
    validate_assignments(Dataset(version, entries, manifest['inputs']), rows, manifest['dataset_fingerprint'])
    return manifest, rows, {entry.recording.recording_id: entry.recording for entry in entries}


def selected_entries(root, base, names, records, split, ffprobe):
    entries = []
    for name in sorted(names):
        identifier(name, 'Recording ID')
        entry, evidence = inspect_recording(root, base / 'annotations' / name, records[name], ffprobe)
        if not entry.eligible or dict(recording=asdict(entry.recording), reasons=entry.reasons, **evidence) != split['inputs'][name]:
            raise ValueError(f'Stale or invalid evaluation source {name}: {entry.reasons or "inputs changed"}')
        entries.append(entry)
    return entries


def evaluation_inputs(version, split, entries, manifests, thresholds, primary, mode, pose_sha, reference):
    if not entries or len(reference) != len(entries):
        raise ValueError('No eligible evaluation recordings')
    for threshold in thresholds:
        validate_threshold(threshold)
    if len(set(thresholds)) != len(thresholds) or primary not in thresholds:
        raise ValueError('Thresholds must be unique and include the primary threshold')
    return dict(schema=SCHEMA, mode=mode, dataset_version=version, split_fingerprint=split['split_fingerprint'],
                recordings={e.recording.recording_id: dict(player_id=e.recording.player_id, sha256=e.recording.sha256,
                            timeline=e.recording.timeline_sha256,
                            annotations=split['inputs'][e.recording.recording_id]['checksums']) for e in entries},
                detectors=manifests, pose_model_sha256=pose_sha, thresholds=sorted(thresholds), primary=primary,
                matching=MATCHING,
                matching_details='Recording-local, strict IoU >= threshold; maximize count then total IoU; canonical event order for ties',
                region_policy=REGION_POLICY, region_policy_details=REGION_POLICY_DETAILS,
                metric_definitions=METRIC_DEFINITIONS,
                dependencies=dict(numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__,
                                  mediapipe=mediapipe_version(), preprocessing=D3_ALGORITHM))


def official_context(root, version, window_run, detector_runs, pose_model, ffprobe, thresholds, primary):
    if set(detector_runs) != {'motion', 'cnn'}:
        raise ValueError('Official evaluation requires both motion and CNN detector runs')
    base = root / 'datasets' / version
    split, assignments, records = snapshot(base, version)
    if not split['frozen']:
        raise ValueError('Official evaluation requires a frozen D2 split')
    # This validates training lineage using development artifacts only; it does
    # not open development or held-out source videos.
    tensors, rows, groups, provenance = load_development(root, version, window_run)
    models, manifests = {}, {}
    pose_sha = source_sha256(pose_model)
    for kind, run in detector_runs.items():
        folder = base / 'detectors' / identifier(run, 'Detector run ID')
        model, _, manifest = load_detector(folder, training_provenance=provenance, require_approved=True)
        if model.detector_type != kind or provenance['pose_model_sha256'] != pose_sha:
            raise ValueError(f'Incompatible approved {kind} detector or pose-model checksum')
        verify_training_membership(manifest, rows, tensors['labels'], groups)
        models[kind], manifests[kind] = model, dict(manifest, run_id=run)
    names = {row['recording_id'] for row in assignments if row['split'] == 'test'}
    entries = selected_entries(root, base, names, records, split, ffprobe)
    reference = build_reference(entries)
    inputs = evaluation_inputs(version, split, entries, manifests, thresholds, primary, 'held_out', pose_sha, reference)
    inputs['window_run'] = window_run
    if manifests['cnn']['development'].get('mode') == 'full_development_refit':
        inputs['experiment'] = 'supplementary_repeated_held_out_full_development_refit'
    return base, entries, reference, models, inputs


def eligible_coverage(raw, processed, regions):
    def covered(starts, ends, valid):
        return float(sum(np.maximum(0, np.minimum(ends[valid], b) - np.maximum(starts[valid], a)).sum()
                         for a, b in regions))

    pts = raw['source_pts']
    raw_end = np.r_[pts[1:], float(raw['source_end'])]
    grid = processed['timestamps']
    end = np.minimum(grid + 1 / float(processed['fps']), processed['span_end'])
    duration = sum(b - a for a, b in regions)
    pose_seconds = covered(pts, raw_end, raw['detected'])
    valid_seconds = covered(grid, end, processed['valid'].all(axis=1))
    return dict(pose_seconds=pose_seconds, fully_valid_processed_seconds=valid_seconds,
                pose_fraction_of_eligible=pose_seconds / duration if duration else None,
                fully_valid_fraction_of_eligible=valid_seconds / duration if duration else None,
                source_frames=len(pts), pose_frames=int(raw['detected'].sum()))


def prepare_inference_poses(cache_root, root, entry, pre, pose_model, pose_sha):
    """Prepare the full recording without consulting its annotation tables."""
    record = entry.recording
    path = root / record.video_path
    inputs = dict(inference_protocol=INFERENCE_PROTOCOL, source_sha256=record.sha256, timeline=record.timeline_sha256,
                  preprocessing=asdict(pre), pose_model_sha256=pose_sha, algorithm=D3_ALGORITHM,
                  dependencies=dict(numpy=np.__version__, opencv=cv2.__version__, mediapipe=mediapipe_version()))

    def verify_identity():
        if source_sha256(path) != record.sha256 or source_sha256(pose_model) != pose_sha:
            raise ValueError('Evaluation source video or pose model changed')

    def extract():
        raw = extract_continuous(path, entry.timeline, pose_model, cut_threshold=pre.cut_threshold,
                                 max_source_gap=pre.max_source_gap)
        processed = preprocess_continuous(raw, pre)
        verify_identity()
        return raw, processed

    if cache_root is None:
        return extract()
    folder = cache_root / fingerprint(inputs)

    def build(stage):
        raw, processed = extract()
        np.savez_compressed(stage / 'raw.npz', **raw)
        np.savez_compressed(stage / 'processed.npz', **processed)

    _, reused = artifact_stage(folder, inputs, build, {'raw.npz', 'processed.npz'})
    poses = read_npz(folder / 'raw.npz'), read_npz(folder / 'processed.npz')
    if reused:
        verify_identity()
    return poses


def infer_events(model, processed, manifest, pre, pose_sha, name, *, trial=None):
    window = read_configuration(WindowConfig, manifest['provenance']['window'])
    return infer_for_detector(model, processed, manifest, preprocessing=pre, window=window,
                              pose_model_sha256=pose_sha, recording_id=name,
                              development_postprocess=trial)['events']


def mediapipe_version():
    return mediapipe_package_version('mediapipe')


def predict_heldout(root, base, entries, reference, models, inputs, pose_model, *, cache=True):
    predictions = {kind: {name: [] for name in reference} for kind in models}
    coverage = {}
    manifests = inputs['detectors']
    pose_sha = inputs['pose_model_sha256']
    pre = read_configuration(PreprocessConfig, next(iter(manifests.values()))['provenance']['preprocessing'])
    cache_root = base / 'evaluations' / 'heldout_landmarks' if cache else None
    for entry in entries:
        name = entry.recording.recording_id
        ref = reference[name]
        info = dict(eligible_reviewed_seconds=sum(b - a for a, b in ref['regions']),
                    reviewed_seconds=ref['reviewed_seconds'], declared_excluded_seconds=ref['declared_excluded_seconds'],
                    reviewed_excluded_seconds=max(0.0, ref['reviewed_seconds'] - sum(b - a for a, b in ref['regions'])),
                    unreviewed_seconds=max(0.0, ref['source_end'] - ref['source_start'] - ref['reviewed_seconds']),
                    extraction_error=None, inference_errors={}, pose=None)
        coverage[name] = info
        try:
            raw, processed = prepare_inference_poses(cache_root, root, entry, pre, pose_model, pose_sha)
            info['pose'] = eligible_coverage(raw, processed, ref['regions'])
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            info['extraction_error'] = str(exc)
            continue  # Empty predictions, all eligible strokes still counted.
        for kind, model in models.items():
            manifest = manifests[kind]
            try:
                predictions[kind][name] = infer_events(model, processed, manifest, pre, pose_sha, name)
            except (RuntimeError, ValueError) as exc:
                info['inference_errors'][kind] = str(exc)
    return predictions, coverage


def json_file(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False), encoding='utf-8')


def csv_file(path, rows, columns):
    write_csv(path, columns, ({key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                              for key, value in row.items()} for row in rows))


def save_official(output, inputs, reference, predictions, coverage):
    if output.exists():
        raise ValueError(f'Evaluation run already exists: {output}')
    if set(predictions) != {'motion', 'cnn'} or set(coverage) != set(reference):
        raise ValueError('Official comparison needs both detectors and coverage for every recording')
    predictions = {kind: identify_predictions(events) for kind, events in predictions.items()}
    comparison = {}
    status = {}

    def build(stage):
        json_file(stage / 'raw_predictions.json', predictions)
        all_metrics, families, matched, evaluated, unmatched, missed = [], [], [], [], [], []
        truth = [asdict(event) for data in reference.values() for event in data['truth']]
        for kind, events in predictions.items():
            expected_score = inputs['detectors'][kind]['score_type']
            if any(row['detector'] != kind or row['score_type'] != expected_score
                   or not np.isfinite(row['score']) for batch in events.values() for row in batch):
                raise ValueError(f'Saved event identity or score does not match the approved {kind} detector')
            result = evaluate_events(events, reference, inputs['thresholds'], inputs['primary'])
            all_metrics.extend(dict(detector=kind, **row) for row in result['aggregate'])
            families.extend(dict(detector=kind, **row) for row in result['families'])
            matched.extend(dict(detector=kind, **row) for row in result['matched'])
            evaluated.extend(dict(detector=kind, **asdict(event)) for event in result['evaluated'])
            unmatched.extend(dict(detector=kind, threshold=t, **asdict(event)) for t, event in result['unmatched'])
            missed.extend(dict(detector=kind, threshold=t, **asdict(event)) for t, event in result['missed'])
            failures = {name: data['extraction_error'] or data['inference_errors'].get(kind)
                        for name, data in coverage.items() if data['extraction_error'] or kind in data['inference_errors']}
            totals = {key: sum(row[key] for row in result['accounting'].values())
                      for key in next(iter(result['accounting'].values()))}
            comparison[kind] = dict(complete=not failures, failures=failures, prediction_accounting=totals,
                                    per_recording_accounting=result['accounting'],
                                    pooled=[row for row in result['aggregate'] if row['level'] == 'overall'])
        event_fields = ['recording_id', 'event_id', 'start', 'end', 'family', 'original_prediction_id']
        csv_file(stage / 'ground_truth.csv', truth, event_fields)
        csv_file(stage / 'evaluation_regions.csv',
                 (dict(recording_id=name, start=a, end=b) for name, data in reference.items() for a, b in data['regions']),
                 ['recording_id', 'start', 'end'])
        csv_file(stage / 'evaluated_predictions.csv', evaluated, ['detector', *event_fields])
        csv_file(stage / 'matched.csv', matched, ['detector', 'threshold', 'recording_id', 'prediction_id',
                                                   'original_prediction_id', 'truth_id',
                                                   'stroke_family', 'iou', 'abs_start_error_s', 'abs_end_error_s'])
        csv_file(stage / 'unmatched_predictions.csv', unmatched, ['detector', 'threshold', *event_fields])
        csv_file(stage / 'missed_strokes.csv', missed, ['detector', 'threshold', *event_fields])
        csv_file(stage / 'metrics.csv', all_metrics, list(all_metrics[0]))
        csv_file(stage / 'stroke_family.csv', families, list(families[0]))
        json_file(stage / 'coverage.json', coverage)
        complete = all(report['complete'] for report in comparison.values())
        status.update(complete=complete, status='complete' if complete else 'incomplete',
                      valid_final_comparison=complete)
        if 'experiment' in inputs:
            status.update(experiment=inputs['experiment'], valid_final_comparison=False)
        json_file(stage / 'comparison.json', dict(primary=inputs['primary'], detectors=comparison, **status))

    artifact_stage(output, inputs, build, OFFICIAL_FILES)
    return dict(path=str(output), primary=inputs['primary'], detectors=comparison, **status)


def development_context(root, version, window_run, detector_run, pose_model, ffprobe, thresholds, primary):
    base = root / 'datasets' / version
    split, assignments, records = snapshot(base, version)
    tensors, rows, groups, provenance = load_development(root, version, window_run)
    model, post, manifest = load_detector(base / 'detectors' / identifier(detector_run, 'Detector run ID'),
                                         training_provenance=provenance)
    if manifest['development'].get('mode') == 'full_development_refit':
        raise ValueError('Refitted detector has no independent validation partition for calibration')
    selected = restore_validation(manifest['development'], rows, tensors['labels'], groups)
    development = {row['recording_id'] for row in assignments if row['split'] == 'development'}
    if not selected or not selected <= development:
        raise ValueError('Temporal calibration must use saved development-validation recordings only')
    pose_sha = source_sha256(pose_model)
    if pose_sha != provenance['pose_model_sha256']:
        raise ValueError('Incompatible development pose-model checksum')
    entries = selected_entries(root, base, selected, records, split, ffprobe)
    reference = build_reference(entries)
    inputs = evaluation_inputs(version, split, entries, {model.detector_type: dict(manifest, run_id=detector_run)},
                               thresholds, primary, 'development_validation', pose_sha, reference)
    inputs.update(window_run=window_run, inference_protocol=INFERENCE_PROTOCOL)
    return base, entries, reference, model, post, manifest, inputs


def select_trial(trials, objective):
    if objective not in ('f1', 'recall', 'precision'):
        raise ValueError('Unknown development temporal objective')
    ranked = [(trial['primary'][objective], -i, trial) for i, trial in enumerate(trials)
              if trial['primary'][objective] is not None]
    if not ranked:
        raise ValueError('Temporal objective is undefined for every development trial')
    return max(ranked, key=lambda item: item[:2])[2]


def run_development(output, root, entries, reference, model, manifest, inputs, configs, pose_model,
                    *, select=False, cache=True):
    if output.exists():
        raise ValueError(f'Development evaluation already exists: {output}')
    names = {entry.recording.recording_id for entry in entries}
    if len(names) != len(entries) or names != set(reference) or names != set(manifest['development']['validation']['recordings']):
        raise ValueError('Temporal calibration inputs must match the saved validation recordings')
    pre = read_configuration(PreprocessConfig, manifest['provenance']['preprocessing'])
    pose_sha = inputs['pose_model_sha256']
    for config in configs:
        validate_contract(manifest['provenance'], config, model.detector_type)
    cache_root = output.parent / 'validation_landmarks' if cache else None
    poses = {entry.recording.recording_id: prepare_inference_poses(cache_root, root, entry, pre,
                                                                 pose_model, pose_sha)[1]
             for entry in entries}
    report = {}

    def build(stage):
        trials, saved_predictions = [], []
        for i, config in enumerate(configs):
            predictions = {name: infer_events(model, data, manifest, pre, pose_sha, name, trial=config)
                           for name, data in poses.items()}
            result = evaluate_events(predictions, reference, inputs['thresholds'], inputs['primary'])
            pooled = [row for row in result['aggregate'] if row['level'] == 'overall']
            primary = next(row for row in pooled if row['threshold'] == inputs['primary'])
            trials.append(dict(index=i, postprocess=asdict(config), primary=primary, pooled=pooled,
                               ignored=result['accounting']))
            saved_predictions.append(predictions)
        chosen = None
        if select:
            try:
                chosen = select_trial(trials, inputs['objective'])
            except ValueError:
                report['selection_error'] = 'Temporal objective is undefined for every development trial'
        report.update(trials=trials, selected=(dict(index=chosen['index'], postprocess=chosen['postprocess'],
                                                approval_basis='development_temporal') if chosen is not None else None))
        json_file(stage / 'development_predictions.json', saved_predictions)
        json_file(stage / 'development_trials.json', report)

    artifact_stage(output, inputs, build, DEVELOPMENT_FILES)
    return dict(path=str(output), **report)


def read_trials(path, default):
    if path is None:
        return [default]
    values = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(values, list) or not values:
        raise ValueError('Trial file must hold a nonempty JSON list of complete postprocessing configurations')
    configs = [read_configuration(PostprocessConfig, item) for item in values]
    if len({fingerprint(asdict(config)) for config in configs}) != len(configs):
        raise ValueError('Duplicate development trial configurations')
    return configs


def run_official_action(args, root, output, thresholds):
    if not args.pose_model or not args.motion_run or not args.cnn_run:
        raise ValueError('Held-out evaluation requires --pose-model, --motion-run and --cnn-run')
    base, entries, reference, models, inputs = official_context(
        root, args.dataset_version, args.window_run, {'motion': args.motion_run, 'cnn': args.cnn_run},
        args.pose_model, args.ffprobe, thresholds, args.primary)
    if args.action in ('compare', 'validate'):
        digest = check_artifact(output, inputs, OFFICIAL_FILES)
        if args.action == 'compare':
            return json.loads((output / 'comparison.json').read_text(encoding='utf-8'))
        return dict(path=str(output), fingerprint=digest)
    if output.exists():
        raise ValueError(f'Evaluation run already exists: {output}')
    if args.action == 'evaluate-saved':
        if not args.source_run:
            raise ValueError('Saved evaluation replay requires --source-run')
        source = output.parent / identifier(args.source_run, 'Source evaluation run ID')
        check_artifact(source, inputs, OFFICIAL_FILES)
        predictions = json.loads((source / 'raw_predictions.json').read_text(encoding='utf-8'))
        coverage = json.loads((source / 'coverage.json').read_text(encoding='utf-8'))
    else:
        predictions, coverage = predict_heldout(root, base, entries, reference, models, inputs,
                                                args.pose_model, cache=not args.no_cache)
    return save_official(output, inputs, reference, predictions, coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('official', 'evaluate-saved', 'compare', 'validate',
                                           'development', 'select-development'))
    parser.add_argument('--collection-root', required=True, type=Path)
    parser.add_argument('--dataset-version', required=True)
    parser.add_argument('--evaluation-run', required=True)
    parser.add_argument('--window-run', default='baseline')
    parser.add_argument('--ffprobe', default=shutil.which('ffprobe') or 'ffprobe')
    parser.add_argument('--pose-model', type=Path)
    parser.add_argument('--motion-run')
    parser.add_argument('--cnn-run')
    parser.add_argument('--detector-run', help='D4 run for development evaluation')
    parser.add_argument('--trials', type=Path, help='JSON list of complete D4 postprocessing configs')
    parser.add_argument('--objective', choices=('f1', 'recall', 'precision'), default='f1')
    parser.add_argument('--threshold', type=float, action='append', help='Repeat for each reporting tIoU threshold')
    parser.add_argument('--primary', type=float, default=.5)
    parser.add_argument('--source-run', help='Existing official run to replay from saved predictions')
    parser.add_argument('--no-cache', action='store_true', help='Keep evaluation poses in memory only')
    parser.add_argument('--scope', choices=('held-out', 'development'), default='held-out', help='Scope of validate')
    args = parser.parse_args()
    try:
        root = args.collection_root.resolve()
        version = identifier(args.dataset_version, 'Dataset version')
        identifier(args.window_run, 'Window run ID')
        name = identifier(args.evaluation_run, 'Evaluation run ID')
        if name.casefold() in ('heldout_landmarks', 'validation_landmarks'):
            raise ValueError('Evaluation run ID is reserved for the landmark cache')
        thresholds = args.threshold or [.3, .5, .7]
        if args.action in ('development', 'select-development') or (args.action == 'validate' and args.scope == 'development'):
            if not args.detector_run or not args.pose_model:
                raise ValueError('Development evaluation requires --detector-run and --pose-model')
            base, entries, reference, model, post, manifest, inputs = development_context(
                root, version, args.window_run, args.detector_run, args.pose_model, args.ffprobe, thresholds, args.primary)
            output = base / 'development_evaluations' / name
            if args.action == 'validate' and not args.trials:
                # Read the saved trial configuration, then rederive live provenance.
                saved = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))['inputs']
                configs = [read_configuration(PostprocessConfig, cfg) for cfg in saved['trials']]
                objective = saved['objective']
            else:
                configs = read_trials(args.trials, post)
                objective = args.objective
            if args.action == 'select-development' and not args.trials:
                raise ValueError('Development selection requires a predeclared --trials configuration file')
            inputs.update(trials=[asdict(config) for config in configs], objective=objective)
            result = (dict(path=str(output), fingerprint=check_artifact(output, inputs, DEVELOPMENT_FILES))
                      if args.action == 'validate' else run_development(
                          output, root, entries, reference, model, manifest, inputs, configs, args.pose_model,
                          select=args.action == 'select-development', cache=not args.no_cache))
        else:
            if args.scope != 'held-out':
                raise ValueError('This command only accepts held-out scope')
            output = root / 'datasets' / version / 'evaluations' / name
            result = run_official_action(args, root, output, thresholds)
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.action in ('official', 'evaluate-saved') and not all(
                report['complete'] for report in result['detectors'].values()):
            parser.exit(2, 'Evaluation artifacts saved, but extraction or inference failures made the run incomplete.\n')
        if args.action == 'select-development' and result['selected'] is None:
            parser.exit(2, 'Trial artifacts saved, but no configuration could be selected.\n')
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
