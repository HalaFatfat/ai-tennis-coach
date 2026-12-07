"""Run or validate development-only D3 extraction, preprocessing, and window generation."""

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from importlib.metadata import version as package_version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import cv2

from demo.annotation_session import Recording, TABLES, identifier, source_sha256
from detector.continuous import PreprocessConfig, extract_continuous, preprocess_continuous
from detector.dataset import Dataset, DatasetEntry, fingerprint, inspect_recording, reviewed_remainder
from detector.make_windows import WINDOW_FIELDS, WindowConfig, build_windows, family_coverage, merged_ranges, time_ranges
from detector.split_dataset import read_split_artifacts, validate_assignments, write_csv


SCHEMA = 1
ALGORITHM = 'continuous-d3-v1'


def development_inputs(root, version, ffprobe):
    split = root / 'datasets' / version / 'splits'
    manifest, rows = read_split_artifacts(split)
    if manifest['dataset_version'] != version:
        raise ValueError('D2 dataset version mismatch')
    # D2 already validated the held-out sources. Use its checksummed snapshot
    # for leakage validation. Reopen only development videos and D1 sessions.
    snapshot = [DatasetEntry(Recording(**item['recording']), None, None, item['reasons'])
                for item in manifest['inputs'].values() if 'recording' in item]
    validate_assignments(Dataset(version, snapshot, manifest['inputs']), rows, manifest['dataset_fingerprint'])
    by_id = {entry.recording.recording_id: entry for entry in snapshot}
    development = {row['recording_id'] for row in rows if row['split'] == 'development'}
    entries = {}
    for name in sorted(development):
        identifier(name, 'Recording ID')
        record = by_id[name].recording
        folder = split.parent / 'annotations' / name
        entry, checks = inspect_recording(root, folder, record, ffprobe)
        expected = dict(recording=asdict(record), reasons=entry.reasons, **checks)
        if not entry.eligible or expected != manifest['inputs'][name]:
            raise ValueError(f'Stale or invalid D2 development recording {name}: {entry.reasons or "inputs changed"}')
        entries[name] = entry

    with (split / 'recordings.csv').open(encoding='utf-8', newline='') as file:
        records = {row['recording_id']: row for row in csv.DictReader(file) if row['recording_id'] in development}
    for name, entry in entries.items():
        if records.get(name) != {key: str(value) for key, value in asdict(entry.recording).items()}:
            raise ValueError(f'D2 recording table disagrees with source metadata: {name}')
    for kind, filename in TABLES.items():
        by_name = defaultdict(list)
        with (split / filename).open(encoding='utf-8', newline='') as file:
            for row in csv.DictReader(file):
                if row['recording_id'] in development:
                    by_name[row['recording_id']].append(row)
        for name, entry in entries.items():
            expected = [(item.start_frame, item.end_frame, item.stroke_type,
                         entry.timeline.boundary_time(item.start_frame), entry.timeline.boundary_time(item.end_frame))
                        for item in entry.tables[kind]]
            actual = [(int(row['start_frame']), int(row['end_frame']), row.get('stroke_type', ''),
                       float(row['start_time_s']), float(row['end_time_s'])) for row in by_name[name]]
            if actual != expected:
                raise ValueError(f'D2 {filename} disagrees with current development annotations: {name}')
    indices = Counter()
    with (split / 'frame_timestamps.csv').open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            name = row['recording_id']
            if name not in development:
                continue
            frame = indices[name]
            entry = entries[name]
            is_end = frame == entry.recording.frame_count
            if (frame > entry.recording.frame_count or row['frame_index'] != str(frame)
                    or row['is_end_boundary'] != str(is_end)
                    or float(row['presentation_time_s']) != entry.timeline.boundary_time(frame)):
                raise ValueError(f'D2 source timestamp mapping differs at {name} frame {frame}')
            indices[name] += 1
    if any(indices[name] != entry.recording.frame_count + 1 for name, entry in entries.items()):
        raise ValueError('D2 development timestamp mapping is incomplete')
    return manifest, list(entries.values()), [dict(asdict(by_id[row['recording_id']].recording), split='test')
                                              for row in rows if row['split'] == 'test']


def check_artifact(folder, inputs, expected_outputs):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    digest = manifest.pop('fingerprint')
    if digest != fingerprint(manifest):
        raise ValueError(f'Manifest fingerprint mismatch: {folder}')
    if manifest['inputs'] != inputs:
        raise ValueError(f'Stale artifacts at {folder}. Use a new --run name for changed inputs')
    if set(manifest['outputs']) != expected_outputs:
        raise ValueError(f'Unexpected artifact inventory: {folder}')
    for name, checksum in manifest['outputs'].items():
        if source_sha256(folder / name) != checksum:
            raise ValueError(f'Artifact checksum mismatch: {folder / name}')
    return digest


def artifact_stage(folder, inputs, build, expected_outputs, *, validate_only=False):
    if folder.exists() or validate_only:
        return check_artifact(folder, inputs, expected_outputs), True
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.d3-', dir=folder.parent) as temp:
        stage = Path(temp) / 'stage'
        stage.mkdir()
        build(stage)
        outputs = {path.name: source_sha256(path) for path in sorted(stage.iterdir()) if path.is_file()}
        if set(outputs) != expected_outputs:
            raise ValueError(f'Incomplete stage output: {folder}')
        manifest = dict(inputs=inputs, outputs=outputs)
        digest = fingerprint(manifest)
        (stage / 'manifest.json').write_text(json.dumps(dict(manifest, fingerprint=digest), indent=2), encoding='utf-8')
        stage.rename(folder)
    return digest, False


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def run_pipeline(root, version, run, ffprobe, model, pre, window, cuts, action):
    root = Path(root).resolve()
    identifier(version, 'Dataset version')
    identifier(run, 'Run name')
    split, entries, held_out = development_inputs(root, version, ffprobe)
    names = {entry.recording.recording_id for entry in entries}
    landmark_files = {f'{name}.npz' for name in names}
    if set(cuts) - names or any(not isinstance(values, list) for values in cuts.values()):
        raise ValueError('Cut overrides must map development recording IDs to lists of source frame indices')
    if any(type(frame) is not int or not 0 < frame < entry.recording.frame_count
           for entry in entries for frame in cuts.get(entry.recording.recording_id, [])):
        raise ValueError('Manual cuts must be integer indices of the first frame after a cut')
    cuts = {name: sorted(set(values)) for name, values in sorted(cuts.items())}
    landmark_root = root / 'datasets' / version / 'landmarks' / run
    raw_dir, processed_dir = landmark_root / 'raw', landmark_root / 'processed'
    window_dir = root / 'datasets' / version / 'windows' / run
    dependencies = {name: package_version(name) for name in ('numpy', 'pandas', 'mediapipe')}
    dependencies['opencv'] = cv2.__version__
    common = dict(schema=SCHEMA, algorithm=ALGORITHM, dataset_version=version, dependencies=dependencies)
    sources = {entry.recording.recording_id: dict(sha256=entry.recording.sha256,
                                                 timeline=entry.recording.timeline_sha256) for entry in entries}
    raw_inputs = dict(common, sources=sources, pose_model_sha256=source_sha256(model),
                      cut_threshold=pre.cut_threshold, tracker_reset_frames=cuts, max_source_gap=pre.max_source_gap)
    status = {}

    def extract(stage):
        failures = {}
        for entry in entries:
            record = entry.recording
            path = root / record.video_path
            try:
                arrays = extract_continuous(path, entry.timeline, model, cut_threshold=pre.cut_threshold,
                                            reset_frames=cuts.get(record.recording_id, ()),
                                            max_source_gap=pre.max_source_gap)
                if source_sha256(path) != record.sha256:
                    raise ValueError('Source video changed during extraction')
                np.savez_compressed(stage / f'{record.recording_id}.npz', **arrays)
            except (RuntimeError, ValueError, OSError, cv2.error) as exc:
                failures[record.recording_id] = str(exc)
        if failures:
            raise ValueError(json.dumps({'pose_extraction_failures': failures}))
        if source_sha256(model) != raw_inputs['pose_model_sha256']:
            raise ValueError('Pose model changed during extraction')

    raw_fingerprint, status['raw_reused'] = artifact_stage(
        raw_dir, raw_inputs, extract, landmark_files, validate_only=action not in ('extract', 'all'))
    if action == 'extract':
        return status

    def preprocess(stage):
        for entry in entries:
            name = entry.recording.recording_id
            arrays = read_npz(raw_dir / f'{name}.npz')
            review_edges = set()
            reviewed_frames = [(item.start_frame, item.end_frame) for item in entry.tables['reviewed']]
            for start, stop in merged_ranges(reviewed_frames):
                review_edges.update((start, stop))
            processed = preprocess_continuous(arrays, pre, excluded=entry.tables['excluded'],
                                              cut_frames=sorted(review_edges | set(cuts.get(name, []))))
            np.savez_compressed(stage / f'{name}.npz', **processed)

    processed_inputs = dict(common, split_fingerprint=split['split_fingerprint'], raw_fingerprint=raw_fingerprint,
                            sources=sources, pose_model_sha256=raw_inputs['pose_model_sha256'],
                            annotations={name: split['inputs'][name]['checksums'] for name in sorted(names)},
                            preprocessing=asdict(pre), manual_cuts=cuts)
    processed_fingerprint, status['processed_reused'] = artifact_stage(
        processed_dir, processed_inputs, preprocess, landmark_files, validate_only=action not in ('preprocess', 'all'))
    if action == 'preprocess':
        return status

    def generate(stage):
        tensors, rows, counts = defaultdict(list), [], Counter()
        per_record, per_player = {}, defaultdict(Counter)
        reviewed_seconds = nonstroke_seconds = 0.0
        for entry in entries:
            record = entry.recording
            name = record.recording_id
            poses = read_npz(processed_dir / f'{name}.npz')
            raw = read_npz(raw_dir / f'{name}.npz')
            arrays, metadata, report = build_windows(entry, poses, split['split_fingerprint'], window)
            for key, value in arrays.items():
                tensors[key].append(value)
            rows.extend(metadata)
            counts.update(report)
            per_player[record.player_id].update(report)
            per_record[name] = dict(window_counts=dict(report), pose_frames=int(raw['detected'].sum()),
                                    source_frames=len(raw['detected']),
                                    raw_missing_fraction=float((~np.isfinite(raw['raw_landmarks']).all(axis=-1)).mean()),
                                    processed_missing_fraction=float(1 - poses['valid'].mean()),
                                    detected_cuts=raw['cut_frames'].tolist())
            reviewed_seconds += sum(b - a for a, b in time_ranges(entry.tables['reviewed'], entry.timeline))
            nonstroke_seconds += sum(b - a for a, b in time_ranges(
                reviewed_remainder(entry.tables, remove_strokes=True), entry.timeline))
        np.savez_compressed(stage / 'windows.npz', **{key: np.concatenate(items) for key, items in tensors.items()})
        write_csv(stage / 'windows.csv', WINDOW_FIELDS,
                  (dict(row, contributing_strokes=json.dumps(row['contributing_strokes'])) for row in rows))
        summary = dict(development_recordings=len(entries), development_players=len(per_player),
                       reviewed_seconds=reviewed_seconds, eligible_non_stroke_seconds=nonstroke_seconds,
                       class_distribution={key: counts[key] for key in ('positive', 'negative')},
                       ambiguous_windows=counts['ambiguous'],
                       rejected_by_reason={key: counts[key] for key in ('recording_boundary', 'excluded', 'unreviewed',
                                                                        'discontinuity_or_missing_span', 'landmark_quality')},
                       positive_family_coverage=family_coverage(rows), per_recording=per_record,
                       per_player={name: dict(report) for name, report in per_player.items()},
                       pose_extraction_failures={}, held_out_metadata=held_out,
                       warnings=[f'No eligible {key} windows' for key in ('positive', 'negative') if not counts[key]])
        (stage / 'quality.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    windows_inputs = dict(processed_inputs, processed_fingerprint=processed_fingerprint,
                          window=asdict(window), **window.grid(pre.fps))
    _, status['windows_reused'] = artifact_stage(window_dir, windows_inputs, generate,
                                                {'windows.npz', 'windows.csv', 'quality.json'},
                                                validate_only=action not in ('windows', 'all'))
    return dict(status, path=str(window_dir), quality=json.loads((window_dir / 'quality.json').read_text(encoding='utf-8')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('extract', 'preprocess', 'windows', 'all', 'validate', 'report'))
    parser.add_argument('--collection-root', required=True, type=Path)
    parser.add_argument('--dataset-version', required=True)
    parser.add_argument('--run', default='default')
    parser.add_argument('--ffprobe', default=shutil.which('ffprobe') or 'ffprobe')
    parser.add_argument('--pose-model', required=True, type=Path)
    parser.add_argument('--fps', type=float, default=18)
    parser.add_argument('--max-source-gap', type=float, default=0.25)
    parser.add_argument('--cut-threshold', type=float, default=0.22)
    parser.add_argument('--cuts', type=Path, help='JSON object mapping recording IDs to source cut-frame indices')
    parser.add_argument('--duration', type=float, default=1)
    parser.add_argument('--stride', type=float, default=0.25)
    parser.add_argument('--positive-overlap', type=float, default=0.5)
    parser.add_argument('--min-joint-validity', type=float, default=1)
    args = parser.parse_args()
    try:
        cuts = json.loads(args.cuts.read_text(encoding='utf-8')) if args.cuts else {}
        if not isinstance(cuts, dict):
            raise ValueError('--cuts must contain a JSON object')
        pre = PreprocessConfig(args.fps, args.max_source_gap, args.cut_threshold)
        window = WindowConfig(args.duration, args.stride, args.positive_overlap, args.min_joint_validity)
        result = run_pipeline(args.collection_root, args.dataset_version, args.run, args.ffprobe,
                              args.pose_model, pre, window, cuts, args.action)
        print(json.dumps(result, indent=2))
        for warning in result.get('quality', {}).get('warnings', []):
            print(f'Warning: {warning}', file=sys.stderr)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
