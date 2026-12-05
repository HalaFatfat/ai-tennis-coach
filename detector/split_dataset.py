"""Generate or validate a player-disjoint D2 split from versioned D1 exports."""

import argparse
import csv
import itertools
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory

from demo.annotation_session import INTERVAL_FIELDS, TABLES, Recording, source_sha256
from detector.dataset import fingerprint, known, load_dataset, reviewed_remainder
from models.families import FAMILIES


SCHEMA_VERSION = 1
ALGORITHM_VERSION = 'connected-components-v1'
ASSIGNMENT_FIELDS = ['dataset_version', 'recording_id', 'player_id', 'source_group_id', 'split']
ARTIFACTS = ('recordings.csv', *TABLES.values(), 'frame_timestamps.csv',
             'split_assignments.csv', 'split_summary.json')


@dataclass(frozen=True)
class SplitConfig:
    test_fraction: float = 1 / 3
    seed: int = 42
    held_out_players: tuple = ()

    def __post_init__(self):
        if not math.isfinite(self.test_fraction) or not 0 < self.test_fraction < 1:
            raise ValueError('Test fraction must be within (0, 1)')
        if type(self.seed) is not int:
            raise ValueError('Seed must be an integer')
        players = tuple(sorted(player.strip().casefold() for player in self.held_out_players))
        if any(not known(player) for player in players) or len(set(players)) != len(players):
            raise ValueError('Explicit held-out player IDs must be known and unique')
        object.__setattr__(self, 'held_out_players', players)


def identity(record, field):
    return getattr(record, field).casefold()


def components(dataset):
    """Connect recordings through any shared player, source group, or content hash."""
    parent = {}
    owner = {}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for entry in sorted(dataset.entries, key=lambda item: item.recording.recording_id):
        record = entry.recording
        name = record.recording_id
        parent[name] = name
        for field in ('player_id', 'source_group_id', 'sha256'):
            value = identity(record, field)
            if not known(value):
                continue
            previous = owner.setdefault((field, value), name)
            parent[find(name)] = find(previous)
    groups = defaultdict(list)
    for entry in dataset.eligible:
        groups[find(entry.recording.recording_id)].append(entry)
    return sorted((sorted(group, key=lambda e: e.recording.recording_id) for group in groups.values()),
                  key=lambda group: group[0].recording.recording_id)


def coverage(entries):
    players = {identity(entry.recording, 'player_id') for entry in entries}
    angles = {entry.recording.camera_angle.casefold() for entry in entries if known(entry.recording.camera_angle)}
    strokes = Counter(stroke.stroke_type for entry in entries for stroke in entry.tables['strokes'])
    negative_seconds = sum(entry.timeline.boundary_time(span.end_frame) - entry.timeline.boundary_time(span.start_frame)
                           for entry in entries for span in reviewed_remainder(entry.tables, remove_strokes=True))
    return dict(players=len(players), recordings=len(entries), strokes=sum(strokes.values()),
                stroke_families={family: strokes[family] for family in FAMILIES},
                missing_stroke_families=[family for family in FAMILIES if not strokes[family]],
                camera_angles=sorted(angles), eligible_non_stroke_seconds=negative_seconds)


def choose_test_groups(groups, config):
    names = [{identity(entry.recording, 'player_id') for entry in group} for group in groups]
    if config.held_out_players:
        requested = set(config.held_out_players)
        missing = requested - set().union(*names)
        if missing:
            raise ValueError(f'Held-out players have no eligible recordings: {sorted(missing)}')
        selected = tuple(i for i, players in enumerate(names) if players & requested)
        extra = set().union(*(names[i] for i in selected)) - requested
        if extra:
            raise ValueError(f'Explicit held-out players also require linked players: {sorted(extra)}')
        return selected

    summaries = [coverage(group) for group in groups]
    metrics = ('players', 'recordings', 'strokes', 'eligible_non_stroke_seconds')
    totals = {key: sum(summary[key] for summary in summaries) for key in metrics}
    family_sets = [set(FAMILIES) - set(summary['missing_stroke_families']) for summary in summaries]
    angle_sets = [set(summary['camera_angles']) for summary in summaries]
    shared_families = {key for key, count in Counter(key for group in family_sets for key in group).items() if count > 1}
    shared_angles = {key for key, count in Counter(key for group in angle_sets for key in group).items() if count > 1}
    rng = random.Random(config.seed)
    order = list(range(len(groups)))
    rng.shuffle(order)
    rank = {index: position for position, index in enumerate(order)}

    def score(selected):
        selected_set = set(selected)
        other = set(order) - selected_set
        player_error = abs(sum(summaries[i]['players'] for i in selected) / totals['players'] - config.test_fraction)
        errors = [abs(sum(summaries[i][key] for i in selected) / totals[key] - config.test_fraction)
                  for key in metrics[1:] if totals[key]]
        missing = 0
        for sets, shared in ((family_sets, shared_families), (angle_sets, shared_angles)):
            for side in (selected_set, other):
                missing += len(shared - set().union(*(sets[i] for i in side)))
        return (round(player_error, 12), missing, round(sum(errors), 12), tuple(sorted(rank[i] for i in selected)))

    if len(groups) <= 16:
        candidates = itertools.chain.from_iterable(itertools.combinations(order, n) for n in range(1, len(groups)))
    else:
        # Bounded seeded search for larger collections; every proposed split preserves the groups.
        orders = [order.copy()]
        for _ in range(63):
            shuffled = order.copy()
            rng.shuffle(shuffled)
            orders.append(shuffled)
        candidates = (tuple(sequence[:n]) for sequence in orders for n in range(1, len(groups)))
    return min(candidates, key=score)


def split_dataset(dataset, config):
    groups = components(dataset)
    if len(groups) < 2:
        raise ValueError('Need at least two independent eligible player/source groups for a nonempty split')
    test = set(choose_test_groups(groups, config))
    rows = [dict(dataset_version=dataset.version, recording_id=entry.recording.recording_id,
                 player_id=entry.recording.player_id, source_group_id=entry.recording.source_group_id,
                 split='test' if i in test else 'development')
            for i, group in enumerate(groups) for entry in group]
    rows.sort(key=lambda row: row['recording_id'])
    validate_assignments(dataset, rows, dataset.fingerprint)
    return rows


def validate_assignments(dataset, rows, expected_fingerprint):
    if dataset.fingerprint != expected_fingerprint:
        raise ValueError('Stale split: input dataset fingerprint changed')
    eligible = {entry.recording.recording_id: entry.recording for entry in dataset.eligible}
    by_id = {}
    seen = {side: defaultdict(set) for side in ('development', 'test')}
    for row in rows:
        name, side = row['recording_id'], row['split']
        if name in by_id:
            raise ValueError(f'Duplicate recording assignment: {name}')
        if side not in seen or name not in eligible:
            raise ValueError(f'Invalid split assignment: {name} / {side}')
        record = eligible[name]
        if any(row[key] != getattr(record, key) for key in ('dataset_version', 'player_id', 'source_group_id')):
            raise ValueError(f'Split assignment metadata mismatch: {name}')
        by_id[name] = side
        for key in ('player_id', 'source_group_id', 'sha256'):
            seen[side][key].add(identity(record, key))
    if set(by_id) != set(eligible):
        raise ValueError(f'Missing eligible recording assignments: {sorted(set(eligible) - set(by_id))}')
    if set(by_id.values()) != set(seen):
        raise ValueError('Development and test must both be nonempty')
    for key in ('player_id', 'source_group_id', 'sha256'):
        shared = seen['development'][key] & seen['test'][key]
        if shared:
            raise ValueError(f'Leakage in {key}: {sorted(shared)}')
    for group in components(dataset):
        if len({by_id[entry.recording.recording_id] for entry in group}) > 1:
            raise ValueError('Leakage through a linked player/source group')


def write_csv(path, columns, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def interval_rows(entries, kind):
    for entry in entries:
        for item in entry.tables[kind]:
            row = dict(recording_id=entry.recording.recording_id, start_frame=item.start_frame,
                       end_frame=item.end_frame, start_time_s=entry.timeline.boundary_time(item.start_frame),
                       end_time_s=entry.timeline.boundary_time(item.end_frame))
            if kind == 'strokes':
                row['stroke_type'] = item.stroke_type
            yield row


def mapping_rows(entries):
    for entry in entries:
        count = entry.recording.frame_count
        for frame in range(count + 1):
            yield dict(recording_id=entry.recording.recording_id, frame_index=frame,
                       presentation_time_s=entry.timeline.boundary_time(frame), is_end_boundary=frame == count)


def split_summary(dataset, assignments):
    by_id = {entry.recording.recording_id: entry for entry in dataset.eligible}
    summaries = {side: coverage([by_id[row['recording_id']] for row in assignments if row['split'] == side])
                 for side in ('development', 'test')}
    summaries['ineligible'] = {record: item['reasons'] for record, item in dataset.evidence.items() if item['reasons']}
    return summaries


def generate(collection_root, dataset, config, *, freeze=False):
    output = Path(collection_root).resolve() / 'datasets' / dataset.version / 'splits'
    if output.exists():
        manifest = output / 'split_manifest.json'
        existing = json.loads(manifest.read_text(encoding='utf-8')) if manifest.is_file() else {}
        if existing.get('frozen'):
            raise ValueError(f'Frozen split already exists: {output}')
        if existing.get('dataset_fingerprint') != dataset.fingerprint or fingerprint(existing.get('config')) != fingerprint(asdict(config)):
            raise ValueError(f'Existing split is stale or has different configuration: {output}')
        raise ValueError(f'Split already exists: {output}. Validate it or select a new dataset version')

    assignments = split_dataset(dataset, config)
    summary = split_summary(dataset, assignments)
    entries = sorted(dataset.eligible, key=lambda entry: entry.recording.recording_id)
    with TemporaryDirectory(prefix='.d2-', dir=output.parent) as temp:
        stage = Path(temp) / 'splits'
        stage.mkdir()
        write_csv(stage / 'recordings.csv', [field.name for field in fields(Recording)],
                  (asdict(entry.recording) for entry in entries))
        for kind, name in TABLES.items():
            columns = INTERVAL_FIELDS + (['stroke_type'] if kind == 'strokes' else [])
            write_csv(stage / name, columns, interval_rows(entries, kind))
        write_csv(stage / 'frame_timestamps.csv', ['recording_id', 'frame_index', 'presentation_time_s', 'is_end_boundary'],
                  mapping_rows(entries))
        write_csv(stage / 'split_assignments.csv', ASSIGNMENT_FIELDS, assignments)
        (stage / 'split_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        manifest = dict(schema_version=SCHEMA_VERSION, algorithm_version=ALGORITHM_VERSION,
                        dataset_version=dataset.version, dataset_fingerprint=dataset.fingerprint,
                        inputs=dataset.evidence, config=asdict(config), frozen=freeze,
                        development_players=sorted({row['player_id'] for row in assignments if row['split'] == 'development'}),
                        held_out_players=sorted({row['player_id'] for row in assignments if row['split'] == 'test'}),
                        artifact_sha256={name: source_sha256(stage / name) for name in ARTIFACTS})
        manifest['split_fingerprint'] = fingerprint(manifest)
        (stage / 'split_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        stage.rename(output)
    return output, summary


def read_split_artifacts(output):
    manifest = json.loads((output / 'split_manifest.json').read_text(encoding='utf-8'))
    checksum = manifest.pop('split_fingerprint')
    if checksum != fingerprint(manifest):
        raise ValueError('Split manifest fingerprint mismatch')
    if manifest['schema_version'] != SCHEMA_VERSION or manifest['algorithm_version'] != ALGORITHM_VERSION:
        raise ValueError('Split version or schema differs from the current dataset')
    if set(manifest['artifact_sha256']) != set(ARTIFACTS):
        raise ValueError('Split manifest artifact list differs from the schema')
    for name, expected in manifest['artifact_sha256'].items():
        if source_sha256(output / name) != expected:
            raise ValueError(f'Split artifact checksum mismatch: {name}')
    with (output / 'split_assignments.csv').open(encoding='utf-8', newline='') as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ASSIGNMENT_FIELDS:
            raise ValueError('Unexpected split assignment columns')
        rows = list(reader)
    return dict(manifest, split_fingerprint=checksum), rows


def validate_split(output, dataset, expected_config=None):
    manifest, rows = read_split_artifacts(output)
    if manifest['dataset_version'] != dataset.version:
        raise ValueError('Split version or schema differs from the current dataset')
    if manifest['inputs'] != dataset.evidence or manifest['dataset_fingerprint'] != dataset.fingerprint:
        raise ValueError('Stale split: input dataset fingerprint changed')
    config = SplitConfig(**manifest['config'])
    if expected_config and any(getattr(config, key) != value for key, value in expected_config.items()):
        raise ValueError('Stale split: requested configuration differs from the split manifest')
    validate_assignments(dataset, rows, manifest['dataset_fingerprint'])
    for side, key in (('development', 'development_players'), ('test', 'held_out_players')):
        if manifest[key] != sorted({row['player_id'] for row in rows if row['split'] == side}):
            raise ValueError(f'Split manifest player list disagrees with {side} assignments')
    if config.held_out_players and set(config.held_out_players) != {player.casefold() for player in manifest['held_out_players']}:
        raise ValueError('Split does not match the explicitly held-out players')
    return split_summary(dataset, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('generate', 'validate'))
    parser.add_argument('--collection-root', required=True, type=Path)
    parser.add_argument('--dataset-version', required=True)
    parser.add_argument('--ffprobe', default=shutil.which('ffprobe') or 'ffprobe')
    parser.add_argument('--test-fraction', type=float)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--held-out-player', action='append', help='Repeat for every explicitly held-out player')
    parser.add_argument('--freeze', action='store_true', help='Mark a newly generated split frozen')
    args = parser.parse_args()
    try:
        if args.freeze and args.action != 'generate':
            raise ValueError('--freeze applies only to generation')
        dataset = load_dataset(args.collection_root, args.dataset_version, args.ffprobe)
        ineligible = {key: item['reasons'] for key, item in dataset.evidence.items() if item['reasons']}
        if ineligible:
            print(json.dumps({'ineligible': ineligible}), file=sys.stderr)
        options = {key: value for key, value in (('test_fraction', args.test_fraction), ('seed', args.seed),
                                                ('held_out_players', args.held_out_player)) if value is not None}
        config = SplitConfig(**options)
        if args.action == 'generate':
            output, summary = generate(args.collection_root, dataset, config, freeze=args.freeze)
        else:
            output = args.collection_root / 'datasets' / dataset.version / 'splits'
            summary = validate_split(output, dataset, {key: getattr(config, key) for key in options})
        print(json.dumps({'path': str(output), **summary}, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
