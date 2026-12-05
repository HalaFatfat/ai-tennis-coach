import csv
import json
from dataclasses import replace

import pytest

from demo.annotation_session import AnnotationSession, Interval, VideoTimeline, recording_for
from detector import dataset as reader
from detector.split_dataset import (
    SplitConfig, generate, split_dataset, split_summary, validate_assignments, validate_split,
)


@pytest.fixture
def collection(tmp_path, monkeypatch):
    raw = tmp_path / 'raw'
    raw.mkdir()
    timeline = VideoTimeline((0.0, 0.05, 0.15, 0.2, 0.32, 0.36), 0.41, 15.0)
    monkeypatch.setattr(reader, 'probe_video', lambda path, ffprobe: timeline)

    def add(name, player, source, *, version='v0_pilot', angle='side', permission='confirmed',
            family='forehand', video_content=None, reviewed=True):
        video = raw / f'{version}-{name}.mp4'
        video.write_bytes(name.encode() if video_content is None else video_content)
        record = recording_for(video, tmp_path, version, name, timeline, player_id=player,
                               camera_angle=angle, source_group_id=source, reuse_permission=permission)
        folder = tmp_path / 'datasets' / version / 'annotations' / name
        session = AnnotationSession(folder, record, timeline)
        if reviewed:
            session.change('reviewed', Interval(0, 4))
            if family:
                session.change('strokes', Interval(1, 2, family))
        session.change('excluded', Interval(3, 4))
        session.export_csv()
        return session

    return tmp_path, add


def trio(collection):
    root, add = collection
    a = add('R1', 'P1', 'session-a', angle='rear')
    add('R2', 'P1', 'session-a', angle='side')
    add('R3', 'P2', 'session-b', family='serve')
    add('R4', 'P3', 'session-c', angle='rear')
    return root, a


def test_three_players_reproducible_balanced_split(collection):
    root, _ = trio(collection)
    dataset = reader.load_dataset(root, 'v0_pilot')
    config = SplitConfig(seed=19)
    rows = split_dataset(dataset, config)
    assert rows == split_dataset(reader.load_dataset(root, 'v0_pilot'), config)
    assert len({r['player_id'] for r in rows if r['split'] == 'test'}) == 1
    assert rows[0]['split'] == rows[1]['split']  # Two views of P1.
    summary = split_summary(dataset, rows)
    assert 'smash' in summary['test']['missing_stroke_families']
    assert sum(s['eligible_non_stroke_seconds'] for k, s in summary.items() if k != 'ineligible') == pytest.approx(0.4)


def test_transitive_links_and_explicit_players(collection):
    root, add = collection
    add('R1', 'P1', 'source-a')
    add('R2', 'P1', 'source-b')
    add('R3', 'P2', 'source-b')
    add('R4', 'P3', 'source-c')
    dataset = reader.load_dataset(root, 'v0_pilot')
    rows = split_dataset(dataset, SplitConfig(held_out_players=('P1', 'P2')))
    assert [row['split'] for row in rows] == ['test', 'test', 'test', 'development']
    with pytest.raises(ValueError, match='linked players'):
        split_dataset(dataset, SplitConfig(held_out_players=('P1',)))
    with pytest.raises(ValueError, match='no eligible recordings'):
        split_dataset(dataset, SplitConfig(held_out_players=('P9',)))


def test_ineligible_bridge_keeps_related_eligible_recordings_together(collection):
    root, add = collection
    add('R1', 'P1', 'source-a')
    add('R2', 'P1', 'source-b', permission='pending')
    add('R3', 'P2', 'source-b')
    add('R4', 'P3', 'source-c')
    dataset = reader.load_dataset(root, 'v0_pilot')
    rows = split_dataset(dataset, SplitConfig(held_out_players=('P3',)))
    rows[0]['split'] = 'test'
    with pytest.raises(ValueError, match='linked player/source'):
        validate_assignments(dataset, rows, dataset.fingerprint)


def test_missing_metadata_and_review_report_exact_reasons(collection):
    root, add = collection
    add('R1', '', 'unknown', permission='pending', reviewed=False)
    dataset = reader.load_dataset(root, 'v0_pilot')
    assert dataset.eligible == []
    assert dataset.entries[0].reasons == ['verified player ID missing',
                                          "reuse permission is 'pending', expected confirmed",
                                          'source group ID missing', 'no eligible reviewed footage after exclusions']


def test_duplicate_recordings_csv_id_and_conflicting_metadata(collection):
    root, add = collection
    session = add('R1', 'P1', 'session-a')
    path = session.folder / 'recordings.csv'
    data = path.read_text()
    path.write_text(data + data.splitlines()[1] + '\n')
    with pytest.raises(ValueError, match='exactly one'):
        reader.load_dataset(root, 'v0_pilot')
    path.write_text(data.replace(',P1,', ',P2,'))
    dataset = reader.load_dataset(root, 'v0_pilot')
    assert 'different recording' in dataset.entries[0].reasons[0]


def test_duplicate_source_content_rejected(collection):
    root, add = collection
    add('R1', 'P1', 'session-a', video_content=b'same')
    add('R2', 'P2', 'session-b', video_content=b'same')
    with pytest.raises(ValueError, match='duplicate recording identity'):
        reader.load_dataset(root, 'v0_pilot')


def test_impossible_split(collection):
    root, add = collection
    add('R1', 'P1', 'same')
    add('R2', 'P2', 'same')
    dataset = reader.load_dataset(root, 'v0_pilot')
    with pytest.raises(ValueError, match='two independent'):
        split_dataset(dataset, SplitConfig())


def test_validator_rejects_source_group_overlap(collection):
    root, add = collection
    add('R1', 'P1', 'source-a')
    add('R2', 'P2', 'source-a')
    add('R3', 'P3', 'source-b')
    dataset = reader.load_dataset(root, 'v0_pilot')
    rows = split_dataset(dataset, SplitConfig(held_out_players=('P3',)))
    rows[0]['split'] = 'test'
    with pytest.raises(ValueError, match='Leakage in source_group_id'):
        validate_assignments(dataset, rows, dataset.fingerprint)


def test_artifacts_frozen_staleness_and_version_isolation(collection):
    root, session = trio(collection)
    _, add = collection
    add('R1', 'P1', 'final-a', version='v1_final')
    add('R2', 'P2', 'final-b', version='v1_final')
    dataset = reader.load_dataset(root, 'v0_pilot')
    config = SplitConfig(seed=7, held_out_players=('P3',))
    output, summary = generate(root, dataset, config, freeze=True)
    assert validate_split(output, dataset, {'seed': 7}) == summary
    with pytest.raises(ValueError, match='requested configuration'):
        validate_split(output, dataset, {'seed': 8})
    original_manifest = (output / 'split_manifest.json').read_bytes()
    with pytest.raises(ValueError, match='Frozen'):
        generate(root, dataset, SplitConfig(seed=8))
    assert (output / 'split_manifest.json').read_bytes() == original_manifest
    with (output / 'frame_timestamps.csv').open(newline='') as file:
        rows = [row for row in csv.DictReader(file) if row['recording_id'] == 'R1']
    assert rows[2]['presentation_time_s'] == '0.15'
    assert (rows[-1]['frame_index'], rows[-1]['is_end_boundary']) == ('6', 'True')
    final = reader.load_dataset(root, 'v1_final')
    final_output, _ = generate(root, final, SplitConfig())
    assert final_output != output
    with pytest.raises(ValueError, match='version'):
        validate_split(output, final)
    session.save(frame=2)
    assert reader.load_dataset(root, 'v0_pilot').fingerprint == dataset.fingerprint
    session.change('strokes', Interval(1, 2, 'backhand'), index=0)
    stale = reader.load_dataset(root, 'v0_pilot')
    assert any('stale CSV export' in reason for reason in stale.entries[0].reasons)
    with pytest.raises(ValueError, match='Stale split'):
        validate_split(output, stale)
    session.export_csv()
    with pytest.raises(ValueError, match='Stale split'):
        validate_split(output, reader.load_dataset(root, 'v0_pilot'))


def test_modified_source_is_ineligible(collection):
    root, session = trio(collection)
    (root / session.recording.video_path).write_bytes(b'changed')
    dataset = reader.load_dataset(root, 'v0_pilot')
    assert dataset.entries[0].reasons == ['source video checksum mismatch']


def test_validator_rejects_player_content_duplicate_and_missing_assignment(collection):
    root, _ = trio(collection)
    dataset = reader.load_dataset(root, 'v0_pilot')
    rows = split_dataset(dataset, SplitConfig(held_out_players=('P3',)))
    with pytest.raises(ValueError, match='Duplicate recording assignment'):
        validate_assignments(dataset, rows + rows[:1], dataset.fingerprint)
    with pytest.raises(ValueError, match='Missing eligible recording'):
        validate_assignments(dataset, rows[1:], dataset.fingerprint)
    rows[0]['split'] = 'test'
    with pytest.raises(ValueError, match='Leakage in player_id'):
        validate_assignments(dataset, rows, dataset.fingerprint)
    rows[0]['split'] = 'development'
    dataset.entries[-1].recording = replace(dataset.entries[-1].recording, sha256=dataset.entries[0].recording.sha256)
    with pytest.raises(ValueError, match='Leakage in sha256'):
        validate_assignments(dataset, rows, dataset.fingerprint)


def test_tampered_artifact_and_manifest_detected(collection):
    root, _ = trio(collection)
    dataset = reader.load_dataset(root, 'v0_pilot')
    output, _ = generate(root, dataset, SplitConfig())
    (output / 'strokes.csv').write_text('edited')
    with pytest.raises(ValueError, match='checksum mismatch: strokes.csv'):
        validate_split(output, dataset)
    file = output / 'split_manifest.json'
    manifest = json.loads(file.read_text())
    manifest['config']['seed'] = 100
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='manifest fingerprint mismatch'):
        validate_split(output, dataset)
