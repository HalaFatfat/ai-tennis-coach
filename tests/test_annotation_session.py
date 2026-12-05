import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from demo.annotation_session import (
    AnnotationSession, Interval, Recording, VideoTimeline, consolidate_recordings, probe_video, recording_for,
    session_directory,
)


@pytest.fixture
def session(tmp_path):
    timeline = VideoTimeline((1.0, 1.03, 1.09, 1.12, 1.18, 1.22), 1.25, 24.0)
    recording = Recording('v0_pilot', 'C02', 'raw/source.mp4', 'unknown', 'oblique', 'unknown',
                          'unknown', 'pending', 24.0, 6, 'source-hash', timeline.fingerprint)
    return AnnotationSession(tmp_path, recording, timeline)


def test_probe_uses_frame_pts_and_source_end(monkeypatch):
    data = {'streams': [{'time_base': '1/1000', 'avg_frame_rate': '25/1',
                         'start_pts': 100, 'duration_ts': 155}],
            'frames': [{'best_effort_timestamp': tick} for tick in (100, 120, 215)]}
    monkeypatch.setattr('demo.annotation_session.subprocess.run',
                        lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps(data), stderr=''))
    timeline = probe_video('source.mp4', 'ffprobe')
    assert timeline.timestamps == (0.100, 0.120, 0.215)
    assert timeline.boundary_time(3) == 0.255
    assert [timeline.frame_at(t) for t in (0.119, 0.120, 0.210, 0.215)] == [0, 1, 1, 2]


def test_reject_non_increasing_timestamps():
    with pytest.raises(ValueError, match='strictly increasing'):
        VideoTimeline((0, 0, 0.04), 0.08, 25)


@pytest.mark.parametrize('frames', [[{}], [{'best_effort_timestamp': 'N/A'}], [{'best_effort_timestamp': 100}]])
def test_probe_rejects_missing_pts_or_final_boundary(monkeypatch, frames):
    data = {'streams': [{'time_base': '1/1000', 'avg_frame_rate': '25/1'}], 'frames': frames}
    monkeypatch.setattr('demo.annotation_session.subprocess.run',
                        lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps(data), stderr=''))
    with pytest.raises(ValueError):
        probe_video('source.mp4', 'ffprobe')


def test_versioned_session_path(tmp_path):
    for version in ('v0_pilot', 'v1_final'):
        assert session_directory(tmp_path, version, 'C02') == tmp_path / 'datasets' / version / 'annotations' / 'C02'
    with pytest.raises(ValueError, match='Dataset version'):
        session_directory(tmp_path, '../other', 'C02')


@pytest.mark.parametrize('item', [Interval(-1, 1, 'serve'), Interval(1, 1, 'serve'),
                                  Interval(1, 7, 'serve'), Interval(0, 1, 'lob')])
def test_invalid_intervals_do_not_change_state(session, item):
    with pytest.raises(ValueError):
        session.change('strokes', item)
    assert session.tables['strokes'] == []
    assert not session.recovery_path.exists()


def test_half_open_edit_delete_and_recover(session):
    session.change('strokes', Interval(0, 2, 'forehand'))
    session.change('strokes', Interval(2, 3, 'backhand'))
    session.change('strokes', Interval(2, 4, 'backhand'), index=1, frame=5)
    session.change('strokes', index=0)
    recovered = AnnotationSession(session.folder, session.recording, session.timeline)
    assert recovered.restore()
    assert recovered.tables['strokes'] == [Interval(2, 4, 'backhand')]
    assert recovered.frame == 5


def test_overlaps_and_exclusion_rules(session):
    session.change('reviewed', Interval(0, 6))
    session.change('excluded', Interval(2, 4))
    session.change('strokes', Interval(0, 2, 'serve'))
    for kind, item in [('strokes', Interval(1, 2, 'serve')), ('strokes', Interval(3, 5, 'smash')),
                       ('reviewed', Interval(1, 2)), ('excluded', Interval(1, 2)),
                       ('excluded', Interval(3, 5))]:
        with pytest.raises(ValueError, match='overlap|Overlapping'):
            session.change(kind, item)
    assert session.tables['excluded'] == [Interval(2, 4)]


def test_csv_roundtrip_and_no_implicit_review(session, tmp_path):
    session.change('strokes', Interval(4, 6, 'smash'))
    session.change('excluded', Interval(0, 1))
    with pytest.raises(ValueError, match='reviewed coverage'):
        session.export_csv()
    assert not list(session.folder.glob('*.csv'))
    session.change('reviewed', Interval(4, 5))
    session.change('reviewed', Interval(5, 6))
    session.export_csv()
    with (session.folder / 'reviewed_intervals.csv').open(newline='') as file:
        assert [row['start_frame'] for row in csv.DictReader(file)] == ['4', '5']
    with (session.folder / 'strokes.csv').open(newline='') as file:
        stroke, = csv.DictReader(file)
    assert (stroke['start_time_s'], stroke['end_time_s']) == ('1.18', '1.25')
    target = AnnotationSession(tmp_path / 'reload', session.recording, session.timeline)
    target.reload_csv(session.folder)
    assert target.tables == session.tables


def test_csv_rejects_wrong_timestamp_without_replacing_state(session):
    session.change('strokes', Interval(4, 6, 'smash'))
    session.change('reviewed', Interval(4, 6))
    session.export_csv()
    path = session.folder / 'strokes.csv'
    path.write_text(path.read_text().replace('1.18', '1.19'))
    state = session.recovery_path.read_bytes()
    with pytest.raises(ValueError, match='Timestamp'):
        session.reload_csv()
    assert session.recovery_path.read_bytes() == state


def test_recovery_rejects_another_recording(session):
    session.save()
    another = replace(session.recording, sha256='different-hash')
    with pytest.raises(ValueError, match='different recording'):
        AnnotationSession(session.folder, another, session.timeline).restore()


def test_same_path_replacement_and_version_cannot_reuse_annotations(tmp_path, session):
    raw = tmp_path / 'raw'
    raw.mkdir()
    path = raw / 'source.mp4'
    path.write_bytes(b'original data')
    initial = recording_for(path, tmp_path, 'v0_pilot', 'C02', session.timeline)
    assert initial.video_path == 'raw/source.mp4'
    assert initial.player_id == initial.source_url == initial.source_group_id == initial.camera_angle == 'unknown'
    original = AnnotationSession(tmp_path / 'session', initial, session.timeline)
    original.change('strokes', Interval(1, 3, 'backhand'))
    original.change('reviewed', Interval(0, 4))
    original.export_csv()
    saved = original.recovery_path.read_bytes()
    other_version = replace(initial, dataset_version='v1_final')
    with pytest.raises(ValueError, match='version'):
        AnnotationSession(original.folder, other_version, session.timeline).restore()
    path.write_bytes(b'modified data')
    changed = recording_for(path, tmp_path, 'v0_pilot', 'C02', session.timeline)
    assert changed.sha256 != initial.sha256
    new = AnnotationSession(original.folder, changed, session.timeline)
    with pytest.raises(ValueError, match='different recording'):
        new.restore()
    with pytest.raises(ValueError, match='metadata'):
        new.reload_csv()
    assert original.recovery_path.read_bytes() == saved


def test_reject_changed_timestamp_mapping(session):
    session.save()
    changed = replace(session.timeline, timestamps=(1.0, 1.03, 1.08, 1.12, 1.18, 1.22))
    with pytest.raises(ValueError, match='mapping disagree'):
        AnnotationSession(session.folder, session.recording, changed)
    record = replace(session.recording, timeline_sha256=changed.fingerprint)
    with pytest.raises(ValueError, match='timeline'):
        AnnotationSession(session.folder, record, changed).restore()


def test_manifest_deduplication_and_conflicts(session):
    first = session.recording
    other = replace(first, recording_id='C04', video_path='raw/other.mp4', sha256='other-hash')
    assert consolidate_recordings([other, first, first]) == [first, other]
    for conflicting in (replace(first, player_id='different'), replace(first, recording_id='duplicate'),
                        replace(other, video_path=first.video_path), replace(first, dataset_version='v1_final')):
        with pytest.raises(ValueError):
            consolidate_recordings([first, conflicting])


def test_autosave_replace_failure_preserves_previous_state(session, monkeypatch):
    session.change('strokes', Interval(0, 2, 'forehand'))
    saved = session.recovery_path.read_bytes()

    def fail(*args):
        raise OSError('simulated replace failure')

    monkeypatch.setattr('demo.annotation_session.os.replace', fail)
    with pytest.raises(OSError, match='replace failure'):
        session.change('strokes', Interval(2, 4, 'backhand'))
    assert session.recovery_path.read_bytes() == saved
    assert session.tables['strokes'] == [Interval(0, 2, 'forehand')]


def test_writer_lock_is_exclusive_and_released(session):
    other = AnnotationSession(session.folder, session.recording, session.timeline)
    with session.writer_lock():
        with pytest.raises(ValueError, match='active writer'):
            with other.writer_lock():
                pytest.fail('Second session acquired lock')
    with other.writer_lock():
        other.save()
