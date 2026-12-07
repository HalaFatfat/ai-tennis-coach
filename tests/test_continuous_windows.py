import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from data_pipeline.clean import JOINT_IDS, clean_landmarks
from demo.annotation_session import AnnotationSession, Interval, Recording, VideoTimeline, probe_video, recording_for
from detector import dataset, window_pipeline
from detector.continuous import PreprocessConfig, extract_continuous, media_timestamps, preprocess_continuous
from detector.dataset import DatasetEntry
from detector.make_windows import WindowConfig, build_windows, load_window_bundle
from detector.split_dataset import SplitConfig, generate


def raw_poses(pts, *, missing=(), cuts=(), end=None):
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    arr = np.ones((n, 33, 3), dtype=np.float32) * 0.5
    arr[:, [11, 12], 1] = 0.25
    arr[:, 15, 0] += np.arange(n) / 100
    visible = np.ones((n, 33), dtype=np.float32)
    detected = np.ones(n, dtype=bool)
    for frame in missing:
        arr[frame], visible[frame], detected[frame] = np.nan, 0, False
    return dict(source_pts=pts, source_frames=np.arange(n), source_end=np.array(end if end is not None else pts[-1] + .1),
                raw_landmarks=arr, visibility=visible, detected=detected, cut_frames=np.array(cuts, dtype=int),
                image_size=np.array([640, 480]), mediapipe_ms=media_timestamps(pts))


def entry_for(raw, *, reviewed=None, excluded=(), strokes=()):
    n = len(raw['source_pts'])
    timeline = VideoTimeline(tuple(raw['source_pts']), float(raw['source_end']), 10.0)
    record = Recording('v0_pilot', 'R1', 'raw/R1.mp4', 'P1', 'side', 'unknown', 'S1', 'confirmed',
                       10, n, 'hash', timeline.fingerprint)
    return DatasetEntry(record, timeline, dict(reviewed=[Interval(0, n)] if reviewed is None else list(reviewed),
                                              excluded=list(excluded), strokes=list(strokes)), [])


def test_vfr_nonzero_pts_and_deterministic_mapping():
    raw = raw_poses([2, 2.04, 2.09, 2.16, 2.21, 2.31], end=2.4)
    out = preprocess_continuous(raw, PreprocessConfig(20))
    assert out['timestamps'][:4] == pytest.approx([2, 2.05, 2.10, 2.15])
    assert out['source_left'][:4].tolist() == [0, 1, 2, 2]
    assert out['source_right'][:4].tolist() == [0, 2, 3, 3]
    assert out['source_pts'].tolist() == raw['source_pts'].tolist()
    assert media_timestamps(np.array([2.0, 2.0001, 2.0002, 2.006])).tolist() == [0, 1, 2, 6]


def test_normalization_matches_part_a_with_one_aspect_correction():
    raw = raw_poses(np.arange(8) / 10)
    raw['image_size'] = np.array([1920, 1080])
    raw['raw_landmarks'][:, 15, 2] = 0.65
    corrected = raw['raw_landmarks'].copy()
    corrected[..., [0, 2]] *= (1920 / 1080) / (640 / 480)
    expected, _, _ = clean_landmarks(corrected, raw['visibility'])
    result = preprocess_continuous(raw, PreprocessConfig(10))
    np.testing.assert_array_equal(result['joint_ids'], JOINT_IDS)
    np.testing.assert_allclose(result['landmarks'], expected, atol=1e-6)
    np.testing.assert_allclose(result['landmarks'][:, [13, 14]].mean(axis=1), 0, atol=1e-6)
    np.testing.assert_allclose(result['landmarks'][3, 5], [0.16, 0, 0.8], atol=1e-6)


def test_short_and_long_pose_loss_respect_barriers():
    raw = raw_poses(np.arange(20) / 10, missing=(2, 7, 8, 9, 10, 14))
    adjusted = preprocess_continuous(raw, PreprocessConfig(10), excluded=[Interval(13, 15)])
    assert not raw['detected'][2] and adjusted['valid'][2].all()
    assert not adjusted['valid'][7:11].any()
    assert not adjusted['valid'][13:15].any()
    assert adjusted['span_id'][6] != adjusted['span_id'][11]
    assert adjusted['span_id'][12] != adjusted['span_id'][15]


def test_no_smoothing_or_interpolation_across_cut_or_exclusion():
    config = PreprocessConfig(10)
    one = raw_poses(np.arange(12) / 10, cuts=(6,))
    two = raw_poses(np.arange(12) / 10, cuts=(6,))
    two['raw_landmarks'][6:, 15, 0] += 10
    a, b = (preprocess_continuous(raw, config) for raw in (one, two))
    np.testing.assert_equal(a['landmarks'][:6], b['landmarks'][:6])
    assert a['span_id'][5] != a['span_id'][6]
    one['raw_landmarks'][5, 15] = np.nan
    excluded = preprocess_continuous(one, config, excluded=(Interval(6, 7),))
    assert not excluded['valid'][5, 5] and not excluded['valid'][6].any()


def test_labels_half_open_ambiguous_and_deterministic():
    raw = raw_poses(np.arange(30) / 10)
    entry = entry_for(raw, strokes=[Interval(5, 10, 'serve'), Interval(13, 14, 'forehand')])
    out = preprocess_continuous(raw, PreprocessConfig(10))
    config = WindowConfig(.5, .5, .5)
    tensors, rows, counts = build_windows(entry, out, 'split', config)
    assert counts == {'positive': 1, 'negative': 4, 'ambiguous': 1}
    assert rows[0]['resampled_end'] == rows[1]['resampled_start'] == 5
    assert rows[0]['overlap_fraction'] == 0 and rows[1]['stroke_family'] == 'serve'
    assert tensors['landmarks'].shape == (5, 5, 23, 3)
    assert tensors['valid'].shape == (5, 5, 23)
    assert tensors['timestamps'].shape == (5, 5)
    for key, value in build_windows(entry, out, 'split', config)[0].items():
        np.testing.assert_equal(tensors[key], value)


def test_multistroke_and_quality_exclusions():
    raw = raw_poses(np.arange(40) / 10, cuts=(32,))
    entry = entry_for(raw, reviewed=[Interval(0, 15), Interval(20, 40)], excluded=[Interval(20, 25)],
                      strokes=[Interval(0, 2, 'serve'), Interval(2, 4, 'serve')])
    out = preprocess_continuous(raw, PreprocessConfig(10), excluded=entry.tables['excluded'])
    out['valid'][10, 5] = False
    out['landmarks'][10, 5] = np.nan
    _, rows, counts = build_windows(entry, out, 'split', WindowConfig(.5, .5))
    assert rows[0]['label'] == 1 and rows[0]['stroke_family'] == '' and len(rows[0]['contributing_strokes']) == 2
    assert counts['landmark_quality'] == counts['excluded'] == counts['unreviewed'] == 1
    assert counts['discontinuity_or_missing_span'] == 1
    assert WindowConfig().grid(18)['stride_samples'] == 5
    assert WindowConfig(.7, .31).grid(10)['window_samples'] == 7


@pytest.fixture
def split_fixture(tmp_path, monkeypatch):
    root = tmp_path / 'collection'
    raw_dir = root / 'raw'
    raw_dir.mkdir(parents=True)
    raw = raw_poses(np.arange(30) / 10)
    timeline = entry_for(raw).timeline
    probes, extracted = [], []

    def probe(path, ffprobe):
        probes.append(path.name)
        return timeline

    def extract(path, timeline, model, **kwargs):
        extracted.append(path.name)
        return raw

    monkeypatch.setattr(dataset, 'probe_video', probe)
    monkeypatch.setattr(window_pipeline, 'extract_continuous', extract)
    model = tmp_path / 'synthetic-model'
    model.write_bytes(b'fixture only')

    def setup(version, strokes):
        for name in ['P1', 'P2']:
            path = raw_dir / f'{version}-{name}.mp4'
            path.write_bytes(path.name.encode())
            record = recording_for(path, root, version, name, timeline, player_id=name, source_group_id=name,
                                   reuse_permission='confirmed')
            folder = root / 'datasets' / version / 'annotations' / name
            session = AnnotationSession(folder, record, timeline)
            session.change('reviewed', Interval(0, 30))
            for stroke in strokes:
                session.change('strokes', stroke)
            session.export_csv()
        loaded = dataset.load_dataset(root, version)
        generate(root, loaded, SplitConfig(held_out_players=('P2',)))
        probes.clear()

    def run(version='v0_pilot', name='test-run', window=WindowConfig(.5, .5), action='all'):
        return window_pipeline.run_pipeline(root, version, name, 'mock', model, PreprocessConfig(10), window, {}, action)

    return root, setup, run, probes, extracted


def test_pipeline_reproducibility_reuse_and_heldout_isolation(split_fixture):
    root, setup, run, probes, extracted = split_fixture
    setup('v0_pilot', [Interval(5, 10, 'serve'), Interval(13, 14, 'forehand')])
    held_out = root / 'raw' / 'v0_pilot-P2.mp4'
    held_out.unlink()  # D3 must use only the validated D2 snapshot for held-out metadata.
    first = run()
    assert first['quality']['class_distribution'] == {'positive': 1, 'negative': 4}
    assert first['quality']['ambiguous_windows'] == 1
    assert probes == extracted == ['v0_pilot-P1.mp4']
    assert first['quality']['held_out_metadata'][0]['recording_id'] == 'P2'
    tensors, metadata = load_window_bundle(first['path'])
    assert tensors['landmarks'].shape == (5, 5, 23, 3)
    assert {row['recording_id'] for row in metadata} == {'P1'}
    second = run()
    assert second['raw_reused'] and second['processed_reused'] and second['windows_reused']
    assert extracted == ['v0_pilot-P1.mp4']
    other = run(name='another')
    for filename in ('windows.npz', 'windows.csv', 'quality.json', 'manifest.json'):
        assert (Path(first['path']) / filename).read_bytes() == (Path(other['path']) / filename).read_bytes()
    with pytest.raises(ValueError, match='Stale artifacts'):
        run(window=WindowConfig(1, .5))
    setup('v1_final', [])
    final = run('v1_final')
    assert final['path'] != first['path'] and final['quality']['warnings'] == ['No eligible positive windows']
    assert run(action='validate')['windows_reused']


def test_empty_negative_and_split_staleness(split_fixture):
    root, setup, run, _, _ = split_fixture
    setup('v0_pilot', [Interval(0, 30, 'serve')])
    assert run()['quality']['warnings'] == ['No eligible negative windows']
    folder = root / 'datasets/v0_pilot/annotations/P1'
    path = folder / 'strokes.csv'
    path.write_text(path.read_text().replace('serve', 'backhand'))
    with pytest.raises(ValueError, match='Stale or invalid D2 development'):
        run(action='validate')


def test_independent_stages_and_corrupt_artifact_detection(split_fixture):
    root, setup, run, _, extracted = split_fixture
    setup('v0_pilot', [])
    assert run(action='extract') == {'raw_reused': False}
    assert run(action='preprocess') == {'raw_reused': True, 'processed_reused': False}
    result = run(action='windows')
    assert result['windows_reused'] is False and extracted == ['v0_pilot-P1.mp4']
    (Path(result['path']) / 'windows.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='Artifact checksum mismatch'):
        run(action='report')
    (root.parent / 'synthetic-model').write_bytes(b'changed model')
    with pytest.raises(ValueError, match='Stale artifacts'):
        run(action='extract')


def test_mediapipe_real_decoder_on_disposable_vfr(tmp_path):
    root = Path(__file__).resolve().parents[1]
    binpath = next((root / '.venv/tools/ffmpeg').glob('*/bin'), None)
    model = root.parent / 'AI-Tennis-Coach-Data/models/pose_landmarker_lite.task'
    if binpath is None or not model.is_file():
        pytest.skip('Local FFmpeg tools or MediaPipe pose model unavailable')
    path = tmp_path / 'blank.mp4'
    subprocess.run([binpath / 'ffmpeg.exe', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                    'color=blue:size=320x240:rate=20:duration=0.5', '-vf', 'setpts=PTS+floor(N/3)+3',
                    '-fps_mode', 'passthrough', '-c:v', 'libx264', path], check=True)
    timeline = probe_video(path, binpath / 'ffprobe.exe')
    result = extract_continuous(path, timeline, model)
    assert timeline.timestamps[0] > 0 and len(set(np.round(np.diff(timeline.timestamps), 3))) > 1
    assert result['source_pts'].tolist() == list(timeline.timestamps)
    assert result['source_frames'].tolist() == list(range(10))
    assert np.all(np.diff(result['mediapipe_ms']) > 0)
    assert not result['detected'].any() and np.isnan(result['raw_landmarks']).all()


def test_cli_all_with_real_vfr_and_no_detectable_pose(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    binpath = next((repo / '.venv/tools/ffmpeg').glob('*/bin'), None)
    model = repo.parent / 'AI-Tennis-Coach-Data/models/pose_landmarker_lite.task'
    if binpath is None or not model.is_file():
        pytest.skip('Local FFmpeg tools or MediaPipe pose model unavailable')
    ffprobe = binpath / 'ffprobe.exe'
    root = tmp_path / 'collection'
    raw = root / 'raw'
    raw.mkdir(parents=True)
    for name, color in [('P1', 'blue'), ('P2', 'red')]:
        path = raw / f'{name}.mp4'
        subprocess.run([binpath / 'ffmpeg.exe', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                        f'color={color}:size=320x240:rate=20:duration=1', '-vf', 'setpts=PTS+floor(N/3)+3',
                        '-fps_mode', 'passthrough', '-c:v', 'libx264', path], check=True)
        timeline = probe_video(path, ffprobe)
        record = recording_for(path, root, 'v0_pilot', name, timeline, player_id=name, source_group_id=name,
                               reuse_permission='confirmed')
        session = AnnotationSession(root / 'datasets/v0_pilot/annotations' / name, record, timeline)
        session.change('reviewed', Interval(0, record.frame_count))
        session.export_csv()
    split = dataset.load_dataset(root, 'v0_pilot', ffprobe)
    generate(root, split, SplitConfig(held_out_players=('P2',)))
    (raw / 'P2.mp4').unlink()
    command = [sys.executable, '-B', '-m', 'detector.window_pipeline', 'all', '--collection-root', root,
               '--dataset-version', 'v0_pilot', '--ffprobe', ffprobe, '--pose-model', model]
    result = subprocess.run(command, cwd=repo, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report['quality']['development_recordings'] == 1
    assert report['quality']['per_recording']['P1']['pose_frames'] == 0
    assert report['quality']['warnings'] == ['No eligible positive windows', 'No eligible negative windows']
    tensors, rows = load_window_bundle(report['path'])
    assert tensors['landmarks'].shape == (0, 18, 23, 3) and rows == []
    command[4] = 'validate'
    assert json.loads(subprocess.check_output(command, cwd=repo, text=True))['windows_reused']
