import argparse
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from demo.annotation_session import AnnotationSession, Interval, VideoTimeline, recording_for
from data_pipeline.clean import JOINT_IDS
from detector import dataset, window_pipeline
from detector.cnn_detector import CNNConfig, CNNDetector
from detector.continuous import PreprocessConfig
from detector.detector_training import (
    TrainingConfig, class_weight, development_folds, fit_cnn, load_development, select_threshold, window_metrics,
)
from detector.inference import PostprocessConfig, aggregate_scores, infer_continuous, temporal_events
from detector.make_windows import WindowConfig
from detector.motion_baseline import MotionConfig, MotionDetector, motion_scores
from detector.dataset import fingerprint
from detector.run_detector import (approve_detector, check_compatibility, configured_postprocess, infer_for_detector, load_detector,
                                   run_development, save_detector)
from detector.split_dataset import SplitConfig, generate


def test_development_grouped_folds_and_explicit_players():
    groups = [({'A', 'B', 'C'}, {'p1', 'p2'}), ({'D'}, {'p3'}), ({'E'}, {'p4'})]
    explicit = development_folds(groups, validation_players=['P1', 'P2'])
    assert explicit == [({'D', 'E'}, {'A', 'B', 'C'})]
    folds = development_folds(groups, folds=3, seed=7)
    assert folds == development_folds(groups[::-1], folds=3, seed=7)
    assert {frozenset(val) for _, val in folds} == {frozenset(names) for names, _ in groups}
    assert all(not train & val for train, val in folds)
    with pytest.raises(ValueError, match='linked'):
        development_folds(groups, validation_players=['P1'])
    with pytest.raises(ValueError, match='independent'):
        development_folds(groups[:1])


def test_motion_timestamp_handedness_and_translation():
    pts = np.array([[2, 2.1, 2.35, 2.8]])
    x = np.zeros((1, 4, 23, 3), dtype=np.float32)
    mask = np.ones(x.shape[:-1], dtype=bool)
    assert motion_scores(x, mask, pts)[0] == 0
    x[0, :, :, 0] = pts[0, :, None]  # Whole-body translation cancels.
    assert motion_scores(x, mask, pts)[0] == 0
    for wrist in (5, 6):
        moving = x.copy()
        moving[0, :, wrist, 0] += 2 * pts[0]
        assert motion_scores(moving, mask, pts)[0] == pytest.approx(1.5, abs=1e-5)


def test_motion_missing_and_cut_transitions_are_never_differenced():
    pts = np.array([[0, .1, .2, .3, .4]])
    x = np.zeros((1, 5, 23, 3), dtype=np.float32)
    x[0, 2:, 5, 0] = 100
    mask = np.ones(x.shape[:-1], dtype=bool)
    assert motion_scores(x, mask, pts, MotionConfig(min_transitions=1),
                         span_ids=np.array([[0, 0, 1, 1, 1]]))[0] == 0
    x[:, 1] = np.nan
    mask[:, 1] = False
    assert motion_scores(x, mask, pts)[0] == 0
    mask[:] = False
    assert np.isnan(motion_scores(x, mask, pts)[0])


def tensor_data(n=6, width=5):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(n, width, 23, 3)).astype(np.float32)
    mask = np.ones(x.shape[:-1], dtype=bool)
    x[:, 1, 5, :] = np.nan
    mask[:, 1, 5] = False
    pts = np.tile(np.arange(width) / 10, (n, 1))
    return dict(landmarks=x, valid=mask, timestamps=pts, labels=np.array([0, 0, 0, 1, 0, 1][:n], dtype=np.uint8))


def test_cnn_forward_backward_finite_and_configurable():
    data = tensor_data(n=2, width=7)
    model = CNNDetector(CNNConfig((8, 12), (5, 3), 0.0, True))
    x, mask, pts = (torch.from_numpy(data[key]) for key in ('landmarks', 'valid', 'timestamps'))
    logits = model(x, mask, pts)
    assert logits.shape == (2,) and model.parameter_count > 0
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1.]))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
    other = torch.where(mask[..., None], x, 10_000)
    torch.testing.assert_close(model(other, mask, pts), logits)
    with pytest.raises(ValueError, match='finite'):
        model(x, torch.ones_like(mask), pts)
    with pytest.raises(ValueError, match='Expected landmarks'):
        model(x.flatten(2), mask, pts)
    assert CNNDetector().parameter_count == 33697


def test_single_optimizer_step_and_training_only_class_weight():
    data = tensor_data()
    model = CNNDetector(CNNConfig((4,), (3,), 0.0))
    train, val = np.arange(4), np.arange(4, 6)
    before = model.classifier.weight.detach().clone()
    report = fit_cnn(model, data, train, val, TrainingConfig(epochs=1, batch_size=4, weighted_loss=True))
    assert report['positive_weight'] == class_weight(data['labels'][train]) == 3
    assert report['best_epoch'] == 1 and len(report['history']) == 1
    assert not torch.equal(before, model.classifier.weight)
    assert all(np.isfinite(report['history'][0][key]) for key in ('train_loss', 'validation_loss'))
    with pytest.raises(ValueError, match='Training windows require both'):
        fit_cnn(model, data, np.array([], dtype=int), val)
    with pytest.raises(ValueError, match='Validation windows require both'):
        fit_cnn(model, data, train, np.array([4]))


def test_threshold_selection_and_metric_definition():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.7, 0.3, 0.65])
    threshold, metrics = select_threshold(labels, scores, candidates=[0.2, 0.6, 0.7])
    assert threshold == 0.6
    assert metrics['confusion_matrix'] == [[2, 0], [0, 2]] and metrics['average_precision'] == 1
    scores = np.array([.1, .3, .4, .5])
    assert window_metrics(labels, scores, .5)['average_precision'] == pytest.approx((1 + 2 / 3) / 2)
    with pytest.raises(ValueError, match='both binary classes'):
        select_threshold(np.zeros(3, dtype=int), np.arange(3.))


@pytest.mark.parametrize('kind', ['motion', 'cnn'])
def test_checkpoint_roundtrip_and_compatibility(tmp_path, kind):
    model = MotionDetector() if kind == 'motion' else CNNDetector(CNNConfig((4,), (3,), 0.2))
    data = tensor_data()
    arrays = [data[key] for key in ('landmarks', 'valid', 'timestamps')]
    pre, win = PreprocessConfig(10.), WindowConfig(.5, .2)
    provenance = dict(dataset_version='v1_final', split_fingerprint='a' * 64, window_fingerprint='b' * 64,
                      pose_model_sha256='c' * 64, preprocessing=asdict(pre), window=asdict(win))
    folder = tmp_path / kind
    post = PostprocessConfig(.5)
    calibration = dict(scope='development_validation_windows', objective='f1', threshold=.5, window_metrics={})
    save_detector(folder, model, provenance, post, development={}, calibration=calibration, frozen=True)
    loaded, saved_post, metadata = load_detector(folder, training_provenance=provenance)
    assert saved_post == post and metadata['frozen']
    np.testing.assert_array_equal(model.score(*arrays), loaded.score(*arrays))
    with pytest.raises(ValueError, match='training provenance'):
        load_detector(folder, training_provenance=dict(provenance, window_fingerprint='d' * 64))
    with pytest.raises(ValueError, match='Incompatible preprocessing'):
        check_compatibility(metadata, preprocessing=replace(pre, fps=18), window=win, pose_model_sha256='c' * 64)
    check_compatibility(metadata, preprocessing=pre, window=win, pose_model_sha256='c' * 64)
    with pytest.raises(ValueError, match='already exists'):
        save_detector(folder, model, provenance, post, development={}, calibration=calibration)
    with pytest.raises(ValueError, match='requires an approved'):
        load_detector(folder, require_approved=True)
    original = (folder / 'manifest.json').read_bytes()
    promoted = tmp_path / 'approved'
    approved_post = PostprocessConfig(.65, .25, .3, .15, .4)
    approve_detector(folder, promoted, approved_post, basis='development_temporal')
    promoted_model, persisted, approved_metadata = load_detector(promoted, require_approved=True)
    assert persisted == approved_post and approved_metadata['approval']['parent_fingerprint'] == metadata['fingerprint']
    assert approved_metadata['provenance'] == provenance and approved_metadata['calibration'] == calibration
    assert (folder / 'manifest.json').read_bytes() == original
    result = infer_for_detector(promoted_model, continuous_fixture(), approved_metadata, preprocessing=pre, window=win,
                                pose_model_sha256='c' * 64)
    assert result['configuration']['window_threshold'] == .5
    assert result['configuration']['postprocess']['threshold'] == .65
    with pytest.raises(ValueError, match='Processing FPS'):
        infer_for_detector(promoted_model, dict(continuous_fixture(), fps=18), approved_metadata,
                           preprocessing=pre, window=win, pose_model_sha256='c' * 64)
    if kind == 'cnn':
        assert (folder / 'weights.pt').read_bytes() == (promoted / 'weights.pt').read_bytes()
        (folder / 'weights.pt').write_bytes(b'tampered')
        with pytest.raises(ValueError, match='checksum mismatch'):
            load_detector(folder)


def test_threshold_override_preserves_saved_temporal_settings():
    original = PostprocessConfig(.8, .4, .6, .25, .3)
    args = argparse.Namespace(smoothing_seconds=None, min_duration=None, merge_gap=None, release_threshold=None)
    assert configured_postprocess(args, .7, original) == replace(original, threshold=.7)


def continuous_fixture():
    pts = 3 + np.arange(12) / 10
    return dict(timestamps=pts, source_pts=np.sort(np.r_[pts, 3.15]), source_end=np.array(4.2), fps=np.array(10.),
                span_end=np.full(12, 4.2), span_id=np.zeros(12, dtype=int),
                valid=np.ones((12, 23), dtype=bool), landmarks=np.zeros((12, 23, 3), dtype=np.float32),
                joint_ids=np.asarray(JOINT_IDS))


@pytest.mark.parametrize('field,key', [('calibration', 'threshold'), ('postprocess', 'merge_gap'), ('model', 'wrist_weight')])
def test_checkpoint_rejects_missing_parameters_even_with_valid_hash(tmp_path, field, key):
    pre, win = PreprocessConfig(10.), WindowConfig(.5, .2)
    provenance = dict(dataset_version='v1_final', split_fingerprint='a' * 64, window_fingerprint='b' * 64,
                      pose_model_sha256='c' * 64, preprocessing=asdict(pre), window=asdict(win))
    calibration = dict(scope='development_validation_windows', objective='f1', threshold=.5, window_metrics={})
    save_detector(tmp_path / 'motion', MotionDetector(), provenance, PostprocessConfig(.5),
                  development={}, calibration=calibration)
    file = tmp_path / 'motion/manifest.json'
    manifest = json.loads(file.read_text())
    del manifest['fingerprint'], manifest[field][key]
    file.write_text(json.dumps(dict(manifest, fingerprint=fingerprint(manifest))))
    with pytest.raises(ValueError, match='Missing'):
        load_detector(file.parent)


def test_invalid_and_unscored_cells_cannot_be_smoothed_or_merged():
    poses = continuous_fixture()
    poses['valid'][3] = False
    scores = np.ones(12)
    scores[7] = np.nan
    config = PostprocessConfig(.3, 2, 0, 2)
    events, smoothed = temporal_events(poses, scores, config)
    assert np.isnan(smoothed[[3, 7]]).all()
    assert np.asarray(events)[:, :2] == pytest.approx(np.array([[3, 3.3], [3.4, 3.7], [3.8, 4.2]]))
    poses['valid'][:] = False
    result = infer_continuous(MotionDetector(), poses, config, WindowConfig(.3, .1))
    assert result['events'] == result['windows'] == []
    poses['joint_ids'] = poses['joint_ids'][::-1]
    with pytest.raises(ValueError, match='landmark ordering'):
        infer_continuous(MotionDetector(), poses, config)


def test_temporal_aggregation_hysteresis_duration_gap_and_invalid_span():
    scores = aggregate_scores(6, [(0, 3), (2, 5)], [.25, .75])
    np.testing.assert_allclose(scores, [.25, .25, .5, .75, .75, np.nan], equal_nan=True)
    poses = continuous_fixture()
    timeline = np.array([.8, .55, .1, .9, .8, .1, .1, .1, .9, .1, .1, .1])
    config = PostprocessConfig(.7, 0, .3, .11, .5)
    events, _ = temporal_events(poses, timeline, config)
    assert len(events) == 1 and events[0] == pytest.approx((3, 3.5, .9))
    poses['span_id'][2] = -1
    events, _ = temporal_events(poses, timeline, replace(config, min_duration=.19, merge_gap=1))
    assert np.asarray(events)[:, :2] == pytest.approx(np.array([[3, 3.2], [3.3, 3.9]]))


def test_continuous_inference_mapping_without_annotations():
    poses = continuous_fixture()
    poses['landmarks'][:, 5, 0] = np.arange(12) / 10
    poses['span_id'][6:] = 1
    poses['span_end'][:6] = 3.6
    detector = MotionDetector(MotionConfig(min_transitions=1))
    config = PostprocessConfig(.5, 0, .2, 3)
    win = WindowConfig(.3, .1)
    result = infer_continuous(detector, poses, config, win, recording_id='unseen')
    assert result == infer_continuous(detector, poses, config, win, recording_id='unseen')
    first, second = result['events']
    assert [first['start_time_s'], first['end_time_s']] == pytest.approx([3, 3.6])
    assert [first['source_start_frame'], first['source_end_frame']] == [0, 7]
    assert [second['source_start_frame'], second['source_end_frame']] == [7, 13]
    assert first['recording_id'] == 'unseen' and first['score_type'] == 'motion_units_per_second'
    poses['timestamps'][3] += .01
    with pytest.raises(ValueError, match='Invalid processing grid'):
        infer_continuous(detector, poses, config, win)


def test_training_loader_and_motion_calibration_on_d3_fixture(tmp_path, monkeypatch):
    root = tmp_path / 'collection'
    (root / 'raw').mkdir(parents=True)
    version = 'v0_pilot'
    pts = np.arange(20) / 10
    timeline = VideoTimeline(tuple(pts), 2.0, 10.0)
    monkeypatch.setattr(dataset, 'probe_video', lambda *args: timeline)
    raw = np.full((20, 33, 3), .5, dtype=np.float32)
    raw[:, [11, 12], 1] = .25
    raw[:5, 15, 0] += np.arange(5) / 20

    def extract(path, *args, **kwargs):
        assert path.stem in ('P1', 'P2')
        return dict(source_pts=pts, source_end=np.array(2.), raw_landmarks=raw,
                    visibility=np.ones((20, 33), dtype=np.float32), detected=np.ones(20, dtype=bool),
                    cut_frames=np.array([], dtype=int), image_size=np.array([640, 480]))

    monkeypatch.setattr(window_pipeline, 'extract_continuous', extract)
    for name in ('P1', 'P2', 'P3'):
        path = root / 'raw' / f'{name}.mp4'
        path.write_bytes(name.encode())
        record = recording_for(path, root, version, name, timeline, player_id=name, source_group_id=name,
                               reuse_permission='confirmed')
        session = AnnotationSession(root / 'datasets' / version / 'annotations' / name, record, timeline)
        session.change('reviewed', Interval(0, 20))
        session.change('strokes', Interval(0, 5, 'forehand'))
        session.export_csv()
    split = dataset.load_dataset(root, version)
    generate(root, split, SplitConfig(held_out_players=('P3',)))
    pose_model = tmp_path / 'pose'
    pose_model.write_bytes(b'synthetic')
    window_pipeline.run_pipeline(root, version, 'baseline', 'mock', pose_model,
                                 PreprocessConfig(10.), WindowConfig(.5, .5), {}, 'all')
    (root / 'raw' / 'P3.mp4').unlink()
    (root / 'datasets' / version / 'annotations/P3/session.json').unlink()
    tensors, rows, groups, provenance = load_development(root, version, 'baseline')
    assert {row['recording_id'] for row in rows} == {'P1', 'P2'}
    assert tensors['landmarks'].shape == (8, 5, 23, 3) and len(groups) == 2
    output = root / 'datasets' / version / 'detectors' / 'synthetic'
    args = argparse.Namespace(action='calibrate-motion', window_run='baseline', dataset_version=version,
                              seed=42, validation_fraction=1 / 3, validation_player=['P2'], folds=1, fold_index=0,
                              motion_quantile=.9, wrist_weight=.75, min_transitions=2, objective='f1',
                              threshold_candidate=None, smoothing_seconds=0, min_duration=.2, merge_gap=.1,
                              release_threshold=None, freeze=False, device='cpu')
    run_development(args, root, output)
    saved = json.loads((output / 'manifest.json').read_text())
    assert saved['provenance'] == provenance and saved['development']['validation']['players'] == ['p2']
    args.action = 'validate'
    assert 'window_metrics' in run_development(args, root, output)
    args.action, args.event_threshold = 'infer-development', None
    assert set(run_development(args, root, output)) == {'P2'}
    args.action, args.seed, args.validation_player = 'validate', 999, ['P1']
    assert 'window_metrics' in run_development(args, root, output)  # The saved fold, never CLI defaults.
    saved.pop('fingerprint')
    saved['development']['fold_count'] = 2  # Explicit player selection cannot be paired with grouped CV.
    (output / 'manifest.json').write_text(json.dumps(dict(saved, fingerprint=fingerprint(saved))))
    with pytest.raises(ValueError, match='Explicit validation'):
        run_development(args, root, output)
