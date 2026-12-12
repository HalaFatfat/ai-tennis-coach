import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from demo.annotation_session import AnnotationSession, Interval, VideoTimeline, recording_for
from detector import dataset, evaluation_pipeline as pipeline, window_pipeline
from detector.cnn_detector import CNNConfig, CNNDetector
from detector.continuous import PreprocessConfig
from detector.detector_training import TrainingConfig, development_folds, load_development
from detector.evaluate_detector import Event, evaluate_events, match_events, metrics, temporal_iou
from detector.inference import PostprocessConfig
from detector.make_windows import WindowConfig
from detector.motion_baseline import MotionDetector
from detector.run_detector import (approve_detector, fold_summary, load_detector, refit_cnn, save_detector,
                                   verify_training_membership)
from detector.split_dataset import SplitConfig, generate


@pytest.mark.parametrize('bounds,expected', [((0, 2, 0, 2), 1), ((0, 1, 2, 3), 0), ((0, 1, 1, 2), 0),
                                             ((0, 2, 1, 3), 1 / 3), ((0, 4, 1, 3), .5)])
def test_temporal_iou(bounds, expected):
    assert temporal_iou(*bounds) == pytest.approx(expected)


@pytest.mark.parametrize('bounds', [(1, 1, 0, 2), (2, 1, 0, 2), (0, 2, float('nan'), 3),
                                    (0, 2, 1, float('inf'))])
def test_reject_invalid_bounds(bounds):
    with pytest.raises(ValueError, match='finite with start'):
        temporal_iou(*bounds)


def test_exact_threshold_duplicates_and_single_prediction_over_two_strokes():
    truth = [Event('R', 'g1', 0, 2), Event('R', 'g2', 2, 4)]
    pred = [Event('R', 'p1', 0, 4)]
    assert len(match_events(pred, truth, .5)) == 1
    assert not match_events(pred, truth, np.nextafter(.5, 1))
    assert not match_events(pred, truth, .500001)
    assert len(match_events([Event('R', 'p1', 0, 2), Event('R', 'p2', 0, 2)], truth[:1], .5)) == 1
    assert not match_events([Event('X', 'p1', 0, 2)], truth, .5)


def test_optimal_matching_beats_greedy_and_ties_are_deterministic():
    truth = [Event('R', 'g1', 0, 4), Event('R', 'g2', 4, 8)]
    pred = [Event('R', 'p1', 0, 7), Event('R', 'p2', 0, 2)]
    matches = match_events(pred, truth, .35)
    assert {(p.event_id, g.event_id) for p, g, _ in matches} == {('p1', 'g2'), ('p2', 'g1')}
    # With equal cardinality, use the greater IoU.
    assert match_events(pred, truth[:1], .35)[0][0].event_id == 'p1'
    duplicates = [Event('R', 'p2', 0, 8), Event('R', 'p1', 0, 8)]
    assert match_events(duplicates, truth, .5) == match_events(duplicates[::-1], truth[::-1], .5)


def prediction(name, a, b):
    return dict(recording_id=name, start_time_s=a, end_time_s=b, score=.9, score_type='stroke_probability',
                detector='cnn', source_start_frame=0, source_end_frame=1)


def reference(name='R', player='P1', truth=()):
    return dict(player_id=player, camera_angle='side', regions=[(1, 4), (5, 9)], source_start=0,
                source_end=10, reviewed_seconds=8, declared_excluded_seconds=1,
                truth=[Event(name, f'g{i}', a, b, family) for i, (a, b, family) in enumerate(truth)])


def test_clip_and_count_fragments_and_ignored_time():
    ref = {'R': reference(truth=[(2, 4, 'serve'), (5, 6, 'backhand'), (7, 8, 'forehand')])}
    rows = {'R': [prediction('R', 0, .5), prediction('R', 4, 5), prediction('R', 2, 6), prediction('R', 8, 10)]}
    result = evaluate_events(rows, ref)
    assert [(e.start, e.end) for e in result['evaluated']] == [(2, 4), (5, 6), (8, 9)]
    assert result['accounting']['R'] == dict(raw_predictions=4, outside_predictions=2, clipped_predictions=2,
                                            evaluated_fragments=3, raw_prediction_seconds=7.5, ignored_prediction_seconds=3.5)
    report = next(row for row in result['aggregate'] if row['threshold'] == .5 and row['level'] == 'overall')
    assert (report['tp'], report['fp'], report['fn']) == (2, 1, 1)
    assert report['precision'] == report['recall'] == report['f1'] == pytest.approx(2 / 3)
    assert report['mean_iou'] == report['median_iou'] == 1
    assert report['fp_per_reviewed_minute'] == pytest.approx(60 / 7)
    assert report['boundary_support'] == 2 and report['mean_abs_end_error_s'] == 0
    assert report['truth_seconds'] == report['predicted_seconds'] == 4


def test_fragments_preserve_original_id_and_truth_can_match_only_once():
    ref = {'R': reference(truth=[(2, 4, 'serve')])}
    crossing = dict(prediction('R', 2, 6), prediction_id='original-17')
    duplicate = dict(prediction('R', 2, 4), prediction_id='original-18')
    result = evaluate_events({'R': [crossing, duplicate]}, ref, (.5,))
    assert [event.original_prediction_id for event in result['evaluated']] == ['original-17', 'original-17', 'original-18']
    assert result['accounting']['R']['raw_predictions'] == 2
    assert result['accounting']['R']['evaluated_fragments'] == 3
    assert len(result['matched']) == 1 and len(result['unmatched']) == 2
    assert result['matched'][0]['original_prediction_id'] in {'original-17', 'original-18'}


def test_empty_predictions_truth_and_undefined_support():
    truth = [Event('R', 'g', 1, 2)]
    a = metrics([], truth, [], 7)
    assert a['precision'] is None and a['recall'] == a['f1'] == 0 and a['fn'] == 1
    assert a['median_iou'] is None and a['undefined']['median_iou'] == 'no matched events' and a['boundary_support'] == 0
    b = metrics(truth, [], [], 7)
    assert b['precision'] == b['f1'] == 0 and b['recall'] is None
    c = metrics([], [], [], 0)
    assert c['f1'] is None and c['fp_per_reviewed_minute'] is None


def test_micro_and_family_report_across_multiple_thresholds():
    ref = {'R': reference(truth=[(1, 2, 'serve'), (2, 3, 'serve'), (3, 4, 'backhand')]),
           'S': reference('S', 'P2', truth=[(1, 2, 'serve')])}
    result = evaluate_events({'R': [prediction('R', 1, 2), prediction('R', 2, 3)], 'S': [prediction('S', 1, 1.6)]}, ref)
    pooled = [row for row in result['aggregate'] if row['level'] == 'overall']
    assert [row['tp'] for row in pooled] == [3, 3, 2]
    players = [row for row in result['aggregate'] if row['level'] == 'player' and row['threshold'] == .5]
    assert pooled[1]['recall'] == .75 and np.mean([row['recall'] for row in players]) != .75
    family = next(row for row in result['families'] if row['threshold'] == .7 and row['stroke_family'] == 'serve')
    assert family['recall'] == pytest.approx(2 / 3) and 'precision' not in family and 'f1' not in family


def test_development_selection_is_deterministic_and_handles_undefined():
    trials = [dict(index=i, primary={'f1': score}) for i, score in enumerate([None, .8, .8, .3])]
    assert pipeline.select_trial(trials, 'f1')['index'] == 1
    with pytest.raises(ValueError, match='undefined'):
        pipeline.select_trial(trials[:1], 'f1')


@pytest.fixture
def published_fixture(tmp_path, monkeypatch, request):
    root = tmp_path / 'collection'
    (root / 'raw').mkdir(parents=True)
    base = root / 'datasets/v0_pilot'
    points = np.arange(20) / 10
    if getattr(request, 'param', None) == 'vfr':
        points[1::2] += .02
        points += 4
    timeline = VideoTimeline(tuple(points), points[0] + 2, 10.0, points[0])
    calls = []

    def probe(path, _):
        calls.append(path.stem)
        return timeline

    monkeypatch.setattr(dataset, 'probe_video', probe)
    raw = np.full((20, 33, 3), .5, dtype=np.float32)
    raw[:, [11, 12], 1] = .25
    raw[:9, 15, 0] += np.arange(9) / 20
    values = dict(source_pts=points, source_end=np.array(timeline.end_time), raw_landmarks=raw,
                  visibility=np.ones((20, 33), dtype=np.float32), detected=np.ones(20, dtype=bool),
                  cut_frames=np.array([], dtype=int), image_size=np.array([640, 480]))
    monkeypatch.setattr(window_pipeline, 'extract_continuous', lambda path, *a, **k: values)
    monkeypatch.setattr(pipeline, 'extract_continuous', lambda path, *a, **k: values)
    for name in ('P1', 'P2', 'P3'):
        path = root / 'raw' / f'{name}.mp4'
        path.write_bytes(name.encode())
        record = recording_for(path, root, 'v0_pilot', name, timeline, player_id=name, source_group_id=name,
                               reuse_permission='confirmed')
        session = AnnotationSession(base / 'annotations' / name, record, timeline)
        session.change('reviewed', Interval(0, 18 if name == 'P2' else 20))
        if name == 'P2':
            session.change('excluded', Interval(7, 9))
        session.change('strokes', Interval(0, 5, 'forehand'))
        session.export_csv()
    generate(root, dataset.load_dataset(root, 'v0_pilot'), SplitConfig(held_out_players=('P3',)), freeze=True)
    pose = tmp_path / 'pose-model'
    pose.write_bytes(b'test only')
    window_pipeline.run_pipeline(root, 'v0_pilot', 'baseline', 'mock', pose, PreprocessConfig(10.),
                                 WindowConfig(.5, .5), {}, 'all')
    tensors, rows, groups, provenance = load_development(root, 'v0_pilot', 'baseline')
    folds = development_folds(groups, validation_players=('P2',))
    development = dict(fold_summary(rows, tensors['labels'], groups, folds)[0], seed=42, fold_count=1,
                       validation_fraction=1 / 3, explicit_validation_players=['P2'])
    calibration = dict(scope='development_validation_windows', objective='f1', threshold=.5, window_metrics={})
    post = PostprocessConfig(.5)
    models = {'motion': MotionDetector(), 'cnn': CNNDetector(CNNConfig((4,), (3,), 0.0))}
    for kind, model in models.items():
        detector = base / 'detectors' / kind
        save_detector(detector, model, provenance, post, development=development, calibration=calibration)
        approve_detector(detector, base / 'detectors' / (kind + '-approved'), post, basis='development_window')
    calls.clear()
    return root, base, pose, calls


def test_full_development_refit_preserves_fixed_epoch_and_evaluation_lineage(published_fixture):
    root, base, pose, calls = published_fixture
    tensors, rows, groups, provenance = load_development(root, 'v0_pilot', 'baseline')
    folder = base / 'detectors'
    model, post, parent = load_detector(folder / 'cnn')
    training = dict(config=asdict(TrainingConfig(batch_size=3, epochs=6)), best_epoch=2)
    source = folder / 'refit-source'
    save_detector(source, model, provenance, post, development=parent['development'],
                  calibration=parent['calibration'], training=training)
    frozen = folder / 'refit-settings'
    temporal = PostprocessConfig(.6, smoothing_seconds=.15)
    approve_detector(source, frozen, temporal, basis='development_temporal')
    args = SimpleNamespace(from_run=source.name, inherit_from_run=frozen.name, device='cpu')
    first, second = folder / 'refit-a', folder / 'refit-b'
    report = refit_cnn(args, first, tensors, rows, groups, provenance)
    other = refit_cnn(args, second, tensors, rows, groups, provenance)
    assert calls == []
    assert report['training'] == other['training']
    assert len(tensors['labels']) == 6
    assert report['training']['optimizer_updates'] == 4
    assert report['training']['validation_metrics'] is None
    assert report['training']['checkpoint_epoch'] == 2
    assert all(set(row) == {'epoch', 'train_loss'} for row in report['training']['history'])
    assert report['development']['training']['recordings'] == ['P1', 'P2']
    assert report['development']['validation'] is None
    assert (first / 'weights.pt').read_bytes() != (source / 'weights.pt').read_bytes()
    a, _, _ = load_detector(first)
    b, _, _ = load_detector(second)
    assert all(torch.equal(value, b.state_dict()[key]) for key, value in a.state_dict().items())
    with pytest.raises(ValueError, match='inherited temporal'):
        approve_detector(first, folder / 'bad-refit', post, basis='inherited_development_temporal')
    approved = folder / 'refit-approved'
    approve_detector(first, approved, temporal, basis='inherited_development_temporal')
    _, _, manifest = load_detector(approved, require_approved=True)
    assert (first / 'weights.pt').read_bytes() == (approved / 'weights.pt').read_bytes()
    with pytest.raises(ValueError, match='exactly the verified development'):
        verify_training_membership(manifest, [*rows, dict(recording_id='P3')], tensors['labels'], groups)
    _, entries, _, _, inputs = pipeline.official_context(
        root, 'v0_pilot', 'baseline', {'motion': 'motion-approved', 'cnn': approved.name},
        pose, 'mock', [.5], .5)
    assert [e.recording.recording_id for e in entries] == ['P3']
    assert inputs['experiment'] == 'supplementary_repeated_held_out_full_development_refit'


def test_heldout_rejects_unapproved_and_incompatible_artifacts(published_fixture):
    root, base, pose, calls = published_fixture
    with pytest.raises(ValueError, match='approved, frozen'):
        pipeline.official_context(root, 'v0_pilot', 'baseline', {'motion': 'motion', 'cnn': 'cnn-approved'},
                                  pose, 'mock', [.5], .5)
    assert calls == []
    with pytest.raises(ValueError, match='Incompatible approved motion'):
        pipeline.official_context(root, 'v0_pilot', 'baseline', {'motion': 'cnn-approved', 'cnn': 'cnn-approved'},
                                  pose, 'mock', [.5], .5)
    assert calls == []
    split_path = base / 'splits/split_manifest.json'
    split = json.loads(split_path.read_text())
    del split['split_fingerprint']
    split['frozen'] = False
    split_path.write_text(json.dumps(dict(split, split_fingerprint=dataset.fingerprint(split))))
    with pytest.raises(ValueError, match='frozen D2 split'):
        pipeline.official_context(root, 'v0_pilot', 'baseline', {'motion': 'motion-approved', 'cnn': 'cnn-approved'},
                                  pose, 'mock', [.5], .5)
    assert calls == []


def test_official_evaluation_keeps_failed_extraction_targets_and_replays(published_fixture, monkeypatch):
    root, base, pose, calls = published_fixture

    def fail(*args, **kwargs):
        raise ValueError('synthetic pose extraction failure')

    monkeypatch.setattr(pipeline, 'prepare_inference_poses', fail)
    runs = {'motion': 'motion-approved', 'cnn': 'cnn-approved'}
    context = pipeline.official_context(root, 'v0_pilot', 'baseline', runs, pose, 'mock', [.5], .5)
    where, entries, ref, models, inputs = context
    assert calls == ['P3'] and list(ref) == ['P3']
    predicted, covered = pipeline.predict_heldout(root, where, entries, ref, models, inputs, pose, cache=False)
    target = base / 'evaluations' / 'fixture'
    result = pipeline.save_official(target, inputs, ref, predicted, covered)
    assert result['status'] == 'incomplete' and not result['valid_final_comparison']
    for report in result['detectors'].values():
        assert not report['complete'] and set(report['failures']) == {'P3'}
        assert report['pooled'][0]['fn'] == 1 and report['pooled'][0]['recall'] == 0
    assert pipeline.check_artifact(target, inputs, pipeline.OFFICIAL_FILES)
    duplicate = base / 'evaluations' / 'replay'
    pipeline.save_official(duplicate, inputs, ref, json.loads((target/'raw_predictions.json').read_text()), covered)
    assert (target/'comparison.json').read_bytes() == (duplicate/'comparison.json').read_bytes()
    assert (target/'manifest.json').read_bytes() == (duplicate/'manifest.json').read_bytes()
    assert (target/'metrics.csv').read_bytes() == (duplicate/'metrics.csv').read_bytes()
    with pytest.raises(ValueError, match='Stale artifacts'):
        pipeline.check_artifact(target, dict(inputs, primary=.7), pipeline.OFFICIAL_FILES)
    with pytest.raises(ValueError, match='already exists'):
        pipeline.save_official(target, inputs, ref, predicted, covered)
    (target/'raw_predictions.json').write_text('{}')
    with pytest.raises(ValueError, match='Artifact checksum mismatch'):
        pipeline.check_artifact(target, inputs, pipeline.OFFICIAL_FILES)


def test_official_scoring_accepts_d4_events_with_pose_unavailability(published_fixture, monkeypatch):
    root, base, pose, calls = published_fixture
    runs = {'motion': 'motion-approved', 'cnn': 'cnn-approved'}
    where, entries, ref, models, inputs = pipeline.official_context(root, 'v0_pilot', 'baseline', runs,
                                                                    pose, 'mock', [.5], .5)
    pts = np.arange(20) / 10
    mask = np.ones((20, 23), dtype=bool)
    mask[:5] = False  # The entire verified stroke has no usable pose.
    landmarks = np.zeros((20, 23, 3), dtype=np.float32)
    landmarks[:5] = np.nan
    from data_pipeline.clean import JOINT_IDS
    processed = dict(landmarks=landmarks, valid=mask, timestamps=pts, fps=np.array(10.), source_pts=pts,
                     source_end=np.array(2.), span_id=np.r_[np.full(5, -1), np.zeros(15, dtype=int)],
                     span_end=np.r_[np.full(5, np.nan), np.full(15, 2.)], joint_ids=np.asarray(JOINT_IDS))
    raw = dict(source_pts=pts, source_end=np.array(2.), detected=mask.any(axis=1))
    monkeypatch.setattr(pipeline, 'prepare_inference_poses', lambda *a, **kw: (raw, processed))
    predictions, coverage = pipeline.predict_heldout(root, where, entries, ref, models, inputs, pose, cache=False)
    assert calls == ['P3'] and coverage['P3']['pose']['pose_fraction_of_eligible'] == pytest.approx(.75)
    report = pipeline.save_official(base / 'evaluations' / 'pose-gap', inputs, ref, predictions, coverage)
    for result in report['detectors'].values():
        assert result['complete'] and result['pooled'][0]['fn'] == 1

    # A successful decode can yield zero poses. Separately, a detector exception
    # must mark only that detector incomplete while keeping the same truth set.
    raw['detected'][:] = False
    processed['valid'][:] = False
    processed['landmarks'][:] = np.nan
    processed['span_id'][:] = -1
    processed['span_end'][:] = np.nan
    original = pipeline.infer_for_detector

    def fail_one(model, *args, **kwargs):
        if model.detector_type == 'cnn':
            raise RuntimeError('synthetic detector failure')
        return original(model, *args, **kwargs)

    monkeypatch.setattr(pipeline, 'infer_for_detector', fail_one)
    predictions, coverage = pipeline.predict_heldout(root, where, entries, ref, models, inputs, pose, cache=False)
    assert coverage['P3']['extraction_error'] is None and coverage['P3']['pose']['pose_frames'] == 0
    assert coverage['P3']['inference_errors'] == {'cnn': 'synthetic detector failure'}
    report = pipeline.save_official(base / 'evaluations' / 'detector-error', inputs, ref, predictions, coverage)
    assert report['status'] == 'incomplete' and not report['valid_final_comparison']
    assert report['detectors']['motion']['complete'] and not report['detectors']['cnn']['complete']
    assert all(result['pooled'][0]['fn'] == 1 for result in report['detectors'].values())


def test_official_validation_rejects_source_annotation_and_detector_changes(published_fixture):
    root, base, pose, _ = published_fixture
    runs = {'motion': 'motion-approved', 'cnn': 'cnn-approved'}
    context = pipeline.official_context(root, 'v0_pilot', 'baseline', runs, pose, 'mock', [.5], .5)
    _, _, ref, _, inputs = context
    output = base / 'evaluations' / 'original'
    predictions = {kind: {'P3': []} for kind in runs}
    coverage = {'P3': dict(extraction_error=None, inference_errors={})}
    pipeline.save_official(output, inputs, ref, predictions, coverage)

    approve_detector(base / 'detectors/motion', base / 'detectors/motion-revised',
                     PostprocessConfig(.6), basis='development_temporal')
    revised = pipeline.official_context(root, 'v0_pilot', 'baseline', dict(runs, motion='motion-revised'),
                                       pose, 'mock', [.5], .5)[-1]
    with pytest.raises(ValueError, match='Stale artifacts'):
        pipeline.check_artifact(output, revised, pipeline.OFFICIAL_FILES)
    source = root / 'raw/P3.mp4'
    original = source.read_bytes()
    source.write_bytes(b'modified')
    with pytest.raises(ValueError, match='source video checksum mismatch'):
        pipeline.official_context(root, 'v0_pilot', 'baseline', runs, pose, 'mock', [.5], .5)
    source.write_bytes(original)
    annotations = base / 'annotations/P3/strokes.csv'
    annotations.write_text(annotations.read_text().replace('forehand', 'backhand'))
    with pytest.raises(ValueError, match='stale CSV export'):
        pipeline.official_context(root, 'v0_pilot', 'baseline', runs, pose, 'mock', [.5], .5)


def test_development_evaluation_uses_saved_validation_without_test_media(published_fixture, monkeypatch):
    root, base, pose, calls = published_fixture
    (root / 'raw/P1.mp4').unlink()
    (root / 'raw/P3.mp4').unlink()
    (base / 'annotations/P3/session.json').unlink()
    extract = pipeline.extract_continuous
    extracted = []

    def track(path, *args, **kwargs):
        assert path.is_file()
        extracted.append(path.stem)
        return extract(path, *args, **kwargs)

    monkeypatch.setattr(pipeline, 'extract_continuous', track)
    context = pipeline.development_context(root, 'v0_pilot', 'baseline', 'motion', pose, 'mock', [.5], .5)
    _, entries, ref, model, post, manifest, inputs = context
    assert calls == ['P2'] and list(ref) == ['P2']
    configs = [post, PostprocessConfig(.6, 0, .1, 0)]
    inputs.update(objective='f1', trials=[asdict(config) for config in configs])
    target = base / 'development_evaluations' / 'fixture'
    result = pipeline.run_development(target, root, entries, ref, model, manifest, inputs, configs, pose, select=True)
    assert extracted == ['P2']
    assert inputs['inference_protocol'] == pipeline.INFERENCE_PROTOCOL
    assert len(result['trials']) == 2 and result['selected']['approval_basis'] == 'development_temporal'
    assert pipeline.check_artifact(target, inputs, pipeline.DEVELOPMENT_FILES)
    predictions = json.loads((target / 'development_predictions.json').read_text())
    assert all(set(trial) == {'P2'} for trial in predictions)
    with pytest.raises(ValueError, match='already exists'):
        pipeline.run_development(target, root, entries, ref, model, manifest, inputs, configs, pose)
    (next((target.parent / 'validation_landmarks').iterdir()) / 'processed.npz').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='Artifact checksum mismatch'):
        pipeline.run_development(target.with_name('new'), root, entries, ref, model, manifest, inputs, configs, pose)
    assert extracted == ['P2']


@pytest.mark.parametrize('published_fixture', ['vfr'], indirect=True)
def test_development_continuous_vfr_inference_matches_official_protocol(published_fixture, monkeypatch):
    root, base, pose, _ = published_fixture
    _, entries, ref, model, _, manifest, inputs = pipeline.development_context(
        root, 'v0_pilot', 'baseline', 'motion', pose, 'mock', [.5], .5)
    assert list(ref) == ['P2'] and len(ref['P2']['regions']) == 2
    windows_path = base / 'windows/baseline/windows.npz'
    before = windows_path.read_bytes()
    annotation_processed = pipeline.read_npz(base / 'landmarks/baseline/processed/P2.npz')
    assert (annotation_processed['span_id'] < 0).any()

    inferred = []
    infer = pipeline.infer_for_detector

    def record(detector, poses, *args, **kwargs):
        inferred.append(poses)
        return infer(detector, poses, *args, **kwargs)

    monkeypatch.setattr(pipeline, 'infer_for_detector', record)
    post = PostprocessConfig(.55, smoothing_seconds=.15, min_duration=.1, merge_gap=.12, release_threshold=.3)
    inputs.update(objective='f1', trials=[asdict(post)])
    output = base / 'development_evaluations' / 'vfr'
    report = pipeline.run_development(output, root, entries, ref, model, manifest, inputs, [post], pose, cache=False)
    predictions = json.loads((output / 'development_predictions.json').read_text())[0]

    destination = base / 'detectors/motion-parity'
    approve_detector(base / 'detectors/motion', destination, post, basis='development_temporal')
    approved_model, persisted, approved = pipeline.load_detector(destination, require_approved=True)
    assert persisted == post and report['trials'][0]['postprocess'] == approved['postprocess']
    # Simulate the official execution path on exactly the same source and settings.
    official_inputs = dict(inputs, detectors={'motion': approved})
    full = dict(ref['P2'], regions=[(ref['P2']['source_start'], ref['P2']['source_end'])])
    official, coverage = pipeline.predict_heldout(root, base, entries, {'P2': full},
                                                  {'motion': approved_model}, official_inputs, pose, cache=False)
    assert coverage['P2']['extraction_error'] is None
    assert predictions == official['motion'] and predictions['P2']
    assert report['trials'][0]['ignored']['P2']['ignored_prediction_seconds'] > 0
    assert pipeline.evaluate_events(predictions, {'P2': full})['accounting']['P2']['ignored_prediction_seconds'] == 0
    for key in ('timestamps', 'source_pts', 'source_left', 'source_right', 'span_id'):
        np.testing.assert_array_equal(inferred[0][key], inferred[1][key])
    assert (inferred[0]['span_id'] >= 0).all()
    assert inferred[0]['timestamps'][1] == pytest.approx(4.1)
    assert tuple(inferred[0]['source_pts'][:2]) == pytest.approx((4, 4.12))
    assert (inferred[0]['source_left'][1], inferred[0]['source_right'][1]) == (0, 1)
    assert windows_path.read_bytes() == before
