"""Binary event matching and reporting on source-time evaluation regions."""

import math
from dataclasses import dataclass
from statistics import mean, median

import numpy as np
from scipy.optimize import linear_sum_assignment

from detector.dataset import known, reviewed_remainder
from detector.make_windows import merged_ranges, time_ranges
from models.families import FAMILIES


MATCHING = 'cardinality-then-total-iou-scipy-lsap-v1'
REGION_POLICY = 'clip-to-reviewed-minus-excluded-and-count-each-positive-duration-fragment-v1'
REGION_POLICY_DETAILS = dict(
    eligible='Union of reviewed intervals minus declared exclusions; evaluated on source timestamps',
    crossing='Intersect each raw prediction with eligible regions and score each nonempty fragment separately',
    outside='Ignore predictions with no eligible intersection; report their count and removed duration',
    identity='Each fragment retains its original prediction ID; D4 events without IDs are numbered in input order',
    matching='All fragments share the recording-local one-to-one assignment; each truth event can match only once',
)
TOLERANCE = 1e-12


def check_bounds(start, end):
    if not math.isfinite(start) or not math.isfinite(end) or not start < end:
        raise ValueError('Event bounds must be finite with start < end')


@dataclass(frozen=True)
class Event:
    recording_id: str
    event_id: str
    start: float
    end: float
    family: str = ''
    original_prediction_id: str = ''

    def __post_init__(self):
        check_bounds(self.start, self.end)
        if not self.recording_id or not self.event_id:
            raise ValueError('Recording and event IDs are required')

    @property
    def seconds(self):
        return self.end - self.start


def temporal_iou(a_start, a_end, b_start, b_end):
    check_bounds(a_start, a_end)
    check_bounds(b_start, b_end)
    intersection = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    return intersection / (max(a_end, b_end) - min(a_start, b_start)) if intersection else 0.0


def validate_threshold(value):
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError('tIoU thresholds must lie in (0, 1]')


def match_events(predictions, truth, threshold):
    """Canonical order, then maximize match cardinality and total IoU per recording."""
    validate_threshold(threshold)
    results = []
    for events in (predictions, truth):
        if len({(event.recording_id, event.event_id) for event in events}) != len(events):
            raise ValueError('Duplicate event IDs within a recording')
    for recording in sorted({event.recording_id for event in predictions} & {event.recording_id for event in truth}):
        pred, actual = (sorted((event for event in events if event.recording_id == recording),
                               key=lambda event: (event.start, event.end, event.event_id))
                        for events in (predictions, truth))
        scores = np.array([[temporal_iou(p.start, p.end, g.start, g.end) for g in actual] for p in pred])
        eligible = scores >= threshold
        # A match bonus larger than the maximum possible sum of IoUs makes
        # every additional valid match more valuable than any IoU improvement.
        weights = np.where(eligible, min(len(pred), len(actual)) + 1 + scores, 0)
        left, right = linear_sum_assignment(weights, maximize=True)
        results.extend((pred[i], actual[j], float(scores[i, j])) for i, j in zip(left, right) if eligible[i, j])
    return results


def build_reference(entries):
    reference = {}
    for entry in entries:
        rec, timeline, tables = entry.recording, entry.timeline, entry.tables
        spans = merged_ranges(time_ranges(reviewed_remainder(tables), timeline))
        truth = []
        for i, (interval, (start, end)) in enumerate(zip(tables['strokes'], time_ranges(tables['strokes'], timeline))):
            if interval.stroke_type not in FAMILIES or not any(a <= start and end <= b for a, b in spans):
                raise ValueError(f'Ground-truth stroke falls outside eligible reviewed footage: {rec.recording_id}/{i}')
            truth.append(Event(rec.recording_id, f'truth-{i + 1}', start, end, interval.stroke_type))
        reference[rec.recording_id] = dict(player_id=rec.player_id, camera_angle=rec.camera_angle,
                                           source_start=timeline.timestamps[0], source_end=timeline.end_time,
                                           reviewed_seconds=sum(b - a for a, b in time_ranges(tables['reviewed'], timeline)),
                                           declared_excluded_seconds=sum(b - a for a, b in time_ranges(tables['excluded'], timeline)),
                                           regions=spans, truth=truth)
    return reference


def identify_predictions(predictions):
    identified = {}
    for name, rows in predictions.items():
        identified[name] = []
        seen = set()
        for i, row in enumerate(rows, 1):
            original = row.get('original_prediction_id', row.get('prediction_id', f'prediction-{i}'))
            if not isinstance(original, str) or not original.strip() or original in seen:
                raise ValueError(f'Invalid or duplicate original prediction ID in {name}: {original!r}')
            seen.add(original)
            identified[name].append(dict(row, original_prediction_id=original))
    return identified


def clip_predictions(predictions, reference):
    """Split crossing events at region edges, retaining each eligible fragment."""
    if set(predictions) != set(reference):
        raise ValueError('Predictions must explicitly cover exactly the evaluated recording IDs')
    evaluated, accounting = [], {}
    predictions = identify_predictions(predictions)
    for name, data in sorted(reference.items()):
        totals = dict(raw_predictions=0, outside_predictions=0, clipped_predictions=0,
                      evaluated_fragments=0, raw_prediction_seconds=0.0, ignored_prediction_seconds=0.0)
        for i, row in enumerate(predictions[name], 1):
            if row['recording_id'] != name:
                raise ValueError('D4 prediction recording ID disagrees with its recording')
            start, end = float(row['start_time_s']), float(row['end_time_s'])
            check_bounds(start, end)
            if start < data['source_start'] - TOLERANCE or end > data['source_end'] + TOLERANCE:
                raise ValueError(f'Prediction lies outside original source bounds: {name}/{i}')
            fragments = [(max(a, start), min(b, end)) for a, b in data['regions'] if max(a, start) < min(b, end)]
            ignored = max(0.0, end - start - sum(b - a for a, b in fragments))
            totals['raw_predictions'] += 1
            totals['raw_prediction_seconds'] += end - start
            totals['outside_predictions'] += int(not fragments)
            totals['clipped_predictions'] += int(bool(fragments) and ignored > TOLERANCE)
            totals['evaluated_fragments'] += len(fragments)
            totals['ignored_prediction_seconds'] += ignored
            evaluated.extend(Event(name, f'prediction-{i}.{j}', a, b,
                                   original_prediction_id=row['original_prediction_id'])
                             for j, (a, b) in enumerate(fragments, 1))
        accounting[name] = totals
    return evaluated, accounting


def metrics(predictions, truth, matches, eligible_seconds):
    tp, fp, fn = len(matches), len(predictions) - len(matches), len(truth) - len(matches)
    undefined = {}

    def ratio(key, numerator, denominator, reason):
        if denominator:
            return numerator / denominator
        undefined[key] = reason
        return None

    def summarize(key, values, statistic=mean):
        if values:
            return statistic(values)
        undefined[key] = 'no matched events'
        return None

    ious = [score for _, _, score in matches]
    return dict(tp=tp, fp=fp, fn=fn, prediction_count=len(predictions), truth_count=len(truth),
                precision=ratio('precision', tp, tp + fp, 'no evaluated predictions'),
                recall=ratio('recall', tp, tp + fn, 'no ground-truth strokes'),
                f1=ratio('f1', 2 * tp, 2 * tp + fp + fn, 'no evaluated predictions or ground-truth strokes'),
                mean_iou=summarize('mean_iou', ious), median_iou=summarize('median_iou', ious, median),
                mean_abs_start_error_s=summarize('mean_abs_start_error_s', [abs(p.start - g.start) for p, g, _ in matches]),
                mean_abs_end_error_s=summarize('mean_abs_end_error_s', [abs(p.end - g.end) for p, g, _ in matches]),
                boundary_support=tp, truth_seconds=sum(event.seconds for event in truth),
                predicted_seconds=sum(event.seconds for event in predictions), eligible_reviewed_seconds=eligible_seconds,
                fp_per_reviewed_minute=ratio('fp_per_reviewed_minute', 60 * fp, eligible_seconds, 'no eligible reviewed duration'),
                missed_stroke_rate=ratio('missed_stroke_rate', fn, tp + fn, 'no ground-truth strokes'), undefined=undefined)


def evaluate_events(predictions, reference, thresholds=(.3, .5, .7), primary=.5):
    thresholds = tuple(sorted(thresholds))
    for value in thresholds:
        validate_threshold(value)
    if len(set(thresholds)) != len(thresholds) or primary not in thresholds:
        raise ValueError('Thresholds must be unique and include the primary threshold')
    evaluated, accounting = clip_predictions(predictions, reference)
    truth = [event for _, data in sorted(reference.items()) for event in data['truth']]
    aliases = [('overall', 'pooled_micro', set(reference))]
    for level, field in (('player', 'player_id'), ('camera_angle', 'camera_angle')):
        groups = {}
        for name, info in sorted(reference.items()):
            value = info[field]
            if known(value):
                groups.setdefault(value.casefold(), (value, set()))[1].add(name)
        aliases.extend((level, group, names) for group, names in groups.values())
    aliases.extend(('recording', name, {name}) for name in sorted(reference))
    aggregate, family_rows, matched, unmatched, missed = [], [], [], [], []
    for threshold in thresholds:
        pairs = match_events(evaluated, truth, threshold)
        hit_predictions, hit_truth = {p for p, _, _ in pairs}, {g for _, g, _ in pairs}
        matched.extend(dict(threshold=threshold, recording_id=p.recording_id, prediction_id=p.event_id,
                            original_prediction_id=p.original_prediction_id,
                            truth_id=g.event_id, stroke_family=g.family, iou=iou,
                            abs_start_error_s=abs(p.start - g.start), abs_end_error_s=abs(p.end - g.end)) for p, g, iou in pairs)
        unmatched.extend((threshold, p) for p in evaluated if p not in hit_predictions)
        missed.extend((threshold, g) for g in truth if g not in hit_truth)
        for level, label, names in aliases:
            report = metrics([p for p in evaluated if p.recording_id in names], [g for g in truth if g.recording_id in names],
                             [pair for pair in pairs if pair[0].recording_id in names],
                             sum(b - a for name in sorted(names) for a, b in reference[name]['regions']))
            aggregate.append(dict(threshold=threshold, level=level, group=label, **report))
        for family in FAMILIES:
            count = sum(g.family == family for g in truth)
            ious = [iou for _, g, iou in pairs if g.family == family]
            family_rows.append(dict(threshold=threshold, stroke_family=family, truth_count=count, matched_count=len(ious),
                                    missed_count=count - len(ious), recall=len(ious) / count if count else None,
                                    mean_iou=mean(ious) if ious else None,
                                    undefined=dict(**({'recall': 'no ground-truth strokes'} if not count else {}),
                                                   **({'mean_iou': 'no matched events'} if not ious else {}))))
    return dict(aggregate=aggregate, families=family_rows, matched=matched, unmatched=unmatched,
                missed=missed, evaluated=evaluated, accounting=accounting, truth=truth)
