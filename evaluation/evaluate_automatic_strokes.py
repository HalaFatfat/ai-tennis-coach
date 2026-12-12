"""Replay detector scores and score a frozen automatic report without changing it.

Run with python -m evaluation.evaluate_automatic_strokes. Browser smoke testing is
independent and remains in the executed external experiment bundle.
"""
import argparse
import csv
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def dump(p, x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def verify_report(directory, source):
    """Validate a frozen report against the relocated original with the same checksum."""
    from demo.annotation_session import source_sha256 as sha
    from detector.dataset import fingerprint

    manifest=read(directory/'manifest.json')
    digest=manifest.pop('fingerprint')
    if fingerprint(manifest)!=digest:
        raise ValueError('Demo manifest fingerprint mismatch')
    files={p.relative_to(directory).as_posix():p for p in directory.rglob('*')
           if p.is_file() and p!=directory/'manifest.json'}
    if set(files)!=set(manifest['outputs']):
        raise ValueError('Unexpected demo output inventory')
    for name,path in files.items():
        if not path.resolve().is_relative_to(directory.resolve()) or sha(path)!=manifest['outputs'][name]:
            raise ValueError(f'Demo artifact checksum mismatch: {name}')
    if sha(source)!=manifest['readiness']['assets']['video']['sha256']:
        raise ValueError('Demo source checksum mismatch')
    preview=manifest.get('playback',{})
    if preview.get('status')=='verified' and (
        manifest['outputs'].get(preview['path'])!=preview['sha256']
        or preview['timeline_fingerprint']!=manifest['timeline']['fingerprint']
    ):
        raise ValueError('Demo preview provenance mismatch')
    return dict(manifest,fingerprint=digest)


def main():
    ap=argparse.ArgumentParser()
    for flag in ('data-root','report','output','cache','ffprobe'):
        ap.add_argument('--'+flag,type=Path,required=True)
    ap.add_argument('--evaluation-run',required=True,help='Frozen detector evaluation used for raw-event parity')
    a=ap.parse_args()
    os.environ['TENNIS_DATA_ROOT']=str(a.data_root.resolve())
    from analysis import references
    from demo.annotation_session import probe_video, source_sha256 as sha
    from demo.demo_output import csv_event
    from demo.overlay import TimelineContext, _highlight_ids, map_feedback_frame
    from detector.continuous import PreprocessConfig, extract_continuous, preprocess_continuous
    from detector.dataset import fingerprint
    from detector.evaluate_detector import build_reference, evaluate_events
    from detector.evaluation_pipeline import selected_entries, snapshot
    from detector.inference import aggregate_scores, temporal_events
    from detector.make_windows import WindowConfig
    from detector.run_detector import infer_for_detector, load_detector
    from detector.window_pipeline import check_artifact, read_npz

    if a.output.exists():
        raise FileExistsError(f'Output already exists: {a.output}')
    root=a.data_root.resolve()/'continuous_videos'
    report=a.report
    metadata=read(report/'manifest.json')
    version=metadata['dataset_version']
    base=root/'datasets'/version
    _,_,records=snapshot(base,version)
    source=metadata['readiness']['assets']['video']
    candidates=[(k,r) for k,r in records.items() if r.sha256==source['sha256']
                and r.timeline_sha256==metadata['timeline']['fingerprint']]
    if len(candidates)>1:
        candidates=[(k,r) for k,r in candidates if Path(r.video_path).name==Path(source['path']).name]
    (rid,record),=candidates
    vid=root/record.video_path
    validated=verify_report(report,vid)
    events=read(report/'events.json')
    assert read(report/'summary.json')['detection_completed']
    run=validated['readiness']['assets']
    d=run['detector']['manifest']
    model,post,m=load_detector(base/'detectors'/validated['detector_run'],require_approved=True)
    assert m==d
    timeline=probe_video(vid,str(a.ffprobe))
    assert timeline.fingerprint==records[rid].timeline_sha256
    assert timeline.fingerprint==validated['timeline']['fingerprint']
    cached=read(a.cache/'manifest.json')
    assert cached['inputs']['source_sha256']==run['video']['sha256'] and cached['inputs']['timeline']==timeline.fingerprint
    assert cached['inputs']['pose_model_sha256']==run['pose_model']['sha256']
    cache_fp=check_artifact(a.cache,cached['inputs'],{'raw.npz'})
    pre=PreprocessConfig(**m['provenance']['preprocessing'])
    assert cached['inputs']['extraction']==dict(cut_threshold=pre.cut_threshold,max_source_gap=pre.max_source_gap)
    assert cached['inputs']['implementation_sha256']==sha(Path(extract_continuous.__code__.co_filename))
    proc=preprocess_continuous(read_npz(a.cache/'raw.npz'),pre)
    arrays=read_npz(report/'timeline.npz')
    assert all(np.array_equal(arrays[k],proc[k],equal_nan=True) for k in arrays)
    result=infer_for_detector(model,proc,m,preprocessing=pre,window=WindowConfig(**m['provenance']['window']),
                              pose_model_sha256=run['pose_model']['sha256'],recording_id=rid)
    keys=('start_time_s','end_time_s','source_start_frame','source_end_frame','score','detector','score_type')
    def comparable(rows):return [{k:r[k] for k in keys} for r in rows]
    assert comparable(result['events'])==comparable(events)
    raw=np.array([w['score'] if w['score'] is not None else np.nan for w in result['windows']])
    aggregated=aggregate_scores(len(proc['timestamps']),[(w['resampled_start'],w['resampled_end']) for w in result['windows']],raw)
    aggregated[~proc['valid'].any(axis=1)]=np.nan
    _,smoothed=temporal_events(proc,aggregated,post)
    d5=base/'evaluations'/a.evaluation_run
    evaluation_manifest=read(d5/'manifest.json')
    check_artifact(d5,evaluation_manifest['inputs'],set(evaluation_manifest['outputs']))
    kind=m['detector_type']
    assert evaluation_manifest['inputs']['detectors'][kind]['fingerprint']==m['fingerprint']
    prior=read(d5/'raw_predictions.json')[kind][rid]
    identical=comparable(prior)==comparable(events)
    parity=dict(exact=identical,count_d7=len(events),count_d5=len(prior))
    if not identical:
        raw5=[]
        for f in (base/'evaluations/heldout_landmarks').iterdir():
            c=read(f/'manifest.json')
            if c['inputs']['source_sha256']==run['video']['sha256']:
                raw5=read_npz(f/'raw.npz')
        raw7=read_npz(a.cache/'raw.npz')
        parity.update(differing_raw_fields=[k for k in raw7 if not np.array_equal(raw7[k],raw5[k],equal_nan=True)],
                      event_field_differences=[{k:[a[k],b[k]] for k in keys if a[k]!=b[k]} for a,b in zip(events,prior)])
    with (report/'events.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    assert rows==[{k:'' if v is None else str(v) for k,v in csv_event(e).items()} for e in events]
    assert all(np.allclose(sum(e['prediction']['probabilities'].values()),1) and
               np.allclose(sum(e['family_probabilities'].values()),1) for e in events if 'prediction' in e)
    for e in events:
        if not e.get('visualization_path'):continue
        with Image.open(report/e['visualization_path']) as image:
            image.verify()
        v=e['visualization']; idx=np.array(e['candidate']['stroke_to_processing'])
        if v['frame']:
            point=asdict(map_feedback_frame(v['frame']['stroke_frame'],len(idx),TimelineContext(idx,proc)))
            assert json.loads(json.dumps(point))==v['frame']
        if v['reference_frame'] is not None:
            assert v['reference_frame']<len(references.load_reference(e['feedback']['stroke_type'])['mean_pose'])
        assert list(_highlight_ids(e['feedback']))==v['highlighted_landmarks']
    if validated['playback']['status']=='verified':
        pv=probe_video(report/validated['playback']['path'],str(a.ffprobe))
        assert pv.fingerprint==timeline.fingerprint and len(pv.timestamps)==len(timeline.timestamps)
    # Open annotations for scoring only after the automatic report and replay agree.
    split,_,records=snapshot(base,version)
    entries=selected_entries(root,base,{rid},records,split,str(a.ffprobe))
    truth=build_reference(entries)
    evaluation=evaluate_events({rid:[dict(e,recording_id=rid,prediction_id=e['event_id']) for e in events]},truth,[.30,.50,.70],.50)
    by_id={e['event_id']:e for e in events}; truth_labels={r.event_id:r.family for r in evaluation['truth']}
    primary={r['original_prediction_id']:r for r in evaluation['matched'] if r['threshold']==.5}
    outcomes=[]
    for e in events:
        match=primary.get(e['event_id']); truth_family=truth_labels[match['truth_id']] if match else None
        family=e.get('family')
        correct=family==truth_family if family and match else None
        native=e.get('feedback',{})
        outcomes.append(dict(event_id=e['event_id'],start_time_s=e['start_time_s'],end_time_s=e['end_time_s'],
            source_start_frame=e['source_start_frame'],source_end_frame=e['source_end_frame'],score=e['score'],
            detection_match=match,annotated_family=truth_family,predicted_family=family,
            predicted_family_confidence=e.get('family_probabilities',{}).get(family),
            predicted_class=e.get('prediction',{}).get('stroke'),detailed_confidence=e.get('prediction',{}).get('probability'),
            is_correct_family=correct,classification_status=e['classification_status'],
            candidate=e.get('candidate'),warnings=e.get('classification_warnings',[]),feedback_status=e['feedback_status'],
            native_sentence=native.get('sentence'),comparison=e['visualization_status']=='comparison',
            corrective=e['feedback_status']=='ok',incorrect_corrective=correct is False and e['feedback_status']=='ok',
            unmatched_feedback=not match and e['feedback_status'] in ('ok','no_major_difference','insufficient_evidence'),
            visualization=e.get('visualization'),reasons=e.get('reasons')))
    pooled=[r for r in evaluation['aggregate'] if r['level']=='overall']
    assert all(r['truth_count']==len(truth[rid]['truth']) for r in pooled)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.automatic-evaluation-',dir=a.output.parent) as tmp:
        stage=Path(tmp)/'stage';stage.mkdir()
        assert verify_report(report,vid)['fingerprint']==validated['fingerprint']
        dump(stage/'window_scores.json',result['windows'])
        np.savez_compressed(stage/'continuous_scores.npz',timestamps=proc['timestamps'],source_left=proc['source_left'],
                            source_right=proc['source_right'],aggregate_scores=aggregated,smoothed_scores=smoothed)
        dump(stage/'evaluation.json',dict(protocol='automatic_held_out_post_inference',parity=parity,pooled=pooled,
            outcomes=outcomes,unmatched_truth=[asdict(e) for t,e in evaluation['missed'] if t==.5]))
        shutil.copyfile(__file__,stage/Path(__file__).name)
        outputs={p.name:sha(p) for p in stage.iterdir()}
        provenance=dict(report_fingerprint=validated['fingerprint'],raw_cache_fingerprint=cache_fp,
            scoring_source='frozen_recording_annotations_after_automatic_report_publication',
            scoring_id_mapping={e['recording_id']:rid for e in events},supplementary_fingerprint=read(d5/'manifest.json')['fingerprint'],
            score_export='annotation-independent replay matched frozen D7 raw event scores and bounds exactly',
            invocation=[sys.executable,'-B',*sys.argv])
        bundle=dict(inputs=provenance,outputs=outputs)
        digest=fingerprint(bundle);dump(stage/'manifest.json',dict(bundle,fingerprint=digest))
        assert check_artifact(stage,provenance,set(outputs))==digest
        stage.rename(a.output)
    print('PILOT',json.dumps(dict(parity=parity,pooled=pooled,outcomes=outcomes,output=str(a.output),
        fingerprint=digest,checksums=outputs,manifest_sha256=sha(a.output/'manifest.json'),
        dashboard_bytes=sum(p.stat().st_size for p in report.rglob('*') if p.is_file()),
        cache_bytes=sum(p.stat().st_size for p in a.cache.iterdir()),
        post_bytes=sum(p.stat().st_size for p in a.output.iterdir()),
        dashboard_files=validated['outputs'],cache_fingerprint=cache_fp,playback=validated['playback'],
        pose_coverage=validated['pose_coverage'],scored_windows=validated['scored_windows']),ensure_ascii=True))
if __name__=='__main__':main()
