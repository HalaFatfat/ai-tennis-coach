"""Analyze supplied stroke intervals using frozen landmarks, Streams and expert feedback.

Run from the repository root with python -m evaluation.evaluate_controlled_strokes.
Part C resolves expert references from the supplied collection's parent directory.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import cv2
import numpy as np

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False), encoding='utf-8')

def inventory(paths):
    from demo.annotation_session import source_sha256 as sha

    return {str(f):sha(f) for p in paths if p.exists() for f in (sorted(p.rglob('*')) if p.is_dir() else [p]) if f.is_file()}

def group(rows):
    from models.families import FAMILIES

    classified=[r for r in rows if r['classification_status']=='classified']
    good=[r for r in classified if r['family_agrees']]
    wrong=[r for r in classified if not r['family_agrees']]
    statuses=lambda items: dict(Counter(r['feedback_status'] for r in items))
    return dict(attempted=len(rows), classified=len(classified), correct=len(good),
                unsupported=dict(Counter(r['outcome'] for r in rows if r not in classified)),
                warnings=sum(bool(r.get('classification_warnings')) for r in rows),
                below_two=sum(r['grid_frames']>0 and r['grid_duration_s']<2 for r in rows),
                below_two_classified=sum(r['grid_duration_s']<2 for r in classified),
                panels=sum(bool(r.get('visualization_path')) for r in rows),
                comparisons=sum(r['visualization_status']=='comparison' for r in rows),
                panel_statuses=dict(Counter(r['visualization_status'] for r in rows if r.get('visualization_path'))),
                mapping_modes=dict(Counter(r['visualization']['frame']['source_mapping'] for r in rows
                    if r.get('visualization',{}).get('frame'))),
                failures=[r['event_id'] for r in rows if r['visualization_status']=='failed'],
                feedback=statuses(rows), feedback_correct=statuses(good), feedback_incorrect=statuses(wrong),
                reference_classes=dict(Counter(r['feedback']['stroke_type'] for r in rows if r.get('feedback',{}).get('stroke_type'))),
                grid_distribution={key:dict(zip(('min','q1','median','q3','max'),map(float,np.percentile(
                    [r['grid_frames'] for r in items],[0,25,50,75,100])))) for key,items in
                    [('all',rows),('classified',classified),('unsupported',[r for r in rows if r not in classified])] if items},
                confusion=[[sum(r['annotated_family']==a and r.get('family')==b for r in classified) for b in FAMILIES] for a in FAMILIES])

def main():
    start=time.monotonic()
    ap=argparse.ArgumentParser()
    for n in ('collection-root','pose-model','classifier-dir','output'):
        ap.add_argument('--'+n,type=Path,required=True)
    for n in ('dataset-version','window-run','evaluation-run','ffprobe','device'):
        ap.add_argument('--'+n,required=True)
    ap.add_argument('--context-frames',type=int,choices=[0],required=True)
    a=ap.parse_args()
    assert a.device=='cpu'
    root=a.collection_root.resolve()
    base=root/'datasets'/a.dataset_version
    os.environ['TENNIS_DATA_ROOT']=str(root.parent)
    from analysis import feedback, references
    from demo.annotation_session import source_sha256 as sha
    from demo.demo_assets import inspect_classifier, inspect_reference, inspect_statistics
    from demo.overlay import TimelineContext, map_feedback_frame
    from demo.pipeline import classify_events, coach_event, event_records
    from detector.continuous import PreprocessConfig, preprocess_continuous
    from detector.dataset import fingerprint
    from detector.evaluation_pipeline import INFERENCE_PROTOCOL, OFFICIAL_FILES, selected_entries, snapshot
    from detector.window_pipeline import check_artifact, read_npz
    from models.families import FAMILIES
    split, assignments, records=snapshot(base,a.dataset_version)
    if not split['frozen']:
        raise ValueError('Controlled evaluation requires a frozen split')
    roles={r['recording_id']:('development' if r['split']=='development' else 'held_out') for r in assignments}
    d5=base/'evaluations'/a.evaluation_run
    dm=load(d5/'manifest.json')
    check_artifact(d5,dm['inputs'],OFFICIAL_FILES)
    assert dm['inputs']['split_fingerprint']==split['split_fingerprint']
    wdir=base/'windows'/a.window_run; wm=load(wdir/'manifest.json')
    check_artifact(wdir,wm['inputs'],{'windows.npz','windows.csv','quality.json'})
    assert wm['inputs']['split_fingerprint']==split['split_fingerprint']
    processed_dir=base/'landmarks'/a.window_run/'processed'
    processed_manifest=load(processed_dir/'manifest.json')
    assert check_artifact(processed_dir,processed_manifest['inputs'],set(processed_manifest['outputs']))==wm['inputs']['processed_fingerprint']
    assert wm['inputs']['sources'].keys()=={k for k,v in roles.items() if v=='development'}
    rawdir=base/'landmarks'/a.window_run/'raw'; rm=load(rawdir/'manifest.json'); ri=rm['inputs']
    assert check_artifact(rawdir,ri,{f'{k}.npz' for k in ri['sources']})==rm['fingerprint']
    pose=sha(a.pose_model)
    pre=PreprocessConfig(**dm['inputs']['detectors']['motion']['provenance']['preprocessing'])
    assert pose==ri['pose_model_sha256']==dm['inputs']['pose_model_sha256']
    assert (ri['cut_threshold'],ri['max_source_gap'])==(pre.cut_threshold,pre.max_source_gap)
    deps={n:version(n) for n in ('numpy','pandas','mediapipe','torch','matplotlib','Pillow','scipy')}
    deps['opencv']=cv2.__version__
    assert ri['dependencies']['opencv']==cv2.__version__
    assert all(ri['dependencies'][n]==deps[n] for n in ('pandas','numpy','mediapipe'))
    paths=[base/n for n in ('annotations','splits','detectors','landmarks','windows','development_evaluations','evaluations')]
    paths += [references.references_dir(),a.classifier_dir,a.pose_model]
    before=inventory(paths)
    caches={}
    for parent in ('development_evaluations/validation_landmarks','evaluations/heldout_landmarks'):
        directory=base/parent
        for p in sorted(directory.iterdir()) if directory.is_dir() else ():
            if not (p/'manifest.json').is_file():continue
            cm=load(p/'manifest.json'); ci=cm['inputs']
            matches=[k for k,r in records.items() if ci['source_sha256']==r.sha256 and ci['timeline']==r.timeline_sha256]
            if not matches:
                continue
            name,=matches
            assert name not in caches and ci['preprocessing']==asdict(pre)
            assert ci['algorithm']==ri['algorithm'] and ci['inference_protocol']==INFERENCE_PROTOCOL and ci['pose_model_sha256']==pose
            assert ci['dependencies']==dict(opencv=cv2.__version__,numpy=deps['numpy'],mediapipe=deps['mediapipe'])
            check_artifact(p,ci,{'raw.npz','processed.npz'})
            caches[name]=(p,cm['fingerprint'])
    missing=set(roles)-set(caches)-set(ri['sources'])
    if missing:
        raise ValueError(f'No compatible pose cache for {sorted(missing)}')
    # Compare both cache paths wherever the tracker settings are equivalent.
    parity={}
    comparable_sources=(set(caches) & set(ri['sources'])) - set(ri['tracker_reset_frames'])
    for n in sorted(comparable_sources):
        x,y=read_npz(rawdir/f'{n}.npz'),read_npz(caches[n][0]/'raw.npz')
        equal={k:bool(np.array_equal(x[k],y[k],equal_nan=True)) for k in x}
        assert set(x)==set(y) and all(equal.values()),f'Meaningful cache incompatibility: {n} {equal}'
        z=preprocess_continuous(x,pre)
        cached=read_npz(caches[n][0]/'processed.npz')
        assert set(z)==set(cached) and all(np.array_equal(z[k],cached[k],equal_nan=True) for k in z), f'Preprocessing parity failed: {n}'
        parity[n]='raw and processed arrays equal, including masks, PTS and source brackets'
    settings=SimpleNamespace(classifier_dir=a.classifier_dir,device=a.device)
    streams=inspect_classifier(settings)
    stats=inspect_statistics()
    refs={k:inspect_reference(k,references.references_dir()) for k in feedback.STROKES}
    feedback._reference.cache_clear()
    readiness=dict(classification_ready=True,feedback_ready=True,assets=dict(references=refs))
    print('CACHE PARITY VERIFIED',parity,flush=True)
    entries=selected_entries(root,base,set(roles),records,split,a.ffprobe)
    expected_strokes=sum(len(e.tables['strokes']) for e in entries)
    videos={e.recording.recording_id:{'sha256':e.recording.sha256,'timeline':e.timeline.fingerprint,
                'annotations':split['inputs'][e.recording.recording_id]['checksums']} for e in entries}
    def strip_paths(value):
        if isinstance(value,dict):return {k:(Path(v).name if k=='path' else strip_paths(v)) for k,v in value.items()}
        if isinstance(value,list):return [strip_paths(v) for v in value]
        return value
    prov=dict(protocol='controlled_ground_truth_supplied_stroke_analysis',dataset=a.dataset_version,
        split_fingerprint=split['split_fingerprint'],window_fingerprint=wm['fingerprint'],evaluation_fingerprint=dm['fingerprint'],
        invocation=[sys.executable,'-B',*sys.argv],runner_sha256=sha(Path(__file__)),python=sys.version,
        dependencies=deps, pre=asdict(pre), device=a.device,context_frames=a.context_frames, videos=videos,
        source_cut_overrides=ri['tracker_reset_frames'],cache_parity=parity,d3_raw_fingerprint=rm['fingerprint'],
        caches={k:{'kind':'D5 processed','fingerprint':v[1]} if (v:=caches.get(k)) else
                {'kind':'D3 raw, reprocessed in memory','sha256':rm['outputs'][f'{k}.npz']} for k in videos},
        classifier=strip_paths(streams),references=strip_paths(refs),statistics=strip_paths(stats),pose_model_sha256=pose,
        assets_preservation_files=len(before),renderer_size=[960,600],ffprobe_version=__import__('subprocess').check_output(
        [a.ffprobe,'-version'],text=True).splitlines()[0])
    print('PREFLIGHT PASS',round(time.monotonic()-start,2),parity,flush=True)
    assert not a.output.exists()
    rows=[]
    outputs=set()
    def build(stage):
        shutil.copyfile(__file__,stage/Path(__file__).name)
        for part in ('development','held_out'):
            (stage/part/'visualizations').mkdir(parents=True)
        for entry in entries:
            n=entry.recording.recording_id
            raw=read_npz(caches[n][0]/'raw.npz' if n in caches else rawdir/f'{n}.npz')
            proc=read_npz(caches[n][0]/'processed.npz') if n in caches else preprocess_continuous(raw,pre,cut_frames=ri['tracker_reset_frames'].get(n,()))
            timeline=entry.timeline
            assert np.array_equal(raw['source_pts'],timeline.timestamps) and np.array_equal(proc['source_pts'],timeline.timestamps)
            assert float(raw['source_end'])==float(proc['source_end'])==timeline.end_time
            assert np.array_equal(raw['source_frames'],np.arange(len(timeline.timestamps)))
            strokes=entry.tables['strokes']
            events=event_records([dict(start_time_s=timeline.boundary_time(t.start_frame),end_time_s=timeline.boundary_time(t.end_frame)) for t in strokes],proc)
            for i,(e,t) in enumerate(zip(events,strokes),1):
                lo,hi=e['processing_start_frame'],e['processing_end_frame']
                indices=np.flatnonzero((proc['timestamps']>=e['start_time_s']-1e-9)&(proc['timestamps']<e['end_time_s']-1e-9))
                assert np.array_equal(indices,np.arange(lo,hi))
                e.update(event_id=f'{n}_S{i:03d}',recording_id=n,player_id=entry.recording.player_id,partition=roles[n],
                         annotated_family=t.stroke_type,source_start_frame=t.start_frame,source_end_frame=t.end_frame,
                         grid_frames=hi-lo,grid_duration_s=(hi-lo)/float(proc['fps']),selected_processing_indices=indices.tolist())
            classified=classify_events(events,proc,settings,readiness,0)
            for event,stroke,indices in classified:
                assert indices.tolist()==event['selected_processing_indices']
                assert not set(event['prediction']['probabilities'])-set(feedback.STROKES)
                coach_event(event,stroke,indices,proc,readiness,stage/roles[n],(960,600),None)
                event['family_agrees']=event['family']==event['annotated_family']
                event['feedback_family_mismatch']=not event['family_agrees'] and bool(event.get('feedback'))
                event['outcome']='classified'
                v=event.get('visualization')
                if v and v['frame']:
                    context=TimelineContext(indices,proc)
                    point=asdict(map_feedback_frame(v['frame']['stroke_frame'],len(indices),context))
                    assert point==v['frame']
                    assert timeline.timestamps[point['source_frame']]==point['source_frame_pts_s']
                if v and v['reference_frame'] is not None:
                    ref=references.load_reference(event['feedback']['stroke_type'])
                    assert 0<=v['reference_frame']<len(ref['mean_pose'])
                if v and v['highlighted_landmarks']:
                    assert event['feedback_status']=='ok' and v['frame']
            for event in events:
                if event['classification_status']!='classified':
                    reason=event['reasons'].get('classification','')
                    event['outcome']=('minimum_frames' if reason.startswith('Only ') else 'invalid_pose_or_discontinuity'
                        if reason.startswith('Event crosses') else 'no_usable_span' if reason.startswith('Event has no') else 'classifier_failure')
                    event['family_agrees']=None
                    event['feedback_family_mismatch']=False
            rows.extend(events)
            print('RECORDING',n,len(events),len(classified),flush=True)
        assert len(rows)==len({e['event_id'] for e in rows})==expected_strokes and all(r.get('outcome') for r in rows)
        assert inventory(paths)==before, 'An approved input artifact changed during the run'
        for part in ('development','held_out'):
            items=[r for r in rows if r['partition']==part]
            partdir=stage/part
            dump(partdir/'feedback.json',items)
            columns=['event_id','recording_id','player_id','partition','source_start_frame','source_end_frame','start_time_s',
                     'end_time_s','annotated_family','grid_frames','grid_duration_s','selected_processing_indices',
                     'outcome','classification_status','family','family_agrees','feedback_family_mismatch','feedback_status',
                     'expert_reference_class','detailed_class','family_confidence','probabilities','family_probabilities',
                     'sentence','visualization_status','visualization_path','classification_warnings','reasons']
            with (partdir/'strokes.csv').open('w',newline='',encoding='utf-8') as handle:
                writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
                for r in items:
                    record={k:r.get(k) for k in columns}
                    pred=r.get('prediction',{}); fb=r.get('feedback',{})
                    record.update(expert_reference_class=fb.get('stroke_type'),detailed_class=pred.get('stroke'),
                                  family_confidence=(r.get('family_probabilities') or {}).get(r.get('family')),
                                  probabilities=pred.get('probabilities'),sentence=fb.get('sentence'))
                    writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in record.items()})
            summary=group(items)
            summary['recordings']={n:group([r for r in items if r['recording_id']==n]) for n in sorted({r['recording_id'] for r in items})}
            summary['families']={f:group([r for r in items if r['annotated_family']==f]) for f in FAMILIES}
            dump(partdir/'summary.json',summary)
        dump(stage/'summary.json',dict(family_order=FAMILIES,overall=group(rows),runtime_seconds=time.monotonic()-start))
        outputs.update(p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file())

    a.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.d6-',dir=a.output.parent) as temp:
        stage=Path(temp)/'stage'
        stage.mkdir()
        build(stage)
        manifest=dict(inputs=prov,outputs={n:sha(stage/n) for n in sorted(outputs)})
        digest=fingerprint(manifest)
        dump(stage/'manifest.json',dict(manifest,fingerprint=digest))
        assert check_artifact(stage,prov,outputs)==digest
        stage.rename(a.output)
    assert check_artifact(a.output,prov,outputs)==digest
    assert sha(a.output/Path(__file__).name)==prov['runner_sha256']
    print('COMPLETE',digest,'files',len(outputs)+1,'elapsed_s',round(time.monotonic()-start,3),flush=True)

if __name__=='__main__':
    main()
