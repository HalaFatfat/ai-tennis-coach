"""Aggregate frozen continuous-video evaluations and pair them with controlled results.

Run with python -m evaluation.aggregate_continuous_evaluation.
"""
import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from demo.annotation_session import source_sha256 as sha
from evaluation.evaluate_automatic_strokes import verify_report
from detector.dataset import fingerprint
from detector.evaluate_detector import Event, evaluate_events
from detector.evaluation_pipeline import snapshot
from detector.window_pipeline import check_artifact, read_npz
from models.families import FAMILIES

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def csv_read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def csv_write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v
                          for k,v in r.items()} for r in rows)

def valid(path):
    m=read(path/'manifest.json')
    assert check_artifact(path,m['inputs'],set(m['outputs']))==m['fingerprint']
    return m

def rate(num,den):
    return num/den if den else None

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset-version',required=True)
    parser.add_argument('--report-root',type=Path,required=True)
    parser.add_argument('--detector-run',required=True)
    parser.add_argument('--official-evaluation-run',required=True)
    parser.add_argument('--comparison-evaluation-run',required=True)
    parser.add_argument('--controlled-evaluation',type=Path,required=True)
    a=parser.parse_args()
    data=a.data_root.resolve()
    root=data/'continuous_videos'
    base=root/'datasets'/a.dataset_version
    parent=a.report_root.resolve()
    if a.output.exists():
        raise FileExistsError(f'Output already exists: {a.output}')
    split,assignments,records=snapshot(base,a.dataset_version)
    subset={r['recording_id']:r for r in assignments if r['split']=='test'}
    if not split['frozen'] or not subset:
        raise ValueError('Expected a nonempty frozen held-out partition')
    d5_folder=base/'evaluations'/a.comparison_evaluation_run
    d5=valid(d5_folder)
    official=valid(base/'evaluations'/a.official_evaluation_run)
    d6_folder=a.controlled_evaluation.resolve()
    d6=valid(d6_folder)
    d5_truth=csv_read(d5_folder/'ground_truth.csv')
    d5_regions=csv_read(d5_folder/'evaluation_regions.csv')
    detector_manifest=read(base/'detectors'/a.detector_run/'manifest.json')
    kind=detector_manifest['detector_type']
    assert d5['inputs']['detectors'][kind]['fingerprint']==detector_manifest['fingerprint']
    prior=read(d5_folder/'raw_predictions.json')[kind]
    keys=('start_time_s','end_time_s','score','source_start_frame','source_end_frame','detector','score_type')
    detector=detector_manifest['fingerprint']
    reports={}
    for folder in parent.iterdir():
        if not (folder/'index.html').is_file() or not (folder/'manifest.json').is_file():
            continue
        candidate=read(folder/'manifest.json')
        if candidate.get('detector_run')!=a.detector_run:
            continue
        source=candidate['readiness']['assets']['video']
        for rid in subset:
            record=records[rid]
            if (record.sha256,record.timeline_sha256)==(source['sha256'],candidate['timeline']['fingerprint']):
                if rid in reports:
                    raise ValueError(f'Multiple reports for {rid}; provide an unambiguous report root')
                reports[rid]=folder
    if set(reports)!=set(subset):
        raise ValueError(f'Missing frozen reports: {sorted(set(subset)-set(reports))}')
    reference={}
    predictions={}
    outputs={}
    outcomes={}
    browser={}
    per_truth={}
    for rid in sorted(subset):
        report=reports[rid]
        name=report.name
        raw=valid(parent/(name+'_raw_cache'))
        post_folder=parent/(name+'_post_inference')
        post=valid(post_folder)
        artifact=verify_report(report,root/records[rid].video_path)
        summary=read(report/'summary.json')
        asset=artifact['readiness']['assets']
        assert asset['detector']['manifest']['fingerprint']==detector and summary['detection_completed']
        assert artifact['timeline']['fingerprint']==records[rid].timeline_sha256
        assert asset['video']['sha256']==records[rid].sha256 and raw['inputs']['source_sha256']==records[rid].sha256
        assert post['inputs']['report_fingerprint']==artifact['fingerprint']
        assert post['inputs']['raw_cache_fingerprint']==raw['fingerprint']
        post_eval=read(post_folder/'evaluation.json')
        browser_path=post_folder/'browser_verification.json'
        browser[rid]=read(browser_path) if browser_path.is_file() else None
        outputs[rid]=dict(report_path=os.path.relpath(report/'index.html',a.output),report_fingerprint=artifact['fingerprint'],
                          report_manifest_sha256=sha(report/'manifest.json'),
                          report_size=sum(p.stat().st_size for p in report.rglob('*') if p.is_file()),
                          raw_cache_fingerprint=raw['fingerprint'],raw_manifest_sha256=sha(parent/(name+'_raw_cache')/'manifest.json'),
                          raw_size=sum(p.stat().st_size for p in (parent/(name+'_raw_cache')).iterdir()),
                          post_fingerprint=post['fingerprint'],post_manifest_sha256=sha(post_folder/'manifest.json'),
                          post_size=sum(p.stat().st_size for p in post_folder.iterdir()),
                          screenshot=os.path.relpath(post_folder/'dashboard.png',a.output) if (post_folder/'dashboard.png').is_file() else None,
                          playback=artifact.get('playback'),pose=artifact['pose_coverage'],summary=summary)
        events=read(report/'events.json')
        assert len(events)==len(post_eval['outcomes'])
        assert post_eval['parity']['exact']==([tuple(e[k] for k in keys) for e in events]==[tuple(e[k] for k in keys) for e in prior[rid]])
        grid=read_npz(report/'timeline.npz')['timestamps']
        for event in events:
            lo,hi=np.searchsorted(grid,[event['start_time_s']-1e-9,event['end_time_s']-1e-9])
            assert [int(lo),int(hi)]==[event['processing_start_frame'],event['processing_end_frame']]
        predictions[rid]=[dict(e,recording_id=rid,prediction_id=e['event_id']) for e in events]
        native_by_id={e['event_id']:e for e in events}
        outcomes.update({(rid,e['event_id']):dict(e,recording_id=rid,player_id=records[rid].player_id,
                                                 camera_angle=records[rid].camera_angle,
                                                 visualization_status=native_by_id[e['event_id']]['visualization_status'])
                         for e in post_eval['outcomes']})
        truth=[Event(rid,r['event_id'],float(r['start']),float(r['end']),r['family'])
               for r in d5_truth if r['recording_id']==rid]
        regions=[(float(r['start']),float(r['end'])) for r in d5_regions if r['recording_id']==rid]
        reference[rid]=dict(truth=truth,regions=regions,player_id=records[rid].player_id,camera_angle=records[rid].camera_angle,
                            source_start=artifact['timeline']['first_pts_s'],source_end=artifact['timeline']['end_pts_s'])
        per_truth.update({(rid,t.event_id):t for t in truth})

    result=evaluate_events(predictions,reference,[.3,.5,.7],.5)
    old=read(d5_folder/'comparison.json')['detectors'][kind]
    pooled=[r for r in result['aggregate'] if r['level']=='overall']
    assert all(r['truth_count']==len(per_truth) for r in pooled)
    for rid,d in outputs.items():
        name=reports[rid].name
        saved=read(parent/(name+'_post_inference')/'evaluation.json')['pooled']
        for actual,expected in zip([r for r in result['aggregate'] if r['level']=='recording' and r['group']==rid],saved):
            assert all(actual[k]==expected[k] for k in expected if k not in ('level','group'))
    matched=[]
    confusion={x:{y:0 for y in FAMILIES} for x in FAMILIES}
    d6_rows=read(d6_folder/'held_out/feedback.json')
    controlled={ (r['recording_id'],f'truth-{int(r["event_id"].split("_S")[-1])}'):r for r in d6_rows}
    assert set(controlled)==set(per_truth)
    assert all(r['annotated_family']==per_truth[k].family and
            abs(r['start_time_s']-per_truth[k].start)<1e-9 and abs(r['end_time_s']-per_truth[k].end)<1e-9
            for k,r in controlled.items())
    for pair in result['matched']:
        if pair['threshold']!=.5:continue
        rid=pair['recording_id']; e=outcomes[rid,pair['original_prediction_id']]
        t=per_truth[rid,pair['truth_id']]; c=controlled[rid,pair['truth_id']]
        classified=e['classification_status']=='classified'
        correct=classified and e['predicted_family']==t.family
        if classified:confusion[t.family][e['predicted_family']]+=1
        matched.append(dict(recording_id=rid,player_id=e['player_id'],camera_angle=e['camera_angle'],
            event_id=e['event_id'],fragment_id=pair['prediction_id'],truth_id=t.event_id,annotated_family=t.family,
            temporal_iou=pair['iou'],predicted_family=e['predicted_family'],family_confidence=e['predicted_family_confidence'],
            detailed_class=e['predicted_class'],classified=classified,correct_family=correct,
            part_c_status=e['feedback_status'],comparison=e['comparison'],corrective=e['corrective'],
            incorrect_corrective=classified and not correct and e['corrective'],
            d6_event_id=c['event_id'],d6_classified=c['classification_status']=='classified',
            d6_predicted_family=c.get('family'),d6_correct=bool(c.get('family_agrees'))))
    events=list(outcomes.values())
    matched_ids={(x['recording_id'],x['event_id']) for x in matched}
    incorrect_ids={(x['recording_id'],x['event_id']) for x in matched if x['classified'] and not x['correct_family']}
    correct_ids={(x['recording_id'],x['event_id']) for x in matched if x['correct_family']}
    status=lambda rows:dict(Counter(r['feedback_status'] for r in rows))
    def event_stats(rows):
        return dict(raw_events=len(rows),classifiable=sum(e['classification_status']=='classified' for e in rows),
                    unsupported=sum(e['classification_status']=='unavailable' for e in rows),
                    classification_failures=sum(e['classification_status']=='failed' for e in rows),
                    duration_or_fps_warnings=sum(bool(e['warnings']) for e in rows),feedback=status(rows),
                    visualization_failures=sum(e['visualization_status']=='failed' for e in rows),
                    comparisons=sum(e['comparison'] for e in rows),corrective=sum(e['corrective'] for e in rows))
    def e2e(ms,total,fragments):
        hits=len(ms); cls=sum(m['classified'] for m in ms); right=sum(m['correct_family'] for m in ms)
        return dict(annotated_strokes=total,evaluated_fragments=fragments,matched=hits,matched_classified=cls,
                    matched_correct=right,detection_recall=rate(hits,total),classification_coverage=rate(cls,hits),
                    conditional_accuracy=rate(right,cls),end_to_end_stroke_success=rate(right,total),
                    end_to_end_event_precision=rate(right,fragments))
    bygroup={}
    keymap={'recording':'recording_id','player':'player_id','camera_angle':'camera_angle'}
    for level,key in keymap.items():
        bygroup[level]=[]
        for r in result['aggregate']:
            if r['level']!=level or r['threshold']!=.5:continue
            g=r['group']; subset_events=[e for e in events if e[key]==g]
            m=[e for e in matched if e[key]==g]
            bygroup[level].append(dict(r,**event_stats(subset_events),**e2e(m,r['truth_count'],r['prediction_count'])))
    family=[]
    for r in result['families']:
        if r['threshold']!=.5:continue
        f=r['stroke_family']; m=[x for x in matched if x['annotated_family']==f]
        family.append(dict(r,matched_classified=sum(x['classified'] for x in m),matched_correct=sum(x['correct_family'] for x in m),
                           conditional_accuracy=rate(sum(x['correct_family'] for x in m),sum(x['classified'] for x in m)),
                           end_to_end_stroke_success=rate(sum(x['correct_family'] for x in m),r['truth_count'])))
    expected=pooled[1]
    core=e2e(matched,expected['truth_count'],expected['prediction_count'])
    outcome_cohorts={}
    for label,ids in [('matched_correct_family',correct_ids-incorrect_ids),('matched_incorrect_family',incorrect_ids),
                      ('matched_unclassified',matched_ids-correct_ids-incorrect_ids),
                      ('unmatched',set(outcomes)-matched_ids)]:
        allrows=[outcomes[x] for x in sorted(ids)]
        outcome_cohorts[label]=dict(event_stats(allrows),event_ids=[f'{x[0]}/{x[1]}' for x in sorted(ids)])
    candidates=[e['candidate'] for e in events if e['candidate'] is not None]
    dist=lambda seq:dict(zip(('min','q1','median','q3','max'),map(float,np.percentile(seq,[0,25,50,75,100])))) if seq else None
    failures=[dict(recording=e['recording_id'],event=e['event_id'],status=e['classification_status'],reasons=e['reasons'])
              for e in events if e['classification_status']!='classified' or e['feedback_status'] in ('failed','missing_reference')
              or e['visualization_status']=='failed']
    d6_comp=dict(total=len(controlled),classifiable=sum(r['classification_status']=='classified' for r in controlled.values()),
                 correct=sum(bool(r.get('family_agrees')) for r in controlled.values()),
                 paired_strokes=len(matched),paired_d6_classifiable=sum(x['d6_classified'] for x in matched),
                 paired_d6_correct=sum(x['d6_correct'] for x in matched),
                 paired_d7_classifiable=core['matched_classified'],paired_d7_correct=core['matched_correct'],
                 paired_both_classifiable=sum(x['d6_classified'] and x['classified'] for x in matched),
                 paired_both_correct=sum(x['d6_correct'] and x['correct_family'] for x in matched))
    fragment_count=Counter((r.recording_id,r.original_prediction_id) for r in result['evaluated'])
    overlap=lambda x,y:max(0,min(x.end,y.end)-max(x.start,y.start)) if x.recording_id==y.recording_id else 0
    missed=[e for t,e in result['missed'] if t==.5]
    multi=[dict(prediction=asdict(p),truth_ids=[t.event_id for t in hits])
           for p in result['evaluated'] if len(hits:=[t for t in per_truth.values() if overlap(t,p)>=.25*(t.end-t.start)])>=2]
    problems=dict(misses_no_overlap=sum(not any(overlap(t,p) for p in result['evaluated']) for t in missed),
                  misses_with_overlap=sum(any(overlap(t,p) for p in result['evaluated']) for t in missed),
                  multi_stroke_fragments=multi)
    summary=dict(protocol='exploratory_automatic_repeated_held_out',detection=pooled,
        d5_matches_exact=pooled==old['pooled'],accounting=result['accounting'],end_to_end=core,
        counting_convention='Detection and correct-event precision count eligible fragments. Classification and feedback outcomes are counted once per original event.',
        fragmented_original_events=[list(k) for k,v in fragment_count.items() if v>1],
        class_feedback=event_stats(events),feedback_cohorts=outcome_cohorts,confusion=confusion,
        candidate_frames=dist([r['frame_count'] for r in candidates]),candidate_duration_seconds=dist([r['duration_s'] for r in candidates]),
        predicted_family=dict(Counter(e['predicted_family'] for e in events if e['predicted_family'])),
        feedback_by_predicted_family={f:event_stats([e for e in events if e['predicted_family']==f]) for f in FAMILIES},
        d6_comparison=d6_comp,failure_modes=problems,groups=bygroup,annotated_family=family,artifact_refs=outputs,browsers=browser,failures=failures,
        missed_primary=[asdict(e) for t,e in result['missed'] if t==.5])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.continuous-summary-',dir=a.output.parent) as tmp:
        stage=Path(tmp)/'stage';stage.mkdir()
        write(stage/'summary.json',summary)
        write(stage/'end_to_end.json',core)
        write(stage/'feedback_summary.json',outcome_cohorts)
        write(stage/'controlled_d6_comparison.json',d6_comp)
        write(stage/'dashboard_references.json',outputs)
        csv_write(stage/'detection_metrics.csv',result['aggregate'])
        for level,details in bygroup.items():csv_write(stage/f'per_{level}_metrics.csv',details)
        csv_write(stage/'per_family_metrics.csv',family)
        csv_write(stage/'detection_family_recall.csv',result['families'])
        csv_write(stage/'matched_event_classification.csv',matched)
        csv_write(stage/'all_event_outcomes.csv',events)
        shutil.copyfile(__file__,stage/Path(__file__).name)
        helper=Path(__file__).with_name('evaluate_automatic_strokes.py')
        shutil.copyfile(helper,stage/helper.name)
        content={p.name:sha(p) for p in sorted(stage.iterdir())}
        provenance=dict(dataset_version=a.dataset_version,split_fingerprint=split['split_fingerprint'],
            detector_fingerprint=detector,original_d5_fingerprint=official['fingerprint'],
            supplementary_d5_fingerprint=d5['fingerprint'],controlled_d6_fingerprint=d6['fingerprint'],
            recording_artifacts={rid:{k:v for k,v in d.items() if k.endswith('fingerprint')} for rid,d in outputs.items()},
            invocation=[sys.executable,'-B',*sys.argv])
        bundle=dict(inputs=provenance,outputs=content)
        digest=fingerprint(bundle);write(stage/'manifest.json',dict(bundle,fingerprint=digest))
        assert valid(stage)['fingerprint']==digest
        stage.rename(a.output)
    print('AGGREGATE',json.dumps(dict(fingerprint=digest,files=len(content)+1,bytes=sum(p.stat().st_size for p in a.output.iterdir()),
        manifest_sha256=sha(a.output/'manifest.json'),summary_sha256=content['summary.json'],metrics=core,
        detection=pooled,feedback=outcome_cohorts,d6=d6_comp,failures=failures)),flush=True)

if __name__=='__main__':
    main()
