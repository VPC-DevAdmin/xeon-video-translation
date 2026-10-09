"""Add a hash-verified baseline comparison after the neural benchmark completes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from metrics import NAMES,digest


def compare(result,baseline_review):
    datasets=result['datasets']
    if 'baseline' not in datasets:
        raise ValueError('A baseline neural run is required')
    baseline,candidate=datasets['baseline'],datasets['candidate']
    for key in ('policy','model_sha256','crop_size','fps','quality_report_sha256'):
        values=[d['identity'].get(key) for d in datasets.values()]
        if any(v is None for v in values) or any(v!=values[0] for v in values):
            raise ValueError(f'Benchmark protocol or model versions differ: {key}')
    if baseline_review.get('video_sha256')!=baseline['identity']['video_sha256']:
        raise ValueError('Baseline handoff review belongs to a different video')
    if baseline_review.get('source_sha256')!=datasets['source']['identity']['video_sha256']:
        raise ValueError('Baseline handoff review uses a different source grid')
    if baseline['status']!='complete' or candidate['status']!='complete' or candidate['partial_run'] or baseline['partial_run']:
        raise ValueError('Only completed full runs can be compared')
    a={r['id']:r for r in baseline['rows']};b={r['id']:r for r in candidate['rows']}
    if a.keys()!=b.keys():
        raise ValueError('Candidate and baseline window coverage differs')
    metrics={}
    for name in NAMES:
        pairs=[];excluded=[]
        for i in a:
            before,after=a[i],b[i]
            if (before['start_seconds'],before['end_seconds'],before['frames'])!=(after['start_seconds'],after['end_seconds'],after['frames']):
                raise ValueError('Candidate and baseline windows differ')
            x,y=before['metrics'][name],after['metrics'][name]
            # Fully assessed equal denominators only. Dropping difficult faces
            # must not make the candidate score look artificially better.
            if (x['status']!='measured' or y['status']!='measured' or x['coverage']!=1 or y['coverage']!=1
                or x['eligible_frames']!=y['eligible_frames']):
                excluded.append(i);continue
            pairs.append((i,x['value'],y['value'],x['assessed_frames']))
        total=sum(p[3] for p in pairs)
        old=sum(p[1]*p[3] for p in pairs)/total if total else None
        new=sum(p[2]*p[3] for p in pairs)/total if total else None
        metrics[name]={'baseline':old,'candidate':new,'difference':new-old if total else None,
                       'fully_assessed_paired_windows':len(pairs),'excluded_windows':excluded,
                       'paired_assessed_frames':total,
                       'paired_timeline_frames':sum(a[p[0]]['frames'] for p in pairs)}
    def key(row):return row['start_frame'],row['end_frame'],tuple(row['roi'])
    old={key(r):r for r in baseline_review.get('handoffs',[])}
    new={key(r):r for r in result['delivery_checks'].get('handoffs',[])}
    if not old or old.keys()!=new.keys():
        raise ValueError('Handoff review coverage differs or is missing')
    tails=[]
    for k in sorted(old):
        before,after=old[k]['appearance_transition'],new[k]['appearance_transition']
        total=k[1]-k[0]
        old_valid=sum(before['assessed_frames']);new_valid=sum(after['assessed_frames'])
        tails.append({'start_seconds':k[0]/25,'end_seconds':k[1]/25,
            'baseline_review_frames':before['review_frames'],'candidate_review_frames':after['review_frames'],
            'baseline_assessed_frames':old_valid,'candidate_assessed_frames':new_valid,'total_frames':total,
            'baseline_maximum_detail_step':before['maximum_ratio_step'] if old_valid==total else None,
            'candidate_maximum_detail_step':after['maximum_ratio_step'] if new_valid==total else None,
            'fully_assessed':old_valid==new_valid==total})
    return {'policy':'fully-assessed-baseline-comparison-v1','metrics':metrics,'handoffs':tails,
            'baseline_flagged_handoffs':sum(bool(t['baseline_review_frames']) for t in tails),
            'candidate_flagged_handoffs':sum(bool(t['candidate_review_frames']) for t in tails),
            'thresholds_calibrated':False,'perceptual_quality_certified':False,
            'quality_floor_pass':None,'quality_floor_reason':'No calibrated perceptual thresholds; human approval remains separate.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark',type=Path);parser.add_argument('--baseline-review',type=Path,required=True)
    parser.add_argument('--video',type=Path,required=True)
    args=parser.parse_args()
    result=json.loads(args.benchmark.read_text())
    review=json.loads(args.baseline_review.read_text())
    result['comparison']=compare(result,review)
    result['comparison']['provenance']={'script_sha256':digest(__file__),
        'report_script_sha256':digest(Path(__file__).with_name('report.py')),
        'baseline_review_sha256':digest(args.baseline_review),'neural_result_sha256':digest(args.benchmark)}
    output=args.benchmark.with_name('comparison.json')
    output.write_text(json.dumps(result,indent=2,allow_nan=False))
    from report import render
    render(result,args.benchmark.with_name('review.html'),args.video)
    print(output)


if __name__=='__main__':
    main()
