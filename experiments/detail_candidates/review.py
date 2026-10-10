"""Blinded candidate review and conservative human-rating comparisons."""
import argparse
import html
import json
from pathlib import Path
import random
import math
import os

try:from .plan import digest
except ImportError:from plan import digest

DIMENSIONS=('naturalness','identity','lip_sync','detail')


def dimensions(kind):
    return DIMENSIONS if kind=='visual' else ('naturalness','identity','content','prosody')


def render(root):
    root=Path(root);result=json.loads((root/'results.json').read_text())
    plan=json.loads((root/'plan.json').read_text())
    if digest(root/'plan.json')!=result['plan_sha256']:raise ValueError('Review plan changed')
    expected={c['id']:c['payload'].get('text','') for c in plan['cases']}
    rows=result['rows'];mapping=[];cards=[]
    for case in sorted({r['case'] for r in rows}):
        values=[r for r in rows if r['case']==case and r['status']=='complete']
        # Deterministic per recorded suite, with the private key kept separate.
        random.Random(result['plan_sha256']+case).shuffle(values)
        for i,row in enumerate(values):
            file=Path(row['playable_path'])
            if digest(file)!=row['playable_sha256']:raise ValueError('Candidate changed before review')
            if not file.resolve().is_relative_to(root.resolve()):raise ValueError('Review media outside suite')
            label=chr(65+i)
            blind=root/'review-media'/f'{case}-{label}{file.suffix}'
            blind.parent.mkdir(exist_ok=True)
            if blind.exists():
                if digest(blind)!=row['playable_sha256']:raise ValueError('Blind review media changed')
            else:os.link(file,blind)
            media=str(blind.relative_to(root))
            mapping.append({'case':case,'label':label,'variant':row['variant'],'output_sha256':row['output_sha256']})
            tag='video' if result['kind']=='visual' else 'audio'
            script='' if tag=='video' else '<p>'+html.escape(expected[case])+'</p>'
            cards.append(f'<article><h2>{html.escape(case)} · {label}</h2>{script}<{tag} controls preload="metadata" src="{html.escape(media,quote=True)}"></{tag}></article>')
    failed=sum(r['status']!='complete' for r in rows)
    instruction='Compare '+', '.join(dimensions(result['kind']))+'. Rate each from 1 to 5.'
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Candidate review</title>
<style>body{background:#101827;color:#eef3ff;font:16px system-ui;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:20px}article{background:#1c293d;border-radius:16px;padding:16px}h1{font-size:24px}h2{font-size:16px}video,audio{width:100%;border-radius:10px}p{color:#c1ccdb;max-width:80ch}</style>
<h1>Candidate review</h1><p>'''+instruction+' Model and seed labels are hidden. Failed candidates: '+str(failed)+'.</p><main>'+''.join(cards)+'</main></html>'
    (root/'review.html').write_text(page)
    (root/'review-key.json').write_text(json.dumps(mapping,indent=2))
    template=[{'case':m['case'],'label':m['label'],'output_sha256':m['output_sha256'],
               'reviewer':'','ratings':{k:None for k in dimensions(result['kind'])}} for m in mapping]
    (root/'ratings-template.json').write_text(json.dumps(template,indent=2))


def assess(plan,result,key,ratings):
    if result.get('policy')!=plan['policy']:raise ValueError('Review protocol differs')
    cases={c['id'] for c in plan['cases']};baseline=plan['baseline_variant']
    variants={v['id'] for v in plan['variants']}
    fields=dimensions(plan['kind'])
    outputs={(r['case'],r['variant']):r for r in result['rows'] if r['status']=='complete'}
    lookup={(m['case'],m['label']):m for m in key}
    if len(lookup)!=len(key):raise ValueError('Duplicate blind review keys')
    scored={};seen=set()
    for rating in ratings:
        m=lookup.get((rating['case'],rating['label']))
        if m is None or m['case'] not in cases or m['variant'] not in variants:raise ValueError('Unknown candidate rating')
        output=outputs.get((m['case'],m['variant']))
        if output is None or m['output_sha256']!=output['output_sha256'] or rating.get('output_sha256')!=m['output_sha256']:
            raise ValueError('Human rating belongs to different candidate bytes')
        reviewer=rating['reviewer'].strip()
        if not reviewer:raise ValueError('Name each independent reviewer')
        identity=(m['case'],m['variant'],reviewer)
        if identity in seen:raise ValueError('Duplicate reviewer rating')
        seen.add(identity);values=rating['ratings']
        if set(values)!=set(fields) or any(type(v) not in (int,float) or not math.isfinite(v) or not 1<=v<=5 for v in values.values()):
            raise ValueError('Rate all four dimensions from 1 to 5')
        scored[identity]=values
    comparisons=[]
    for variant in sorted(variants-{baseline}):
        differences={d:[] for d in fields};missing=[]
        for case in sorted(cases):
            before={r for c,v,r in scored if c==case and v==baseline}
            after={r for c,v,r in scored if c==case and v==variant}
            if before!=after or len(before)<2:
                missing.append(case);continue
            for reviewer in before:
                for d in fields:differences[d].append(scored[(case,variant,reviewer)][d]-scored[(case,baseline,reviewer)][d])
        means={d:sum(values)/len(values) if values else None for d,values in differences.items()}
        # No weak case can be hidden by averaging gains in easier scenes.
        per_case_regression=any(any(scored[(case,variant,r)][d]<scored[(case,baseline,r)][d]
            for d in fields) for case in cases for c,v,r in scored
            if c==case and v==variant and (case,baseline,r) in scored)
        candidate={'variant':variant,'missing_or_unpaired_cases':missing,'mean_rating_difference':means,
                   'paired_ratings':len(differences['naturalness']),'individual_case_regression':per_case_regression}
        candidate['recommended_for_further_testing']=(not missing and not per_case_regression
            and all(v is not None and v>=0 for v in means.values()) and any(v>=.25 for v in means.values()))
        if plan['kind']!='visual':
            content_ok=all(outputs.get((case,variant),{}).get('content_recognition_match') is True
                and all(values['content']==5 for (c,v,r),values in scored.items() if c==case and v==variant)
                for case in cases)
            candidate['complete_content_assessed']=content_ok
            candidate['recommended_for_further_testing'] &= content_ok
        comparisons.append(candidate)
    return {'comparisons':comparisons,'production_promotion':False,'thresholds_calibrated':False,
        'scope':'Matched human ratings on this suite only; unseen-video validation still required'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--ratings',type=Path)
    args=parser.parse_args()
    if not args.ratings:render(args.root);return
    plan=json.loads((args.root/'plan.json').read_text());result=json.loads((args.root/'results.json').read_text())
    if digest(args.root/'plan.json')!=result['plan_sha256']:raise ValueError('Suite plan changed')
    for row in result['rows']:
        if row['status']=='complete' and digest(row['output_path'])!=row['output_sha256']:raise ValueError('Candidate changed after rating')
    report=assess(plan,result,json.loads((args.root/'review-key.json').read_text()),json.loads(args.ratings.read_text()))
    report['ratings_sha256']=digest(args.ratings)
    (args.root/'human-comparison.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
