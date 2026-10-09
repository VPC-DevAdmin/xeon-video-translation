"""Standalone review page; only finite, assessed values are displayed."""
from __future__ import annotations
import argparse
import csv
import html
import json
from pathlib import Path
from metrics import NAMES

LABELS = {
 'global_aesthetic':'Scene aesthetics ↑','mouth_quality':'Mouth image quality ↑','face_quality':'Face image quality ↑',
 'lip_dynamics':'Lip movement diversity','head_motion_dynamics':'Head movement complexity',
 'eyebrow_dynamics':'Eyebrow movement','silent_lip_stability':'Silent mouth variation',
 'lip_sync':'Mouth/amplitude difference ↓ (proxy)',
}


def number(value):
    return 'Unassessed' if value is None else f'{value:.4f}'


def render(result,path,video=None):
    datasets=result['datasets'];names=list(datasets)
    body=[]
    for key in NAMES:
        cells=[]
        for name in names:
            m=datasets[name]['aggregate'][key]
            coverage='n/a' if m['coverage'] is None else f"{100*m['coverage']:.1f}%"
            cells.append(f"<td>{number(m['value'])}<small>{coverage} coverage · {m['measured_windows']}/{m['total_windows']} windows</small></td>")
        body.append('<tr><th>'+html.escape(LABELS[key])+'</th>'+''.join(cells)+'</tr>')
    candidate=datasets['candidate']
    worst=[]
    for key in ('mouth_quality','face_quality','lip_sync'):
        rows=[r for r in candidate['rows'] if r['metrics'][key]['value'] is not None]
        rows.sort(key=lambda r:r['metrics'][key]['value'],reverse=key=='lip_sync')
        for row in rows[:3]:
            m=row['metrics'][key]
            worst.append(f"<tr><td>{html.escape(LABELS[key])}</td><td><button type=button data-seek={row['start_seconds']}>{row['start_seconds']:.2f}–{row['end_seconds']:.2f}s</button></td><td>{number(m['value'])}</td><td>{100*m['coverage']:.1f}%</td></tr>")
    sync=result['delivery_checks']['syncnet']
    reliable=[s for s in sync if s['reliable']]
    uncertain=[s for s in sync if not s['reliable']]
    notices=[f"SyncNet: {len(reliable)}/{len(sync)} windows have sufficient confidence. Thresholds are provisional."]
    notices += [f"Review {s['start_seconds']:.2f}–{s['end_seconds']:.2f}s: unreliable sync estimate; not a pass." for s in uncertain]
    summary=result['delivery_checks']['summary']
    notices += [f"Speech review: {summary.get('timing_checked_lines',0)} lines checked, {summary.get('timing_failed_lines',0)} timing failures; {summary.get('review_required_lines',0)} recognizer reviews remain."]
    sample=f"{candidate['assessed_timeline_frames']}/{candidate['total_video_frames']} active-speaker frames"
    comparison=result.get('comparison')
    comparison_html=''
    if comparison:
        tails=comparison['handoffs']
        tail_rows=''.join(f"<tr><td>{t['start_seconds']:.2f}–{t['end_seconds']:.2f}s</td><td>{number(t['baseline_maximum_detail_step'])}</td><td>{number(t['candidate_maximum_detail_step'])}</td><td>{'Fully assessed' if t['fully_assessed'] else 'Unassessed frames remain'}</td></tr>" for t in tails)
        paired_rows=''.join(f"<tr><td>{html.escape(LABELS[k])}</td><td>{number(v['baseline'])}</td><td>{number(v['candidate'])}</td><td>{number(v['difference'])}</td><td>{v['fully_assessed_paired_windows']}/{len(candidate['rows'])}</td></tr>" for k,v in comparison['metrics'].items() if k in ('mouth_quality','face_quality'))
        comparison_html=f'''<h2>Handoff continuity</h2><p>Flagged transitions: <strong>{comparison['baseline_flagged_handoffs']} before → {comparison['candidate_flagged_handoffs']} now</strong>, across {len(tails)} handoffs. Detail steps are source-relative texture proxies with provisional thresholds.</p><table><tr><th>Review interval</th><th>Previous maximum step</th><th>Latest maximum step</th><th>Coverage</th></tr>{tail_rows}</table><h2>Matched speaking-face comparison</h2><p>Only fully assessed matching windows are included. Small raw-score changes can reflect encoding or detection differences; no calibrated perceptual significance is claimed.</p><table><tr><th>Metric</th><th>Previous</th><th>Latest</th><th>Difference</th><th>Paired windows</th></tr>{paired_rows}</table>'''
    sources=''.join(f"<details><summary>{html.escape(name)} provenance</summary><pre>{html.escape(json.dumps(data['identity'],indent=2))}</pre></details>" for name,data in datasets.items())
    media=f'<video id="video" controls preload="metadata" src="{html.escape(str(video),quote=True)}"></video>' if video else ''
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Translation quality benchmark</title>
<style>body{{margin:0;background:#101925;color:#eaf0f6;font:16px/1.5 system-ui}}main{{max-width:1180px;margin:auto;padding:32px}}h1{{font-size:30px}}h2{{margin-top:32px}}p,small{{color:#b7c9da}}video{{width:100%;max-height:560px;background:#000;border-radius:12px}}table{{width:100%;border-collapse:collapse;background:#172638}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #344759}}small{{display:block;font-size:12px}}.notice{{background:#263543;border-left:4px solid #ffd080;padding:14px}}pre{{white-space:pre-wrap;word-break:break-all;font-size:12px}}details{{padding:12px;border:1px solid #344759;margin-top:12px}}a{{color:#8ecfff}}.scroll{{overflow-x:auto}}button{{color:#a4d9ff;background:#213b54;border:1px solid #52728c;padding:5px 9px;border-radius:6px;cursor:pointer}}</style>
<main><h1>Translation quality benchmark</h1><p>THEval-derived offline adapter · {html.escape(sample)} · {'PARTIAL SMOKE RUN' if candidate['partial_run'] else 'full active-speaker run'}</p>{media}
<div class="notice">Raw measurements, not a realism percentage. There is no calibrated overall pass score. Source is English; candidate and baseline are Spanish. Motion values and mouth/amplitude differences depend on language and performance.</div>
<h2>Measured scorecard</h2><p>Raw model values use different scales; they are neither percentages nor a shared 1–5 rating. ↑ means higher predicted image quality. Movement metrics describe behavior; neither maximum movement nor zero movement is the goal. Coverage means the measurement succeeded; it does not establish model confidence. Missed faces remain visible in the coverage counts.</p>
<div class="scroll"><table><thead><tr><th>Metric</th>{''.join('<th>'+html.escape({'source':'English reference','baseline':'Previous Spanish','candidate':'Latest Spanish'}.get(n,n.title()))+'</th>' for n in names)}</tr></thead><tbody>{''.join(body)}</tbody></table></div>
{comparison_html}<h2>Lowest-scoring candidate windows</h2><p>Viewing priorities, not automatic defect classifications. Window averages can still hide a single poor frame; per-window JSON also includes image-quality minima and fifth percentiles.</p><table><tr><th>Measure</th><th>Time</th><th>Raw value</th><th>Coverage</th></tr>{''.join(worst)}</table>
<h2>Delivery checks and uncertainty</h2><ul>{''.join('<li>'+html.escape(n)+'</li>' for n in notices)}</ul>
<h2>Protocol</h2><p>The quality, head-pose, face-detection and speech-activity models execute on CUDA. MediaPipe landmarks execute on CPU inside this offline evaluator. No benchmark model enters the production pipeline.</p><ul>{''.join('<li>'+html.escape(a)+'</li>' for a in result['adaptations'])}</ul>
<p><a href="https://github.com/Newbyl/THEval">THEval source</a> · <a href="benchmark.json">Full neural results</a> · <a href="metrics.csv">Per-window CSV</a> · <a href="summary.csv">Summary CSV</a>. These scores are not comparable to the official leaderboard. {html.escape(result['overall_score_reason'])}</p>{sources}</main><script>document.querySelectorAll('[data-seek]').forEach(button=>button.addEventListener('click',()=>{{const video=document.querySelector('#video');if(video){{video.currentTime=Number(button.dataset.seek);video.scrollIntoView({{behavior:'smooth',block:'center'}});}}}}));</script></html>'''
    Path(path).write_text(page)
    with Path(path).with_name('metrics.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['video','window','start_seconds','end_seconds','metric','value','status','assessed_frames','eligible_frames','coverage','minimum','p05','worst_global_frame'])
        for name,data in datasets.items():
            for row in data['rows']:
                for key,m in row['metrics'].items():
                    worst=round(row['start_seconds']*25)+m['worst_local_frame'] if 'worst_local_frame' in m else None
                    writer.writerow([name,row['id'],row['start_seconds'],row['end_seconds'],key,m['value'],m['status'],m['assessed_frames'],m['eligible_frames'],m['coverage'],m.get('minimum'),m.get('p05'),worst])
    with Path(path).with_name('summary.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['metric',*names])
        for key in NAMES:writer.writerow([key,*[datasets[name]['aggregate'][key]['value'] for name in names]])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('results',type=Path);parser.add_argument('--video',type=Path)
    args=parser.parse_args();render(json.loads(args.results.read_text()),args.results.with_name('review.html'),args.video)
