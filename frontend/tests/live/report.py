"""Compare saved smoke runs without treating small samples as production percentiles."""
import argparse, html, json, statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True);p.add_argument('--out',required=True);a=p.parse_args()
base=Path(a.baseline).resolve();candidate=Path(a.candidate).resolve();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
rows=[];data={}
for label,directory in [('Baseline',base),('Candidate',candidate)]:
 runs=json.loads((directory/'summary.json').read_text());data[label]=runs
 for r in runs:
  m=r['metrics'];folder=directory/f"{r['name']}-{r['repeat']+1}"
  video=folder/'received.webm'
  rows.append('<article><h2>'+html.escape(f"{label}: {r['name']} #{r['repeat']+1}")+'</h2><p>'+('PASS' if r['passed'] else 'FAIL')+'</p><p>'+html.escape('; '.join(r['failures']+r['warnings']))+'</p><dl>'+''.join(f'<dt>{html.escape(k)}</dt><dd>{html.escape(str(m.get(k)))}</dd>' for k in ['fps','lost','dropped','freezes','steadyFreezes','ackAudioMs','replyEventMs','replyAudioOnsetProxyMs','jitterBufferMs','wer','reply','stages'])+'</dl>'+('<video controls preload="metadata" src="'+html.escape(video.as_uri())+'"></video>' if video.exists() else '')+'</article>')
comparison={}
for label,runs in data.items():
 voice=[r['metrics'] for r in runs if r['name']=='voice']
 comparison[label]={'voice_n':len(voice),'passes':sum(r['passed'] for r in runs),'runs':len(runs),'median_reply_event_ms':statistics.median(m['replyEventMs'] for m in voice if m.get('replyEventMs') is not None) if any(m.get('replyEventMs') is not None for m in voice) else None}
(out/'comparison.json').write_text(json.dumps(comparison,indent=2))
(out/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>Assistant end-to-end comparison</title><style>body{font:16px system-ui;background:#101927;color:#e7edf5;max-width:1200px;margin:40px auto;padding:20px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:24px}article{background:#1c2b40;border-radius:16px;padding:24px}dt{color:#93bbdf}dd{margin:0 0 10px;overflow-wrap:anywhere}video{width:100%;border-radius:12px}pre{white-space:pre-wrap}</style><h1>Assistant end-to-end comparison</h1><p>Real browser over VPN / SSH / TURN. Small smoke sample; no p95 claim. “Reply event” is server-scheduled timing, and audio onset is a proxy. Human review is still required for likeness, lip sync, ghosting, voice and factuality.</p><pre>'+html.escape(json.dumps(comparison,indent=2))+'</pre><main>'+''.join(rows)+'</main>')
print(json.dumps(comparison,indent=2))
