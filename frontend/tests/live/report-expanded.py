"""Review expanded live tests, preserving failed runs and quality caveats."""
import argparse,html,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',action='append',required=True,help='label=results-directory');p.add_argument('--quality',action='append',default=[]);p.add_argument('--voice');p.add_argument('--out',required=True);a=p.parse_args()
esc=lambda v:html.escape(str(v));cards=[]
for item in a.run:
    label,directory=item.split('=',1);directory=Path(directory).resolve()
    for run in json.loads((directory/'summary.json').read_text()):
        m=run['metrics'];media=directory/f"{run['name']}-{run['repeat']+1}"/'received.webm'
        valid=False
        if media.exists():
            with media.open('rb') as f:valid=f.read(4)==bytes.fromhex('1a45dfa3')
        fields=['route','transportRequested','width','height','freezeSeconds','blendedJoins','thinkingEntries','joinDeltaMax','ackAudioMs','fps','lost','dropped','steadyFreezes','stalls','maxRttMs','decodeMsPerFrame','browserHeapGrowthMiB','wer','turnLatenciesMs','bargeInAdmissionMs','audioStopAfterAdmissionMs','observedSeconds']
        cards.append('<article><h2>'+esc(label+' / '+run['name'])+'</h2><b>'+('PASS' if run['passed'] else 'FAIL')+'</b><p>'+esc('; '.join(run['failures']+run.get('warnings',[])))+'</p><dl>'+''.join('<dt>'+esc(k)+'</dt><dd>'+esc(m[k])+'</dd>' for k in fields if k in m)+'</dl>'+('<video controls preload="none" src="'+esc(media.as_uri())+'"></video>' if valid else '<p>Recording unavailable/invalid; telemetry only.</p>')+'</article>')
quality=[];bridges=[]
for name in a.quality:
    report=json.loads(Path(name).read_text())
    bridges.extend(report.get('bridge_rows',[]))
    for row in report['rows']:
        identity=row.get('identity',{});sync=row.get('sync',{})
        quality.append({'label':row['label'],'identity_mean':identity.get('mean'),'identity_p05':identity.get('p05'),'face_coverage':identity.get('coverage'),'different_person_mean':identity.get('different_person_mean'),'best_offset_ms':sync.get('best_offset_ms'),'window_offsets_ms':sync.get('window_offsets_ms'),'shift_control_recovered':sync.get('control_recovered'),'sync_assessed':sync.get('assessed'),'sync_reason':sync.get('reason'),'error':row.get('error')})
voice=json.loads(Path(a.voice).read_text()) if a.voice else {'status':'not measured'}
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
out.write_text('''<!doctype html><meta charset="utf-8"><title>Assistant expanded qualification</title><style>body{font:16px system-ui;background:#101927;color:#e7edf5;max-width:1200px;margin:40px auto;padding:20px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:24px}article{background:#1c2b40;border-radius:16px;padding:24px}dt{color:#93bbdf}dd{margin:0 0 10px;overflow-wrap:anywhere}video{width:100%;border-radius:12px}pre{white-space:pre-wrap}</style><h1>Assistant expanded qualification</h1><p>Recorded noise, interruptions and repeated-turn sessions over browser → selected WebRTC transport → XE7740. Failed runs remain visible. Repeated greetings test stability, not conversation breadth. These small samples do not establish a production SLA.</p><p>Identity scores are cosine similarities, not percentages. SyncNet's shifted control checks sensitivity, not absolute AV calibration. No production audio shift is justified by this score alone. Teeth, double images, expression and voice still need human review.</p><h2>GPU quality diagnostics</h2><pre>'''+esc(json.dumps(quality,indent=2))+'</pre><h2>Matched silent transition frames</h2><pre>'+esc(json.dumps(bridges,indent=2))+'</pre><h2>Configured voice consistency</h2><pre>'+esc(json.dumps(voice,indent=2))+'</pre><main>'+''.join(cards)+'</main>')
