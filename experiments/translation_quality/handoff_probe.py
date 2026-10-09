"""Replay all existing silent tails against their CFR source, without new speech."""
import json
import subprocess
import urllib.request
from pathlib import Path
root=Path('/jobs/quality-enhancements-oct9/visual-v7-frozen-matte')
out=Path('/jobs/quality-enhancements-oct9/handoff-probe');out.mkdir(exist_ok=True)
report=json.loads((root/'quality_report.json').read_text())
rows=[]
for i,tail in enumerate(report['face_settling_tails']):
    n=round((tail['end']-tail['start'])*25)
    source=out/f'source-{i}.mp4';output=out/f'aligned-{i}.mp4'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ss',str(tail['start']),'-i',str(root/'delivery_source.mp4'),
        '-frames:v',str(n),'-an','-c:v','libx264','-crf','0',str(source)],check=True)
    req=urllib.request.Request('http://polyglot-quality-oct9-render:8000/face-tail',
        data=json.dumps({'video_path':str(source),'patch_path':tail['path'],'output_path':str(output),
            'roi':tail['roi'],'start_frame':0,'patch_start_frame':0,'frames':n}).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=180) as response:result=json.load(response)
    except urllib.error.HTTPError as exc:
        print(exc.read().decode(),flush=True);raise
    rows.append({'tail':tail,'result':result});(out/'reports.json').write_text(json.dumps(rows,indent=2))
    print('TAIL',i,'COMPLETE',result['report']['handoff'],flush=True)
