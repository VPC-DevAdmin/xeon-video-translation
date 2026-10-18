"""Make a clean, verified speech fixture with the already deployed GPU voice service."""
import argparse,base64,json,subprocess,urllib.request,wave,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--url',required=True);p.add_argument('--persona',required=True);p.add_argument('--out',required=True);a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
body={'text':'Good morning everyone and thank you for joining today.','language':'en','persona_id':a.persona,'verify':True,'pause':0}
req=urllib.request.Request(a.url.rstrip('/')+'/api/assistant/speak',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=120) as response:events=[json.loads(line) for line in response.read().decode().splitlines() if line]
audio=[e for e in events if e.get('type')=='audio'];finals=[e for e in audio if e.get('final')]
if any(e.get('type')=='error' for e in events) or not finals or any(e.get('verified_match',0)<.9 or e.get('fallback') for e in finals):raise RuntimeError('Clean interruption synthesis did not pass speech verification')
if any(e.get('sample_rate')!=24000 for e in audio):raise RuntimeError('Unexpected sample rate')
with wave.open(str(out/'interruption-24k.wav'),'wb') as w:
    w.setparams((1,2,24000,0,'NONE','not compressed'));w.writeframes(b''.join(base64.b64decode(e['pcm_b64']) for e in audio))
subprocess.run(['ffmpeg','-v','error','-y','-i',str(out/'interruption-24k.wav'),'-ar','16000',str(out/'interruption.wav')],check=True)
(out/'interruption-source.json').write_text(json.dumps({'request':body,'events':[{k:v for k,v in e.items() if k!='pcm_b64'} for e in events],'sha256':hashlib.sha256((out/'interruption.wav').read_bytes()).hexdigest()},indent=2))
