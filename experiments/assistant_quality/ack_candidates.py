"""Offline seeded acknowledgement alternatives; never overwrite the live cache.
Run only with no active assistant session. Same portrait, audio and GPU renderer.
"""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import httpx
import sys
sys.path.insert(0, "/app")
from app.assistant import resample
p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--image',required=True);p.add_argument('--target',required=True);p.add_argument('--out',required=True);p.add_argument('--renderer',required=True);p.add_argument('--seeds',default='43,44');a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
d=np.load(a.cache);frames=d['frames'];audio=d['audio48'];target=np.load(a.target)['idle'][0]
def delta(frame):return float(np.abs(frame[::4,::4].astype(np.int16)-target[::4,::4].astype(np.int16)).mean())
rows=[{'seed':'cached','end_delta':delta(frames[-1]),'frames':len(frames)}]
with httpx.Client(timeout=180) as client:
 for seed in map(int,a.seeds.split(',')):
  r=client.post(a.renderer+'/sessions',json={'image_path':a.image,'seed':seed});r.raise_for_status();info=r.json();sid=info['session_id']
  try:
   pcm=resample(audio,48000,16000);parts=[];step=info['samples_per_chunk']
   for i in range(0,len(pcm),step):
    r=client.post(a.renderer+f'/sessions/{sid}/render',json={'pcm_b64':base64.b64encode(pcm[i:i+step].tobytes()).decode(),'reset':i==0,'generation':0});r.raise_for_status();n,h,w=(int(r.headers[k]) for k in ['X-Frames','X-Height','X-Width']);parts.append(np.frombuffer(r.content,np.uint8).reshape(n,h,w,3))
   result=np.concatenate(parts);file=out/f'seed-{seed}.npz';np.savez(file,frames=result,audio48=audio,text=d['text'],kind=d['kind'],pose=d['pose'])
   rows.append({'seed':seed,'end_delta':delta(result[-1]),'frames':len(result),'file':str(file)})
  finally:
   client.delete(a.renderer+f'/sessions/{sid}').raise_for_status()
report={'cache':a.cache,'audio_sha256':hashlib.sha256(audio.tobytes()).hexdigest(),'image_sha256':hashlib.sha256(Path(a.image).read_bytes()).hexdigest(),'rows':rows,'automatic_promotion':False,'caveat':'Endpoint proximity cannot certify face identity, lip sync or naturalness; compare video before promoting.'}
(out/'candidates.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
