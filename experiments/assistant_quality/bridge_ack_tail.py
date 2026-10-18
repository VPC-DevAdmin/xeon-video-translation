"""Offline CUDA motion-compensated silent-tail experiment; never promotes assets.
Only modifies verified silent frames, leaving voice audio and clip length intact.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import raft_small
p=argparse.ArgumentParser();p.add_argument('--cache-dir',required=True);p.add_argument('--target',required=True);p.add_argument('--weights',required=True);p.add_argument('--out',required=True);a=p.parse_args()
torch.set_num_threads(2)
if not torch.cuda.is_available():raise RuntimeError('CUDA required')
sha=hashlib.sha256(Path(a.weights).read_bytes()).hexdigest()
if sha!='01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27':raise RuntimeError('Unrecognized flow weights')
model=raft_small(weights=None).cuda().eval();model.load_state_dict(torch.load(a.weights,map_location='cuda',weights_only=True))
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
target=np.load(a.target)['idle'][0];rows=[]
def tensor(x):return torch.as_tensor(x.copy(),device='cuda').permute(2,0,1)[None].float()/127.5-1

def warp(x,flow):
 _,_,h,w=x.shape
 y,z=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
 grid=torch.stack([2*(z[None]+flow[:,0])/(w-1)-1,2*(y[None]+flow[:,1])/(h-1)-1],-1)
 return F.grid_sample(x,grid,align_corners=True,padding_mode='border')

with torch.inference_mode():
 for file in sorted(Path(a.cache_dir).glob('*.npz')):
  d=np.load(file)
  if str(d['kind'])!='opener_think':continue
  frames=d['frames'].copy();audio=d['audio48'];count=4;first=len(frames)-count-1
  if first<0 or frames.shape[1:]!=target.shape:raise ValueError('Incompatible frames')
  # Digital silence only; never alter spoken mouth frames or trust a VAD guess.
  if np.any(audio[max(0,first)*48000//25:]):raise ValueError('Proposed tail contains nonzero audio')
  x,y=tensor(frames[first]),tensor(target)
  forward=model(x,y,num_flow_updates=12)[-1];backward=model(y,x,num_flow_updates=12)[-1]
  bridges=[]
  for i in range(1,count+1):
   t=i/(count+1)
   # Small-displacement approximation; inspect eyes/occlusions before accepting.
   left=warp(x,-t*forward);right=warp(y,-(1-t)*backward)
   result=((1-t)*left+t*right).clamp(-1,1)
   bridges.append(((result[0].permute(1,2,0)+1)*127.5).round().byte().cpu().numpy())
  frames[-count:]=np.stack(bridges)
  output=out/file.name;np.savez(output,frames=frames,audio48=audio,text=d['text'],kind=d['kind'],pose=d['pose'])
  from PIL import Image
  strip=np.concatenate([d['frames'][first],*bridges,target],axis=1);Image.fromarray(strip).save(out/(file.stem+'.png'))
  rows.append({'file':str(file),'candidate':str(output),'text':str(d['text']),'changed_frames':count,'candidate_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'audio_sha256':hashlib.sha256(audio.tobytes()).hexdigest(),'source_sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
report={'policy':'experimental-flow-tail-v1','weights_sha256':sha,'target_frame_sha256':hashlib.sha256(target.tobytes()).hexdigest(),'reviewed':False,'automatic_promotion':False,'caveat':'Motion-compensated image interpolation can still smear occlusions. This is not a proven no-ghost transition. Inspect before promoting.','rows':rows}
(out/'manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
