"""Offline CUDA face identity and segment-level SyncNet diagnostics for received video.
No production imports. No universal naturalness/identity acceptance threshold.
"""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from insightface.app import FaceAnalysis
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);p.add_argument('--config',required=True);p.add_argument('--bridges');a=p.parse_args()
torch.set_num_threads(2)
torch.set_num_interop_threads(2)
if not torch.cuda.is_available():raise RuntimeError('CUDA is required; no CPU inference fallback')
sys.path.insert(0,'/app/app');os.chdir(Path(a.config).resolve().parent.parent)
from latentsync.models.stable_syncnet import StableSyncNet
from latentsync.utils.image_processor import ImageProcessor
from latentsync.utils import audio
os.chdir("/app/app")

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write():Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False))
manifest=json.loads(Path(a.manifest).read_text());weights=Path('/models/latentsync/stable_syncnet.pt')
result={'torch_version':torch.__version__,'cuda_version':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'device':'cuda','policy':'assistant-received-segments-v2','syncnet_sha256':digest(weights),'arcface_sha256':digest('/models/insightface/models/buffalo_l/w600k_r50.onnx'),'manifest_sha256':digest(a.manifest),'human_review_required':True,'thresholds_calibrated':False,'rows':[]}
face=FaceAnalysis(name='buffalo_l',root='/models/insightface',providers=['CUDAExecutionProvider'],allowed_modules=['detection','recognition']);face.prepare(ctx_id=0,det_size=(640,640))
for model in face.models.values():
    if model.session.get_providers()[0]!='CUDAExecutionProvider':raise RuntimeError('Face model fell back from CUDA')
def embed(image):
    found=face.get(image)
    return max(found,key=lambda f:np.prod(f.bbox[2:]-f.bbox[:2])).normed_embedding if found else None
from PIL import Image
refs={k:embed(cv2.cvtColor(np.asarray(Image.open(v).convert('RGB')),cv2.COLOR_RGB2BGR)) for k,v in manifest['references'].items()}
if any(v is None for v in refs.values()):raise RuntimeError('Missing face in a reference')
result['reference_sha256']={k:digest(v) for k,v in manifest['references'].items()}
if a.bridges:
    bridge_root=Path(a.bridges);bridge_manifest=json.loads((bridge_root/'manifest.json').read_text());result['bridge_rows']=[]
    for item in bridge_manifest['rows']:
        original=np.load(item['file'])['frames'];candidate=np.load(bridge_root/Path(item['candidate']).name)['frames'];n=item['changed_frames']
        original_scores=[];candidate_scores=[]
        for before,after in zip(original[-n:],candidate[-n:]):
            x=embed(cv2.cvtColor(before,cv2.COLOR_RGB2BGR));y=embed(cv2.cvtColor(after,cv2.COLOR_RGB2BGR))
            if x is None or y is None:raise RuntimeError('Missing face in transition comparison')
            original_scores.append(float(x@refs['intended']));candidate_scores.append(float(y@refs['intended']))
        result['bridge_rows'].append({'text':item['text'],'source_identity_min':min(original_scores),'candidate_identity_min':min(candidate_scores),'source_identity_mean':float(np.mean(original_scores)),'candidate_identity_mean':float(np.mean(candidate_scores)),'human_review_required':True})
    write()
config=OmegaConf.load(a.config);sync=StableSyncNet(OmegaConf.to_container(config.model)).cuda().eval();ckpt=torch.load(weights,map_location='cpu',weights_only=False);sync.load_state_dict(ckpt.get('state_dict',ckpt),strict=True)
processor=ImageProcessor(256,device='cuda')
for task in manifest['segments']:
    row={'label':task['label'],'video_sha256':digest(task['video']),'audio_sha256':digest(task['audio'])};result['rows'].append(row)
    try:
        cap=cv2.VideoCapture(task['video']);fps=cap.get(cv2.CAP_PROP_FPS)
        if abs(fps-25)>.01:raise ValueError('Requires explicit 25 fps grid')
        frames=[]
        while True:
            ok,f=cap.read()
            if not ok:break
            frames.append(f)
        cap.release();own=[];other=[]
        for f in frames[::5]:
            e=embed(f)
            if e is not None:own.append(float(e@refs['intended']));other.append(float(e@refs['different_person']))
        row['identity']={'coverage':len(own)/max(1,len(frames[::5])),'samples':len(own),'mean':float(np.mean(own)) if own else None,'p05':float(np.quantile(own,.05)) if own else None,'different_person_mean':float(np.mean(other)) if other else None,'margin':float(np.mean(own)-np.mean(other)) if own else None,'reference':'configured persona portrait; not a human likeness verdict'}
        aligned=[]
        for f in frames:
            try:aligned.append(torch.as_tensor(processor.affine_transform(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))[0]))
            except Exception:aligned.append(None)
        wave=audio.load_wav(task['audio'],16000);mel=audio.melspectrogram(wave).T.astype(np.float32)
        offsets=range(-15,16);steps=16;shift=8
        # Identical windows for all offsets AND the deliberate 320 ms audio-advance control.
        starts=[s for s in range(23,len(frames)-steps-23+1,8) if all(f is not None for f in aligned[s:s+steps]) and int(80*(s+23)/25)+52<=len(mel) and np.sqrt(np.mean(wave[int(s*640):int((s+steps)*640)]**2))>.01]
        if len(starts)<2:
            row['sync']={'assessed':False,'reason':'Too few speech windows with full offset/control coverage','windows':len(starts)};write();continue
        scores={o:[] for o in offsets};control={o:[] for o in offsets}
        with torch.inference_mode():
            for s in starts:
                v=torch.stack(aligned[s:s+steps]).float().cuda()/127.5-1
                v=torch.nn.functional.normalize(sync.visual_encoder(v[:,:,128:,:].reshape(1,-1,128,256)).flatten(1),dim=1)
                for delta,curve in [(0,scores),(shift,control)]:
                    batch=np.stack([mel[int(80*(s+o+delta)/25):int(80*(s+o+delta)/25)+52].T for o in offsets])[:,None]
                    emb=torch.nn.functional.normalize(sync.audio_encoder(torch.from_numpy(batch).cuda()).flatten(1),dim=1)
                    for o,value in zip(offsets,(v*emb).sum(1).cpu().tolist()):curve[o].append(value)
        means={o:float(np.mean(v)) for o,v in scores.items()};ctrl={o:float(np.mean(v)) for o,v in control.items()};best=max(means,key=means.get);bad=max(ctrl,key=ctrl.get)
        recovered=abs((best-bad)-shift)<=2 and abs(best)<15 and abs(bad)<15
        window_offsets=[max(offsets,key=lambda o:scores[o][i])*40 for i in range(len(starts))]
        row['sync']={'assessed':True,'windows':len(starts),'window_offsets_ms':window_offsets,'window_offset_iqr_ms':float(np.quantile(window_offsets,.75)-np.quantile(window_offsets,.25)),'best_offset_frames':best,'best_offset_ms':best*40,'zero_cosine':means[0],'peak_cosine':means[best],'peak_over_median':means[best]-float(np.median(list(means.values()))),'per_offset':means,'control_audio_advance_ms':320,'control_best_offset_frames':bad,'control_recovered':recovered,'offset_interpretation':'positive offset compares mouth with later audio; raw learned diagnostic, not ground-truth AV delay','confidence':'control-supported' if recovered else 'unreliable; do not use as an alignment correction'}
    except Exception as e:row['error']=f'{type(e).__name__}: {e}'
    write();print(json.dumps(row),flush=True)
write()
if any('error' in r for r in result['rows']):sys.exit(1)
