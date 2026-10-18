"""CUDA speaker consistency against the configured voice preview, not original-person identity."""
import argparse,hashlib,json
from pathlib import Path
import torch
import soundfile as sf
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args()
torch.set_num_threads(2)
if not torch.cuda.is_available():raise RuntimeError('CUDA required')
root=Path('/models/coqui-tts/tts/tts_models--multilingual--multi-dataset--xtts_v2')
config=XttsConfig();config.load_json(str(root/'config.json'));model=Xtts.init_from_config(config);model.load_checkpoint(config,checkpoint_dir=str(root),eval=True);model.cuda();model.eval()
if any(p.device.type!='cuda' for p in model.hifigan_decoder.speaker_encoder.parameters()):raise RuntimeError('Speaker encoder not on CUDA')
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def embed(path):
    data,rate=sf.read(path,dtype='float32',always_2d=True)
    if len(data)/rate<2:raise ValueError('Voice sample shorter than two seconds')
    with torch.inference_mode():return model.get_speaker_embedding(torch.from_numpy(data.mean(1)).cuda().unsqueeze(0),rate).flatten()
manifest=json.loads(Path(a.manifest).read_text());refs=manifest['voice_references'];embeddings={k:embed(v) for k,v in refs.items()};rows=[]
for item in manifest['segments']:
    try:
        e=embed(item['audio']);scores={k:float(torch.nn.functional.cosine_similarity(e,v,dim=0)) for k,v in embeddings.items()}
        rows.append({'label':item['label'],'scores':scores,'margin':scores['configured_voice']-scores['different_voice'],'audio_sha256':digest(item['audio'])})
    except Exception as e:rows.append({'label':item['label'],'error':str(e)})
result={'device':'cuda','model_sha256':digest(root/'model.pth'),'references_sha256':{k:digest(v) for k,v in refs.items()},'reference_description':manifest['voice_reference_description'],'human_review_required':True,'caveat':'Short-clip, content-dependent speaker consistency; not a calibrated likeness or naturalness score. The configured voice is stock Craig Gutsy.','rows':rows}
Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result))
if any('error' in r for r in rows):raise SystemExit(1)
