"""Isolated Fish S2 Pro research comparison; no production integration.

Requires the Fish Audio research license for evaluation. A separate commercial
license is required before promoting this model into the application.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

MODEL_REVISION='1de9996b6be38b745688de084d87a5633f714e4e'
SOURCE_REVISION='214da3cd841bda85da2496b96cd3c4d7edb1337e'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--model',type=Path,default=Path('/models/fish-s2-pro-oct8'))
    parser.add_argument('--compile',action='store_true')
    parser.add_argument('--takes',type=int,default=1)
    args=parser.parse_args()
    import numpy as np
    import soundfile as sf
    import torch
    from fish_speech.models.text2semantic.inference import init_model, load_codec_model, encode_audio, decode_to_audio, generate_long
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; CPU inference is disabled')
    torch.set_num_threads(4)
    manifest=json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    model,decode=init_model(args.model,'cuda',torch.bfloat16,compile=args.compile)
    with torch.device('cuda'):
        model.setup_caches(max_batch_size=1,max_seq_len=model.config.max_seq_len,dtype=next(model.parameters()).dtype)
    codec=load_codec_model(args.model/'codec.pth','cuda',torch.bfloat16)
    for name,component in [('text2semantic',model),('reference_encoder_and_decoder',codec)]:
        if any(p.device.type!='cuda' for p in component.parameters()):
            raise RuntimeError(f'{name} is not entirely CUDA resident')
    torch.cuda.synchronize()
    load_seconds=time.perf_counter()-started
    tokens={key:encode_audio(ref['audio'],codec,'cuda') for key,ref in manifest['references'].items()}
    rows=[]
    for index,line in enumerate(manifest['lines']):
        for take in range(args.takes):
            seed=42+index*100+take
            torch.manual_seed(seed)
            torch.cuda.synchronize();started=time.perf_counter()
            try:
                codes=[]
                with torch.inference_mode():
                    for result in generate_long(model=model,device='cuda',decode_one_token=decode,text=line['text'],
                            max_new_tokens=1536,top_p=.9,top_k=30,temperature=.8,compile=args.compile,
                            prompt_text=[manifest['references'][line['speaker']]['text']],
                            prompt_tokens=[tokens[line['speaker']]],chunk_length=300):
                        if result.action=='sample':codes.append(result.codes)
                    if not codes:raise RuntimeError('Empty speech codes')
                    audio=decode_to_audio(torch.cat(codes,dim=1).to('cuda'),codec)
                torch.cuda.synchronize();elapsed=time.perf_counter()-started
                data=audio.float().cpu().numpy()
                if not data.size or not np.isfinite(data).all():raise RuntimeError('Invalid audio')
                peak=float(np.abs(data).max())
                if peak>=1:data *= .98/peak
                output=args.output/f'line-{index:02d}-take-{take}.wav'
                sf.write(output,data,codec.sample_rate,subtype='PCM_24')
                seconds=len(data)/codec.sample_rate
                rows.append({**line,'index':index,'take':take,'seed':seed,'path':str(output),
                    'sample_rate':codec.sample_rate,'audio_seconds':seconds,'generation_seconds':elapsed,
                    'rtf':elapsed/seconds,'required_speed':seconds/line['slot_seconds'],'pre_gain_peak':peak,
                    'sha256':hashlib.sha256(output.read_bytes()).hexdigest()})
            except Exception as exc:
                rows.append({**line,'index':index,'take':take,'error':str(exc)})
            report={'model':'fishaudio/s2-pro','model_revision':MODEL_REVISION,'source_revision':SOURCE_REVISION,
                'research_only':True,'production_approved':False,'commercial_license_required':True,
                'dtype':'bfloat16','gpu':torch.cuda.get_device_name(),'cpu_offload':False,
                'devices':{'language_model':'cuda','codec_encoder':'cuda','codec_decoder':'cuda'},
                'torch':torch.__version__,'cuda':torch.version.cuda,'compile':args.compile,'load_seconds':load_seconds,
                'peak_reserved_gb':torch.cuda.max_memory_reserved()/1024**3,'manifest':manifest,'lines':rows}
            (args.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
            print(json.dumps(rows[-1],ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
