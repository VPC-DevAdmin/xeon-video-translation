"""Quality-first MOSS-TTS v1.5 CUDA trial, with optional token duration control."""
import argparse
import hashlib
import json
from pathlib import Path
import time

MODEL_REVISION='cdd3b911b1585e3f2dbc7775ef10f9926f58850a'
CODEC_REVISION='3cd226ba2947efa357ef453bcad111b6eafba782'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--duration-control',action='store_true')
    parser.add_argument('--takes',type=int,default=1)
    args=parser.parse_args()
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from transformers import AutoModel,AutoProcessor
    from transformers.utils import logging
    logging.disable_progress_bar()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(4)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    root='/models/moss-tts-v1.5-oct8';codec='/models/moss-codec-oct8'
    started=time.perf_counter()
    processor=AutoProcessor.from_pretrained(root,codec_path=codec,trust_remote_code=True)
    processor.audio_tokenizer=processor.audio_tokenizer.to('cuda').eval()
    model=AutoModel.from_pretrained(root,trust_remote_code=True,attn_implementation='sdpa',dtype=torch.bfloat16).to('cuda').eval()
    for name,component in [('language_model',model),('codec_encoder_decoder',processor.audio_tokenizer)]:
        if any(p.device.type!='cuda' for p in component.parameters()):raise RuntimeError(f'{name} not entirely CUDA')
    torch.cuda.synchronize();load_seconds=time.perf_counter()-started
    manifest=json.loads(args.manifest.read_text());args.output.mkdir(parents=True,exist_ok=True)
    codec_config=json.loads(Path(codec+'/config.json').read_text())
    token_rate=codec_config['sampling_rate']/codec_config['downsample_rate']
    references={}
    # Decode WAV bytes on the host; neural encoding and resampling stay CUDA.
    # Precomputed codec tokens also avoid TorchCodec's shared-Python dependency.
    with torch.inference_mode():
        for speaker,reference in manifest['references'].items():
            samples,rate=sf.read(reference['audio'],dtype='float32',always_2d=True)
            wave=torch.from_numpy(samples.T.copy()).to('cuda')
            if rate!=processor.model_config.sampling_rate:
                wave=torchaudio.functional.resample(wave,rate,processor.model_config.sampling_rate)
            references[speaker]=processor.encode_audios_from_wav([wave],processor.model_config.sampling_rate,n_vq=processor.model_config.n_vq)[0]
    rows=[]
    for index,line in enumerate(manifest['lines']):
        for take in range(args.takes):
            seed=42+index*100+take;torch.manual_seed(seed)
            kwargs={'text':line['text'],'reference':[references[line['speaker']]],'language':'Spanish'}
            if args.duration_control:kwargs['tokens']=round(line['slot_seconds']*token_rate)
            torch.cuda.synchronize();started=time.perf_counter()
            try:
                with torch.inference_mode():
                    batch=processor([[processor.build_user_message(**kwargs)]],mode='generation')
                    outputs=model.generate(input_ids=batch['input_ids'].to('cuda'),attention_mask=batch['attention_mask'].to('cuda'),max_new_tokens=512)
                    messages=processor.decode(outputs)
                    audio=messages[0].audio_codes_list[0]
                torch.cuda.synchronize();elapsed=time.perf_counter()-started
                data=audio.detach().float().cpu().numpy().reshape(-1)
                if not data.size or not np.isfinite(data).all():raise RuntimeError('Invalid speech')
                peak=float(np.abs(data).max())
                if peak>=1:data *= .98/peak
                path=args.output/f'line-{index:02d}-take-{take}.wav'
                rate=processor.model_config.sampling_rate;sf.write(path,data,rate,subtype='PCM_24')
                seconds=len(data)/rate
                rows.append({**line,'index':index,'take':take,'seed':seed,'path':str(path),
                    'sample_rate':rate,'audio_seconds':seconds,'generation_seconds':elapsed,'rtf':elapsed/seconds,
                    'required_speed':seconds/line['slot_seconds'],'requested_tokens':kwargs.get('tokens'),
                    'pre_gain_peak':peak,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            except Exception as exc:rows.append({**line,'index':index,'take':take,'error':str(exc)})
            report={'model':'OpenMOSS-Team/MOSS-TTS-v1.5','model_revision':MODEL_REVISION,'codec_revision':CODEC_REVISION,
                'gpu':torch.cuda.get_device_name(),'dtype':'bfloat16','codec_dtype':str(next(processor.audio_tokenizer.parameters()).dtype),
                'cpu_offload':False,'devices':{'language_model':'cuda','codec_encoder':'cuda','codec_decoder':'cuda'},
                'attention':'sdpa','duration_control':args.duration_control,'token_rate':token_rate,
                'torch':torch.__version__,'cuda':torch.version.cuda,'load_seconds':load_seconds,
                'peak_reserved_gb':torch.cuda.max_memory_reserved()/1024**3,'production_approved':False,
                'manifest':manifest,'lines':rows}
            (args.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
            print(json.dumps(rows[-1],ensure_ascii=False),flush=True)

if __name__=='__main__':main()
