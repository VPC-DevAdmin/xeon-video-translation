"""Pinned MOSS-TTS v1.5: CUDA BF16 LM, FP32 codec and native token duration."""
import hashlib
import json
import os
from pathlib import Path
import time

POLICY='moss-tts-v1.5-cuda-v1'
MODEL_REVISION='cdd3b911b1585e3f2dbc7775ef10f9926f58850a'
CODEC_REVISION='3cd226ba2947efa357ef453bcad111b6eafba782'
# Expose languages tested here; broaden after fixtures are added.
LANGUAGES={'en':'English','es':'Spanish'}


def validate(root,revision):
    manifest=json.loads((root/'download-manifest.json').read_text())
    if manifest['revision']!=revision:raise RuntimeError('Unapproved model revision')
    for name,checksum in manifest['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=checksum:
            raise RuntimeError(f'Checkpoint checksum mismatch: {name}')


class Engine:
    def __init__(self):
        import torch
        from transformers import AutoModel,AutoProcessor
        from transformers.utils import logging
        if not torch.cuda.is_available():raise RuntimeError('MOSS requires CUDA; CPU fallback disabled')
        torch.set_num_threads(4)
        torch.backends.cuda.enable_cudnn_sdp(False)
        logging.disable_progress_bar()
        root=Path(os.environ.get('MOSS_MODEL_DIR','/models/moss-tts-v1.5-oct8'))
        codec=Path(os.environ.get('MOSS_CODEC_DIR','/models/moss-codec-oct8'))
        validate(root,MODEL_REVISION);validate(codec,CODEC_REVISION)
        # Custom model code is among the revision-pinned, checksummed files.
        self.processor=AutoProcessor.from_pretrained(str(root),codec_path=str(codec),trust_remote_code=True)
        self.processor.audio_tokenizer=self.processor.audio_tokenizer.float().to('cuda').eval()
        self.model=AutoModel.from_pretrained(str(root),trust_remote_code=True,attn_implementation='sdpa',dtype=torch.bfloat16).to('cuda').eval()
        config=json.loads((codec/'config.json').read_text())
        self.token_rate=config['sampling_rate']/config['downsample_rate']
        self.gpu=torch.cuda.get_device_name();self.references={}
        self.audit()

    def audit(self):
        for name,model in [('language_model',self.model),('codec_encoder_decoder',self.processor.audio_tokenizer)]:
            if {p.device.type for p in model.parameters()}!={'cuda'}:raise RuntimeError(f'{name} has non-CUDA parameters')
        return {'language_model':'cuda','codec_encoder':'cuda','codec_decoder':'cuda'}

    def render(self,req):
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio
        self.audit()
        reference=Path(req.reference_path)
        info=sf.info(reference)
        if not 1<=info.duration<=30:raise ValueError('Use 1–30 seconds of clean single-speaker reference')
        reference_hash=hashlib.sha256(reference.read_bytes()).hexdigest()
        started=time.perf_counter()
        with torch.inference_mode():
            if reference_hash not in self.references:
                data,rate=sf.read(reference,dtype='float32',always_2d=True)
                wave=torch.from_numpy(data.T.copy()).to('cuda')
                if rate!=self.processor.model_config.sampling_rate:
                    wave=torchaudio.functional.resample(wave,rate,self.processor.model_config.sampling_rate)
                tokens=self.processor.encode_audios_from_wav([wave],self.processor.model_config.sampling_rate,n_vq=self.processor.model_config.n_vq)[0]
                if len(self.references)>=32:self.references.pop(next(iter(self.references)))
                self.references[reference_hash]=tokens
            torch.manual_seed(req.seed)
            kwargs={'text':req.text,'reference':[self.references[reference_hash]],'language':LANGUAGES[req.language]}
            if req.target_seconds is not None:kwargs['tokens']=max(1,round(req.target_seconds*self.token_rate))
            if req.style=='conversational':kwargs['instruction']='Speak naturally, warmly and conversationally.'
            batch=self.processor([[self.processor.build_user_message(**kwargs)]],mode='generation')
            outputs=self.model.generate(input_ids=batch['input_ids'].to('cuda'),attention_mask=batch['attention_mask'].to('cuda'),max_new_tokens=512)
            messages=self.processor.decode(outputs)
            audio=messages[0].audio_codes_list[0]
            torch.cuda.synchronize()
        data=audio.detach().float().cpu().numpy().reshape(-1)
        if not data.size or not np.isfinite(data).all():raise ValueError('Empty or invalid generated speech')
        peak=float(np.abs(data).max())
        if peak>=1:data*=.98/peak
        output=Path(req.output_path);output.parent.mkdir(parents=True,exist_ok=True)
        pending=output.with_suffix('.pending.wav');rate=self.processor.model_config.sampling_rate
        sf.write(pending,data,rate,subtype='PCM_24');pending.replace(output)
        report={'policy':POLICY,'model_revision':MODEL_REVISION,'codec_revision':CODEC_REVISION,
                'dtype':'bfloat16','codec_dtype':'float32','devices':self.audit(),'cpu_offload':False,'gpu':self.gpu,
                'reference_sha256':reference_hash,'language':req.language,'text':req.text,'style':req.style,'seed':req.seed,
                'target_seconds':req.target_seconds,'requested_tokens':kwargs.get('tokens'),'token_rate':self.token_rate,
                'sample_rate':rate,'audio_seconds':len(data)/rate,'generation_seconds':time.perf_counter()-started,
                'pre_gain_peak':peak,'sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
        output.with_suffix('.model.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        return report
