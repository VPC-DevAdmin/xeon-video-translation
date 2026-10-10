"""Isolated IndexTTS2.5 quality trial; all neural models stay on CUDA."""
import hashlib
import json
import os
from pathlib import Path
import time

from .patch_source import SOURCE_REVISION
POLICY='indextts2.5-cuda-trial-v1'
MODEL_REVISION='c39ce5ba981572cb187443877ff559dfb246ce63'
LANGUAGES={'en':'EN','es':'ES'}


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8<<20),b''):value.update(chunk)
    return value.hexdigest()


def validate(root):
    manifest=json.loads((root/'download-manifest.json').read_text())
    if manifest['model_revision']!=MODEL_REVISION or manifest['source_revision']!=SOURCE_REVISION or not manifest['files']:
        raise RuntimeError('Unapproved Index model snapshot')
    expected_revisions={MODEL_REVISION,'da985ba0987f70aaeb84a80f2851cfac8c697a7b',
        'e4b6ede7ce16997aff4ae69fbca1f0175e2afede','633ff708ed5b74903e86ff1298cf4a98e921c513'}
    if {v['revision'] for v in manifest['repositories']}!=expected_revisions:
        raise RuntimeError('Unexpected Index auxiliary model revisions')
    for name,digest in manifest['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()) or sha(path)!=digest:
            raise RuntimeError('Index checkpoint checksum mismatch: '+name)
    # Required paths must be sealed, not merely present outside the manifest.
    for name in ('config.yaml','gpt.pth','codec.pth','s2mel.pth','hf_cache/campplus_cn_common.bin',
                 'wav2vec2bert_stats.pt','multilingual_zh_ja_yue_char_del.tiktoken','feat1.pt','feat2.pt',
                 'hf_cache/bigvgan/config.json','hf_cache/bigvgan/bigvgan_generator.pt',
                 'hf_cache/w2v-bert-2.0/config.json','hf_cache/w2v-bert-2.0/preprocessor_config.json'):
        if name not in manifest['files']:raise RuntimeError('Incomplete Index snapshot: '+name)
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()
            and '.cache' not in p.parts and p.name!='download-manifest.json'}
    if actual!=set(manifest['files']):raise RuntimeError('Unsealed Index model files')
    return manifest


class Engine:
    def __init__(self):
        import torch
        from indextts.infer_v2_5 import IndexTTS2
        from .frontend import CudaFeatures
        if not torch.cuda.is_available():raise RuntimeError('Index requires CUDA; CPU fallback disabled')
        root=Path(os.environ.get('INDEX_MODEL_DIR','/models/index-tts2.5-oct9'))
        self.manifest=validate(root)
        if Path('/opt/index-tts/SOURCE_REVISION').read_text().strip()!=SOURCE_REVISION:
            raise RuntimeError('Index source revision mismatch')
        # FP32 baseline first. BF16 is a separately benchmarked option.
        self.model=IndexTTS2(cfg_path=str(root/'config.yaml'),model_dir=str(root),
            device='cuda:0',use_bf16=False,use_cuda_kernel=False,use_deepspeed=False,use_qwen_emo=False)
        self.model.extract_features=CudaFeatures(self.model.extract_features)
        self.model._load_and_cut_audio=self.load_audio
        self.reference_signature=None
        self.gpu=torch.cuda.get_device_name(0)
        self.gpu_uuid=str(getattr(torch.cuda.get_device_properties(0),'uuid','')) or None
        self.audit()

    def load_audio(self,path,max_audio_length_seconds,verbose=False,sr=None):
        import soundfile as sf
        import torch
        import torchaudio.functional as ops
        values,rate=sf.read(path,dtype='float32',always_2d=True)
        if not .5<=len(values)/rate<=max_audio_length_seconds:
            raise ValueError('Use a clean reference no longer than 15 seconds; no silent truncation')
        wave=torch.as_tensor(values,device='cuda').mean(-1)[None]
        if not bool(torch.isfinite(wave).all()):raise ValueError('Invalid reference audio')
        if float(wave.square().mean().sqrt())<.001:raise ValueError('Reference audio is effectively silent')
        target=sr or 22050
        if rate!=target:wave=ops.resample(wave,rate,target)
        return wave,target

    def audit(self):
        devices={}
        for name in ('gpt','semantic_model','semantic_codec','s2mel','campplus_model','bigvgan'):
            module=getattr(self.model,name)
            values=[*module.parameters(),*module.buffers()]
            if not values or any(p.device.type!='cuda' for p in values):
                raise RuntimeError('Index module moved off CUDA: '+name)
            devices[name]='cuda'
        for values in (self.model.semantic_mean,self.model.semantic_std,*self.model.emo_matrix,*self.model.spk_matrix):
            if values.device.type!='cuda':raise RuntimeError('Index conditioning tensor moved off CUDA')
        return devices

    def render(self,req):
        import soundfile as sf
        import numpy as np
        import torch
        reference=Path(req.reference_path);emotion=Path(req.emotion_reference_path) if req.emotion_reference_path else None
        for path in (reference,emotion):
            if path is not None and not .5<=sf.info(path).duration<=15:raise ValueError('Use .5–15 second reference WAVs')
        signature=(sha(reference),None if emotion is None else sha(emotion))
        if signature!=self.reference_signature:
            self.model.cache_spk_cond=None;self.model.cache_emo_cond=None
            self.reference_signature=signature
        output=Path(req.output_path);output.parent.mkdir(parents=True,exist_ok=True)
        pending=output.with_suffix('.pending.wav');started=time.perf_counter();self.audit()
        try:
            with torch.inference_mode():
                torch.manual_seed(req.seed)
                self.model.infer(spk_audio_prompt=str(reference),text=req.text,lang=LANGUAGES[req.language],
                    output_path=str(pending),emo_audio_prompt=None if emotion is None else str(emotion),
                    emo_alpha=req.emotion_strength,emo_vector=req.emotion_vector,
                    use_emo_text=False,use_random=False,duration_factor=req.duration_factor,
                    interval_silence=100,max_text_tokens_per_segment=512,verbose=False)
                torch.cuda.synchronize()
            values,rate=sf.read(pending,dtype='float32',always_2d=True)
            if not 0<len(values)/rate<=45 or not np.isfinite(values).all():raise ValueError('Invalid Index generated speech')
            self.audit();pending.replace(output)
        finally:pending.unlink(missing_ok=True)
        report={'policy':POLICY,'source_revision':SOURCE_REVISION,'model_revision':MODEL_REVISION,
            'devices':self.audit(),'cpu_offload':False,'frontend':'CUDA FFT + CUDA resampling',
            'cpu_operations':['text normalization/tokenization','WAV read/write','final PCM delivery'],
            'dtype':'float32','reference_sha256':signature[0],'emotion_reference_sha256':signature[1],
            'text':req.text,'language':req.language,'seed':req.seed,'duration_factor':req.duration_factor,
            'emotion_strength':req.emotion_strength,'emotion_vector':req.emotion_vector,
            'sample_rate':rate,'audio_seconds':len(values)/rate,'generation_seconds':time.perf_counter()-started,
            'sha256':sha(output),'experimental':True,'quality_floor_passed':False}
        output.with_suffix('.model.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        return report
