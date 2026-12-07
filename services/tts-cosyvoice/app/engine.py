"""Pinned CosyVoice3 RL inference with CUDA-only neural models.

Tokenization, audio IO and reference DSP are host operations. CAMPPlus,
reference speech tokenizer, language model, flow and vocoder run on CUDA.
"""
import hashlib
import json
import os
from pathlib import Path
import time

POLICY = 'cosyvoice3-rl-cuda-v1'
SOURCE_REVISION = '074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc'
MODEL_REVISION = '29e01c4e8d000f4bcd70751be16fa94bf3d85a18'
LANGUAGES = {'en', 'zh', 'ja', 'ko', 'de', 'es', 'fr', 'it', 'ru'}


class Engine:
    def __init__(self):
        import torch
        import onnxruntime as ort
        from cosyvoice.cli.cosyvoice import CosyVoice3
        if not torch.cuda.is_available() or 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('CUDA is required for speech and reference encoders')
        torch.set_num_threads(4)
        self.root = Path(os.environ.get('COSYVOICE_MODEL_DIR', '/models/cosyvoice3-oct8'))
        manifest = json.loads((self.root / 'download-manifest.json').read_text())
        if manifest['revision'] != MODEL_REVISION:
            raise RuntimeError('Unapproved checkpoint revision')
        for name, checksum in manifest['files'].items():
            if hashlib.sha256((self.root / name).read_bytes()).hexdigest() != checksum:
                raise RuntimeError(f'Checkpoint checksum mismatch: {name}')
        source = Path(os.environ.get('COSYVOICE_SOURCE_DIR', '/opt/CosyVoice'))
        if (source / 'SOURCE_REVISION').read_text().strip() != SOURCE_REVISION:
            raise RuntimeError('Unapproved CosyVoice source revision')
        started = time.perf_counter()
        # Retain full precision for the acoustic flow/vocoder quality trial.
        self.voice = CosyVoice3(str(self.root), fp16=False, load_trt=False, load_vllm=False)
        self.voice.model.llm.load_state_dict(torch.load(self.root / 'llm.rl.pt', map_location='cuda', weights_only=True), strict=True)
        # Upstream CAMPPlus defaults to CPU. Replace both sessions explicitly.
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_profiling = True
        self.reference_execution = None
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        for attr, filename in [('campplus_session', 'campplus.onnx'), ('speech_tokenizer_session', 'speech_tokenizer_v3.onnx')]:
            options.profile_file_prefix = '/tmp/cosy-' + attr
            session = ort.InferenceSession(str(self.root / filename), sess_options=options, providers=['CUDAExecutionProvider'])
            if session.get_providers()[0] != 'CUDAExecutionProvider':
                raise RuntimeError(f'{attr} did not initialize CUDA')
            setattr(self.voice.frontend, attr, session)
        self.audit()
        self.gpu = torch.cuda.get_device_name()
        self.load_seconds = time.perf_counter() - started
        self.prompts = {}

    def audit(self):
        parts = {}
        for name in ('llm', 'flow', 'hift'):
            devices = {p.device.type for p in getattr(self.voice.model, name).parameters()}
            if devices != {'cuda'}:
                raise RuntimeError(f'{name} has non-CUDA parameters: {devices}')
            parts[name] = 'cuda'
        for name in ('campplus_session', 'speech_tokenizer_session'):
            providers = getattr(self.voice.frontend, name).get_providers()
            if providers[0] != 'CUDAExecutionProvider':
                raise RuntimeError(f'{name} is not CUDA')
            parts[name] = providers
        return parts

    def render(self, req):
        import numpy as np
        import soundfile as sf
        import torch
        ref = Path(req.reference_path)
        info = sf.info(ref)
        if not 1 <= info.duration <= 30:
            raise ValueError('Use 1–30 seconds of clean single-speaker reference audio')
        self.audit()
        reference_hash = hashlib.sha256(ref.read_bytes()).hexdigest()
        if req.conditioning == 'in_context' and not req.reference_text.strip():
            raise ValueError('In-context cloning requires the exact reference transcript')
        key = hashlib.sha256(json.dumps([reference_hash, req.conditioning, req.reference_text, req.style]).encode()).hexdigest()
        instruction = 'You are a helpful assistant.'
        if req.style == 'conversational':
            instruction += ' Speak naturally, warmly and conversationally.'
        # Cache only speaker conditioning; never carry generated speech state.
        if key not in self.prompts:
            with torch.inference_mode():
                if req.conditioning == 'in_context':
                    prompt = self.voice.frontend.frontend_zero_shot('', instruction+'<|endofprompt|>'+req.reference_text,
                                                                 str(ref), self.voice.sample_rate, '')
                else:
                    prompt = self.voice.frontend.frontend_cross_lingual('', str(ref), self.voice.sample_rate, '')
            prompt.pop('text', None)
            prompt.pop('text_len', None)
            if len(self.prompts) >= 32:
                self.prompts.pop(next(iter(self.prompts)))
            self.prompts[key] = prompt
            if self.reference_execution is None:
                from .placement import reference_execution_audit
                self.reference_execution = reference_execution_audit(self.voice.frontend)
        inputs = dict(self.prompts[key])
        # CosyVoice3 requires an instruction delimiter even in plain cloning.
        text = req.text if req.conditioning == 'in_context' else instruction + '<|endofprompt|>' + req.text
        inputs['text'], inputs['text_len'] = self.voice.frontend._extract_text_token(text)
        import random
        random.seed(req.seed)
        np.random.seed(req.seed)
        torch.manual_seed(req.seed)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            waves = [part['tts_speech'] for part in self.voice.model.tts(**inputs, stream=False, speed=req.speed)]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if not waves:
            raise ValueError('No speech was produced')
        data = torch.cat(waves, dim=1).squeeze(0).float().cpu().numpy()
        if not data.size or not np.isfinite(data).all():
            raise ValueError('Empty or non-finite generated speech')
        peak = float(np.abs(data).max())
        if peak >= 1:
            # Preserve waveform shape; no integer saturation at file output.
            data *= .98 / peak
        output = Path(req.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.pending.wav')
        sf.write(temporary, data, self.voice.sample_rate, subtype='PCM_24')
        temporary.replace(output)
        report = {'policy': POLICY, 'source_revision': SOURCE_REVISION, 'model_revision': MODEL_REVISION,
                  'variant': 'rl', 'dtype': 'float32', 'gpu': self.gpu, 'devices': self.audit(),
                  'cpu_offload': False, 'reference_execution': self.reference_execution, 'reference_sha256': reference_hash, 'conditioning':req.conditioning, 'text': req.text, 'language': req.language,
                  'style': req.style, 'seed': req.seed, 'speed': req.speed, 'sample_rate': self.voice.sample_rate,
                  'audio_seconds': len(data) / self.voice.sample_rate, 'generation_seconds': elapsed,
                  'pre_gain_peak': peak, 'sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
        output.with_suffix('.model.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return report
