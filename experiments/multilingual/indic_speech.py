#!/usr/bin/env python3
"""Isolated IndicF5 CUDA trials; never enables an unsupported production language.

Uses reviewed, pinned local snapshots and the released weights directly. Mel
analysis, flow generation, Vocos, reference gain/resampling and ASR networks
run on CUDA. File I/O and final CTC token decoding are host operations.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import types
import unicodedata

REVISIONS = {
    'indicf5': 'fb652a96e508091045890dae5bb99fe511facbcf',
    'indic-asr': '2a77d305038dfc502fd9464e7d028b90381976cb',
    'vocos': '0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21',
}
POLICY = 'indicf5-cuda-evaluation-v1'
LANGUAGES = {'gu', 'ta', 'pa'}
CHECKPOINT_SHA = 'ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_snapshot(root, revision):
    manifest = json.loads((root / 'download-manifest.json').read_text())
    if manifest['revision'] != revision:
        raise ValueError('Unapproved model revision')
    for name, expected in manifest['sha256'].items():
        path = root / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Model snapshot checksum mismatch: {path.name}')
    return manifest


def letter_count(text):
    # Do not count UTF-8 bytes as spoken duration: Indic code points use more
    # bytes than Latin letters. Combining vowel signs are not extra syllables.
    return sum(unicodedata.category(c).startswith(('L', 'N'))
               for c in unicodedata.normalize('NFC', text))


def duration_frames(reference_samples, reference_text, text, source_seconds, timed):
    if not 0 < source_seconds <= 18 or not letter_count(reference_text) or not letter_count(text):
        raise ValueError('Invalid duration input')
    reference_frames = reference_samples // 256
    if timed:
        seconds = source_seconds
    else:
        # F5 requires a duration; this is a heuristic, not a duration predictor.
        # Floor at the source slot to retain benchmark frame coverage. Report
        # the constraint explicitly, rather than calling it free generation.
        estimate = reference_samples / 24000 * letter_count(text) / letter_count(reference_text)
        seconds = max(source_seconds, estimate)
    if seconds > 17.7 or reference_frames + math.ceil(seconds * 24000 / 256) > 4096:
        raise ValueError('Trial exceeds available source or F5 context')
    return reference_frames, reference_frames + math.ceil(seconds * 24000 / 256), seconds


def verified_synthesis(report, audio, reference_sha):
    if (report.get('policy') != POLICY or report.get('model_revision') != REVISIONS['indicf5']
        or report.get('checkpoint_sha256') != CHECKPOINT_SHA or report.get('cpu_offload') is not False
        or report.get('reference_sha256') != reference_sha or report.get('audio_time_stretch') is not False
        or report.get('devices') != dict(flow='cuda', mel='cuda', vocoder='cuda', reference_dsp='cuda')
        or not Path(audio).is_file() or digest(audio) != report.get('sha256')):
        raise ValueError('Unverified Indic synthesis provenance')


def audit_ort_profile(events):
    """Permit small shape bookkeeping; reject host neural tensor execution."""
    shape_ops = {'Shape', 'Size', 'Gather', 'Concat', 'Unsqueeze', 'Squeeze', 'Slice',
                 'Cast', 'Add', 'Sub', 'Mul', 'Div', 'Reshape', 'Equal', 'Less', 'Where',
                 'Range', 'ReduceProd', 'ReduceSum', 'Greater', 'LessOrEqual'}
    cpu = []
    masks = []
    gpu = 0
    for event in events:
        args = event.get('args', {})
        provider = args.get('provider')
        if provider == 'CUDAExecutionProvider':
            gpu += 1
        if provider != 'CPUExecutionProvider':
            continue
        op = args.get('op_name')
        outputs = args.get('output_type_shape', [])
        inputs = args.get('input_type_shape', [])
        def small(tensors, integers=False):
            return bool(tensors) and all(
                (not integers or dtype in {'int64', 'int32', 'bool'}) and math.prod(shape) <= 128
                for tensor in tensors for dtype, shape in tensor.items())
        permitted = op in shape_ops and small(outputs, integers=True)
        # A shape can be queried without copying its large input tensor.
        if op not in {'Shape', 'Size'}:
            permitted = permitted and small(inputs)
        # Integer lengths sometimes cast to a scalar float before division.
        if op == 'Cast' and small(inputs, integers=True) and small(outputs):
            permitted = True
        # ORT places three boolean attention-mask construction operations on
        # the host. They contain no acoustic values or learned parameters.
        mask = (op in {'Tile', 'Transpose', 'And'} and bool(outputs)
            and all(dtype == 'bool' and math.prod(shape) <= 1_000_000
                    for tensor in outputs for dtype, shape in tensor.items())
            and bool(inputs) and all(dtype in {'bool', 'int64', 'int32'} and math.prod(shape) <= 1_000_000
                    for tensor in inputs for dtype, shape in tensor.items()))
        permitted = permitted or mask
        if not permitted:
            raise RuntimeError(f'Forbidden ONNX CPU operation: {op}: {inputs} -> {outputs}')
        (masks if mask else cpu).append(dict(op=op, name=event['name'], output_type_shape=outputs))
    if gpu == 0:
        raise RuntimeError('No CUDA neural operations were observed')
    return dict(cuda_operations=gpu, cpu_shape_operations=cpu,
                cpu_attention_mask_operations=masks, cpu_neural_operations=0)


def load_f5(root):
    import torch
    from safetensors.torch import load_file
    from vocos import Vocos
    # Import only inference modules. The upstream model/__init__ imports a
    # training harness and optional training dependencies unnecessarily.
    for name, path in [('f5_tts', root / 'f5_tts'), ('f5_tts.model', root / 'f5_tts/model')]:
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    from f5_tts.model.cfm import CFM
    from f5_tts.model.backbones.dit import DiT
    vocab = {line.rstrip('\n'): i for i, line in enumerate(
        (root / 'checkpoints/vocab.txt').read_text().splitlines(keepends=True))}
    model = CFM(transformer=DiT(dim=1024, depth=22, heads=16, ff_mult=2,
        text_dim=512, conv_layers=4, text_num_embeds=len(vocab), mel_dim=100),
        mel_spec_kwargs=dict(n_fft=1024, hop_length=256, win_length=1024,
            n_mel_channels=100, target_sample_rate=24000, mel_spec_type='vocos'),
        odeint_kwargs={'method': 'euler'}, vocab_char_map=vocab)
    vocoder = Vocos.from_hparams(str(root.parent / 'vocos/config.yaml'))
    state = load_file(str(root / 'model.safetensors'))
    prefixes = ('ema_model._orig_mod.', 'vocoder._orig_mod.')
    if any(not key.startswith(prefixes) for key in state):
        raise ValueError('Unknown released checkpoint key')
    model.load_state_dict({k.removeprefix(prefixes[0]): v for k, v in state.items()
                           if k.startswith(prefixes[0])}, strict=True)
    vocoder.load_state_dict({k.removeprefix(prefixes[1]): v for k, v in state.items()
                             if k.startswith(prefixes[1])}, strict=True)
    model.cuda().eval(); vocoder.cuda().eval()
    for network in (model, vocoder):
        if any(p.device.type != 'cuda' for p in network.parameters()):
            raise RuntimeError('CPU neural inference is forbidden')
    return model, vocoder


class Recognizer:
    def __init__(self, root):
        import torch
        import onnxruntime as ort
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('CUDA ONNX runtime is unavailable')
        self.preprocessor = torch.jit.load(str(root / 'assets/preprocessor.ts'), map_location='cuda').eval()
        self.sessions = {}
        self.audits = {}
        self.profiles = {}
        for name in ('encoder', 'ctc_decoder'):
            options = ort.SessionOptions()
            options.enable_profiling = True
            options.profile_file_prefix = '/tmp/indic-' + name
            # ORT prefers host execution for small integer shape operations.
            # Audit the executed graph before exposing a recognition result.
            session = ort.InferenceSession(str(root / f'assets/{name}.onnx'), options,
                                          providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            session.disable_fallback()
            if session.get_providers()[0] != 'CUDAExecutionProvider':
                raise RuntimeError('ONNX CUDA provider is required')
            self.sessions[name] = session
        self.vocab = json.loads((root / 'assets/vocab.json').read_text())
        self.masks = json.loads((root / 'assets/language_masks.json').read_text())

    def recognize(self, path, language):
        import numpy as np
        import torch
        import torchaudio
        import soundfile as sf
        data, rate = sf.read(path, dtype='float32', always_2d=True)
        wave = torch.from_numpy(data).cuda().mean(1).unsqueeze(0)
        wave = torchaudio.functional.resample(wave, rate, 16000)
        with torch.inference_mode():
            signal, length = self.preprocessor(input_signal=wave,
                length=torch.tensor([wave.shape[-1]], device='cuda'))
        if signal.device.type != 'cuda' or length.device.type != 'cuda':
            raise RuntimeError('ASR preprocessing returned host tensors')
        signal = signal.contiguous(); length = length.contiguous()
        torch.cuda.synchronize()
        binding = self.sessions['encoder'].io_binding()
        for name, tensor, dtype in [('audio_signal', signal, np.float32), ('length', length, np.int64)]:
            binding.bind_input(name, 'cuda', 0, dtype, tuple(tensor.shape), tensor.data_ptr())
        for output in self.sessions['encoder'].get_outputs():
            binding.bind_output(output.name, 'cuda', 0)
        self.sessions['encoder'].run_with_iobinding(binding)
        encoded = binding.get_outputs()[0]
        ctc = self.sessions['ctc_decoder'].io_binding()
        ctc.bind_ortvalue_input('encoder_output', encoded)
        ctc.bind_output('logprobs', 'cuda', 0)
        self.sessions['ctc_decoder'].run_with_iobinding(ctc)
        for name, session in self.sessions.items():
            if name not in self.audits:
                if name not in self.profiles:
                    profile = Path(session.end_profiling())
                    self.profiles[name] = json.loads(profile.read_text())
                self.audits[name] = audit_ort_profile(self.profiles[name])
        # Final token decoding is host bookkeeping, after both GPU networks.
        scores = ctc.get_outputs()[0].numpy()[0][:, self.masks[language]]
        indices = scores.argmax(-1)
        collapsed = indices[np.r_[True, indices[1:] != indices[:-1]]]
        text = ''.join(self.vocab[language][int(i)] for i in collapsed if i != 256).replace('▁', ' ').strip()
        return dict(text=text, language=language, audio_sha256=digest(path),
            model_revision=REVISIONS['indic-asr'], device='cuda', cpu_offload=False,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider'], gpu_execution_audit=self.audits,
            decoding='ctc', alignment_available=False,
            words=[], policy='indic-conformer-cuda-ctc-v1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--reference-transcripts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--qc-url', default='http://127.0.0.1:8111')
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument('--speech-only', action='store_true')
    phases.add_argument('--review-only', action='store_true')
    args = parser.parse_args()
    scripts = next((p / 'scripts' for p in Path(__file__).parents if (p / 'scripts/evaluate_languages.py').is_file()), None)
    if scripts is not None:
        sys.path.insert(0, str(scripts))
    from evaluate_languages import post, save, character_error_rate
    import torch
    import torchaudio
    import soundfile as sf
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    manifest = json.loads(args.manifest.read_text())
    if not set(manifest['languages']) or not set(manifest['languages']) <= LANGUAGES:
        raise ValueError('Use only validated Indic trial languages')
    lock = json.loads((Path(__file__).parent / 'indic-runtime-lock.json').read_text())
    required = ['indicf5'] if args.speech_only else ['indicf5', 'indic-asr']
    snapshots = {name: verify_snapshot(args.models / name, REVISIONS[name]) for name in required}
    for name, snapshot in snapshots.items():
        if snapshot != lock['models'][name]:
            raise ValueError('Snapshot manifest differs from the reviewed runtime lock')
    if digest(args.models / 'vocos/config.yaml') != lock['models']['vocos']['sha256']['config.yaml']:
        raise ValueError('Vocos architecture checksum mismatch')
    references = json.loads(args.reference_transcripts.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / 'manifest.json', manifest)
    model, vocoder = (None, None) if args.review_only else load_f5(args.models / 'indicf5')
    asr = None if args.speech_only else Recognizer(args.models / 'indic-asr')
    save(args.output / 'service.json', dict(policy=POLICY, revisions=REVISIONS,
        snapshot_manifest_sha256={n:digest(args.models / n / 'download-manifest.json') for n in snapshots},
        cpu_offload=False, gpu=torch.cuda.get_device_name(), torch_version=torch.__version__))
    prepared = {}
    for speaker, ref in manifest['references'].items():
        recognition = references[speaker]
        if (digest(ref['path']) != ref['sha256'] or recognition['audio_sha256'] != ref['sha256']
            or recognition.get('language') != 'English' or recognition.get('cpu_offload') is not False
            or recognition.get('asr_revision') != '7278e1e70fe206f11671096ffdd38061171dd6e5'):
            raise ValueError('Reference transcript/audio mismatch')
        data, rate = sf.read(ref['path'], dtype='float32', always_2d=True)
        wave = torch.from_numpy(data).cuda().mean(1).unsqueeze(0)
        wave = torchaudio.functional.resample(wave, rate, 24000)
        rms = wave.square().mean().sqrt()
        wave *= torch.clamp(.1 / rms.clamp_min(1e-6), min=1, max=4)
        prepared[speaker] = wave
    started = time.time()
    for language in manifest['languages']:
        for case in manifest['cases']:
            for mode in (['natural', 'timed'] if case['id'] in manifest['timed_cases'] else ['natural']):
                name = f"{language}-{case['id']}-{mode}"
                audio = args.output / (name + '.wav')
                record_path = args.output / (name + '.evaluation.json')
                reference = manifest['references'][case['speaker']]
                text = case['texts'][language]
                ref_text = references[case['speaker']]['text'].strip()
                if not ref_text.endswith(('.', '?', '!')): ref_text += '.'
                wave = prepared[case['speaker']]
                ref_frames, total_frames, seconds = duration_frames(wave.shape[-1], ref_text,
                    text, case['end'] - case['start'], mode == 'timed')
                request = dict(text=text, language=language, reference_path=reference['path'],
                    reference_text=ref_text, output_path=str(audio), seed=manifest['seed'],
                    mode=mode, duration_method='source-slot' if mode == 'timed' else 'letter-ratio-with-source-floor',
                    flow_duration_frames=total_frames, reference_frames=ref_frames, steps=32,
                    cfg_strength=2., sway_sampling_coef=-1., intended_seconds=seconds)
                cached = json.loads(record_path.read_text()) if record_path.exists() else {}
                if cached.get('synthesis'):
                    try:
                        verified_synthesis(cached['synthesis']['report'], audio, reference['sha256'])
                    except ValueError:
                        cached = {}
                if (cached.get('request') == request and cached.get('status') == 'measured; human review pending'
                    and audio.exists() and cached['synthesis']['report']['sha256'] == digest(audio)
                    and cached['synthesis']['report']['model_revision'] == REVISIONS['indicf5']):
                    print(json.dumps(dict(case=name, status='verified cached')), flush=True); continue
                record = dict(request=request, language=language, speaker=case['speaker'],
                    source_start=case['start'], source_end=case['end'], english=case['english'])
                try:
                    old = cached.get('synthesis', {}).get('report', {})
                    reusable = bool(old) and cached.get('request') == request
                    if reusable:
                        report = old
                        record['synthesis'] = cached['synthesis']
                    else:
                        if args.review_only:
                            raise ValueError('Review-only mode needs verified generated speech')
                        print(json.dumps(dict(case=name, status='synthesizing')), flush=True)
                        torch.cuda.synchronize(); began = time.perf_counter()
                        with torch.inference_mode():
                            mel, _ = model.sample(cond=wave, text=[ref_text + ' ' + text], duration=total_frames,
                                steps=32, cfg_strength=2., sway_sampling_coef=-1., seed=manifest['seed'])
                            output = vocoder.decode(mel[:, ref_frames:, :].permute(0, 2, 1)).flatten()
                            if not torch.isfinite(output).all() or output.numel() < 2400:
                                raise ValueError('Invalid synthesized waveform')
                            peak = output.abs().max()
                            output /= torch.clamp(peak / .98, min=1)
                            torch.cuda.synchronize(); elapsed = time.perf_counter() - began
                            sf.write(audio, output.cpu().numpy(), 24000, subtype='PCM_24')
                        report = dict(policy=POLICY, model_revision=REVISIONS['indicf5'],
                            asr_revision=REVISIONS['indic-asr'], checkpoint_sha256=CHECKPOINT_SHA,
                            reference_sha256=reference['sha256'], sha256=digest(audio), cpu_offload=False,
                            devices=dict(flow='cuda', mel='cuda', vocoder='cuda', reference_dsp='cuda'),
                            audio_seconds=output.numel() / 24000, generation_seconds=elapsed,
                            duration_method=request['duration_method'], audio_time_stretch=False)
                        record['synthesis'] = dict(audio_path=str(audio), report=report)
                    verified_synthesis(report, audio, reference['sha256'])
                    record['duration_ratio'] = report['audio_seconds'] / (case['end'] - case['start'])
                    record['status'] = 'synthesized; recognition pending'
                    save(record_path, record)
                    if args.speech_only:
                        print(json.dumps(dict(case=name, status=record['status'])), flush=True)
                        continue
                    print(json.dumps(dict(case=name, status='recognizing and reviewing')), flush=True)
                    record['recognition'] = asr.recognize(audio, language)
                    for key, endpoint in [('activity', '/activity'), ('acoustic_review', '/quality')]:
                        result = post(args.qc_url, endpoint, dict(audio_path=str(audio)))
                        if result.get('audio_sha256') != report['sha256'] or result.get('cpu_offload') is not False:
                            raise ValueError('Unverified acoustic diagnostic')
                        record[key] = result
                    record['character_error_rate'] = character_error_rate(text, record['recognition']['text'])
                    record['asr_review_needed'] = record['character_error_rate'] > .10
                    record['status'] = 'measured; human review pending'
                    record['human_review_required'] = ['meaning', 'native pronunciation', 'voice identity', 'prosody']
                except Exception as exc:
                    record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                save(record_path, record)
                print(json.dumps(dict(case=name, status=record['status'], cer=record.get('character_error_rate'),
                                     error=record.get('error'))), flush=True)
    records = [json.loads(p.read_text()) for p in sorted(args.output.glob('*.evaluation.json'))]
    save(args.output / 'summary.json', dict(elapsed_seconds=time.time() - started, results=records,
        accepted=False, next_gate='Native-language and voice identity listening review; no production promotion.'))
    if len(records) != len(manifest['languages']) * (len(manifest['cases']) + len(manifest['timed_cases'])) or any(
            r['status'] != ('synthesized; recognition pending' if args.speech_only else 'measured; human review pending')
            for r in records):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
