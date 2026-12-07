"""Pinned, CUDA-only TBDub comparison on explicitly selected single-face ROIs.

Run in an isolated TBDub environment. This adapter does not change serving.
NVDEC and CUDA crop/resize prepare the existing PIL model interface; that
interface still transfers crops to host RAM. DiT, VAE and HuBERT stay on CUDA.
Fixed outer crop edges replace frame-wise mouth segmentation and pose gates.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def probe(path):
    return json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_streams', '-show_format',
        '-of', 'json', str(path)], text=True))


def validate_case(case):
    info = probe(case['source'])
    stream = next(s for s in info['streams'] if s['codec_type'] == 'video')
    if Fraction(stream['avg_frame_rate']) != 25:
        raise ValueError('TBDub trial requires a prepared 25 fps video')
    if any(float(s.get('rotation', 0)) != 0 for s in stream.get('side_data_list', [])) or float(stream.get('tags', {}).get('rotate', 0)):
        raise ValueError('Normalize display rotation before the trial')
    x, y, size = case['roi']
    if any(type(v) is not int for v in (x, y, size)) or min(x, y) < 0 or size < 32:
        raise ValueError('ROI must be integer [x, y, square_size] with positive size')
    if x + size > stream['width'] or y + size > stream['height']:
        raise ValueError('ROI extends outside the source')
    audio = probe(case['audio'])
    expected = round(float(audio['format']['duration']) * 25)
    if expected < 1 or expected > 400:
        raise ValueError('Use challenge windows of at most 16 seconds')
    if abs(expected / 25 - float(audio['format']['duration'])) > .001:
        raise ValueError('Driving WAV must fit the 25 fps frame grid exactly')
    if float(info['format']['duration']) + .001 < expected / 25:
        raise ValueError('Source is shorter than driving audio; source looping is prohibited')
    return expected


def validate_weights(root, mode):
    config = json.loads((root / 'config.json').read_text())
    variant = config['variants'][mode]
    if len(variant['checkpoints']) != 1:
        raise ValueError('Expected one standalone DiT checkpoint')
    checkpoint = root / variant['checkpoints'][0]
    if checkpoint.stat().st_size != variant['checkpoint_size_bytes'] or sha256(checkpoint) != variant['checkpoint_sha256']:
        raise ValueError('TBDub checkpoint checksum does not match its published manifest')
    # Auxiliary downloads must have pinned revisions and matching captured hashes.
    download = json.loads((root / 'download-manifest.json').read_text())
    for item in download:
        if len(item['revision']) != 40:
            raise ValueError('Unpinned auxiliary model revision')
        destination = root / 'hubert-large-ll60k' if item['repo'] == 'facebook/hubert-large-ll60k' else root
        for name, evidence in item['files'].items():
            if name.startswith('tbdub_') and name != checkpoint.name:
                continue
            if sha256(destination / name) != evidence['sha256']:
                raise ValueError(f'Auxiliary checksum mismatch: {name}')
    return download


def cuda_crop_frames(path, roi, count):
    import numpy as np
    import torch
    import PyNvVideoCodec as nvc
    from PIL import Image

    decoder = nvc.SimpleDecoder(str(path), gpu_id=0, use_device_memory=True,
        output_color_type=nvc.OutputColorType.RGBP)
    if len(decoder) < count:
        raise RuntimeError('Source decoder has too few frames')
    x, y, size = roi
    images = []
    with torch.inference_mode():
        while len(images) < count:
            decoded = decoder.get_batch_frames(min(4, count - len(images)))
            if not decoded:
                raise RuntimeError('NVDEC ended early')
            tensors = [torch.from_dlpack(f) for f in decoded]
            if any(t.device.type != 'cuda' or t.ndim != 3 or t.shape[0] != 3 for t in tensors):
                raise RuntimeError('NVDEC did not return planar RGB on CUDA')
            crops = torch.stack([t[:, y:y+size, x:x+size] for t in tensors]).float()
            resized = torch.nn.functional.interpolate(crops, size=(512,512), mode='bilinear', align_corners=False, antialias=True)
            host = resized.round().clamp(0,255).byte().permute(0,2,3,1).contiguous().cpu().numpy()
            images.extend(Image.fromarray(np.array(frame, copy=True)) for frame in host)
    return images


def nvenc_save(frames, name, directory, audio_path=None):
    import numpy as np
    import itertools
    out = Path(directory) / (name + '.mp4')
    frames = iter(frames)
    first = next(frames)
    height, width = np.asarray(first).shape[:2]
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', '25', '-i', 'pipe:0']
    if audio_path:
        command += ['-i', str(audio_path), '-map', '0:v:0', '-map', '1:a:0', '-c:a', 'aac', '-b:a', '192k']
    command += ['-c:v', 'h264_nvenc', '-preset', 'p7', '-tune', 'hq', '-rc', 'vbr',
        '-cq', '16', '-b:v', '0', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)]
    with out.with_suffix('.encode.log').open('wb') as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            for frame in itertools.chain([first],frames):
                process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
            process.stdin.close()
            if process.wait(timeout=120):
                raise RuntimeError('NVENC encode failed; see encode log')
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


def device_audit(pipeline):
    # Wrapped weights may move between stages: inspect after load and inference.
    result = {}
    for name in ('dit', 'vae', 'hubert_processor'):
        model = getattr(pipeline, name)
        counts = Counter(str(p.device) for p in model.parameters())
        if not counts or any(not key.startswith('cuda') for key in counts):
            raise RuntimeError(f'{name} has non-CUDA parameters: {counts}')
        result[name] = dict(counts)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--source-revision', required=True)
    p.add_argument('--checkpoints', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--mode', choices=['student','teacher'], required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    revision = subprocess.check_output(['git','-C',str(args.repo),'rev-parse','HEAD'],text=True).strip()
    if revision != args.source_revision or len(revision) != 40:
        raise ValueError('Source revision mismatch')
    if subprocess.check_output(['git','-C',str(args.repo),'status','--porcelain'],text=True).strip():
        raise ValueError('TBDub source has unrecorded changes')
    cases = json.loads(args.cases.read_text())
    if not cases:
        raise ValueError('Provide at least one challenge case')
    expected = [validate_case(case) for case in cases]
    if len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate case IDs')
    for c in cases:
        if Path(c['id']).name != c['id'] or c['id'] in ('.','..'):
            raise ValueError('Case ID must be a plain filename')
    weights = validate_weights(args.checkpoints, args.mode)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('TBDub trials require CUDA; CPU fallback is prohibited')
    torch.cuda.set_device(0)
    sys.path.insert(0,str(args.repo))
    import inference
    from diffsynth.models import tbdub_dit
    # CUDA PyTorch SDPA is the compatibility baseline for SM120. Optional
    # upstream FA2/FA3 wheels may target older GPUs and are not silently used.
    tbdub_dit.FLASH_ATTN_3_AVAILABLE = False
    tbdub_dit.FLASH_ATTN_2_AVAILABLE = False
    tbdub_dit.SAGE_ATTN_AVAILABLE = False
    inference.save_video_with_audio = nvenc_save
    cli = inference.parse_args(['--video', cases[0]['source'], '--audio', cases[0]['audio'],
        '--checkpoint-dir', str(args.checkpoints), '--inference-mode', args.mode,
        '--cropped-input', '--no-cpu-offload',
        '--motion-from-latents' if args.mode == 'student' else '--no-motion-from-latents', '--seed', '42'])
    args.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    pipeline, embedding = inference.build_pipeline(cli)
    torch.cuda.synchronize()
    report = {'model':'TBDub', 'mode':args.mode, 'source_revision':revision,
        'adapter_sha256':sha256(__file__), 'nvcodec':importlib.metadata.version('PyNvVideoCodec'),
        'weights':weights, 'torch':torch.__version__, 'cuda':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(0), 'capability':list(torch.cuda.get_device_capability(0)),
        'attention':'PyTorch CUDA SDPA', 'cpu_offload':False, 'motion_from_latents':cli.motion_from_latents,
        'preprocessing':'manual single-speaker square ROI; NVDEC + CUDA crop/resize + PIL host interface',
        'encoding':'NVENC; upstream Lab color correction still runs on CPU',
        'load_seconds':time.perf_counter()-started, 'loaded_devices':device_audit(pipeline),
        'production_approved':False, 'cases':[]}
    for case, frames in zip(cases, expected):
        row = {'id':case['id'], 'roi':case['roi'], 'expected_frames':frames,
            'input_hashes':{k:sha256(case[k]) for k in ['source','audio']}, 'quality_status':'unreviewed'}
        report['cases'].append(row)
        try:
            started = time.perf_counter()
            crops = cuda_crop_frames(case['source'], case['roi'], frames)
            row['prepare_seconds'] = time.perf_counter()-started
            sample = inference.PreprocessedSample(crops,crops,[[0,0,512,512]]*frames,case['audio'])
            cli.output_dir = str(args.output / case['id'])
            Path(cli.output_dir).mkdir(exist_ok=True)
            nvenc_save(crops,'reference',cli.output_dir,audio_path=case['audio'])
            started = time.perf_counter()
            with torch.inference_mode():
                out = inference.run_inference(pipeline,embedding,sample,case['id'],cli)
            torch.cuda.synchronize()
            row.update(wall_seconds=time.perf_counter()-started,output=str(out),probe=probe(out),
                sha256=sha256(out),devices_after=device_audit(pipeline),
                peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_torch_reserved_bytes=torch.cuda.max_memory_reserved())
            decoded = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
                '-show_entries','stream=nb_read_frames','-of','json',str(out)],text=True))
            row['actual_frames'] = int(decoded['streams'][0]['nb_read_frames'])
            if row['actual_frames'] != frames:
                raise RuntimeError('Generated frame count differs from the complete source/audio slot')
            row['status'] = 'completed'
        except Exception as exc:
            row.update(status='failed',error=str(exc))
            raise
        finally:
            (args.output/'report.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(row),flush=True)


if __name__ == '__main__':
    main()
