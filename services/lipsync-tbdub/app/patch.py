"""CUDA face-tail layering with original frame order and NVENC output."""
import os
from pathlib import Path
import subprocess
from fractions import Fraction
from .decoder import SequentialCudaDecoder
from .engine import probe
import json
from .tensors import copy_face_patch, fade_weights, blend_weights


class _Preloaded:
    """All frames of a short clip, decoded up front, read like the sequential decoder."""
    def __init__(self, path):
        import torch
        decoder = SequentialCudaDecoder(path)
        frames, total = [], len(decoder)
        while sum(len(f) for f in frames) < total:
            frames.append(decoder.read(min(4, total-sum(len(f) for f in frames))))
        self.frames, self.position, self._audit = torch.cat(frames), 0, decoder.audit()
        del decoder

    def __len__(self):
        return len(self.frames)

    def read(self, count):
        batch = self.frames[self.position:self.position+count]
        if len(batch) != count:
            raise RuntimeError('Patch ended before the requested frame count')
        self.position += count
        return batch

    def audit(self):
        return self._audit


def apply_patch(req):
    import torch
    info = next(s for s in probe(req.video_path)['streams'] if s['codec_type'] == 'video')
    patch_info = next(s for s in probe(req.patch_path)['streams'] if s['codec_type'] == 'video')
    if (Fraction(info['avg_frame_rate']) != 25 or Fraction(patch_info['avg_frame_rate']) != 25
            or (info['width'], info['height']) != (patch_info['width'], patch_info['height'])):
        raise ValueError('Patch and source must have matching dimensions at 25 fps')
    # The patch is short: decode all of it before opening the second decoder. With two
    # GPU decoders reading in turn, one patch frame occasionally came back with wrong
    # levels and showed as a one-frame box around the face.
    patch = _Preloaded(req.patch_path)
    source = SequentialCudaDecoder(req.video_path)
    count = len(source)
    if req.start_frame + req.frames > count or req.patch_start_frame + req.frames > len(patch):
        raise ValueError('Patch frame range exceeds its source')
    x, y, size = req.roi
    if size < 2 or x >= info['width'] or y >= info['height'] or x+size <= 0 or y+size <= 0:
        raise ValueError('Patch crop is outside the video')
    # The primary face must remain intact when two presenters speak in turn.
    if req.primary_roi is not None:
        a,b,s = req.primary_roi
        if max(x,a) < min(x+size,a+s) and max(y,b) < min(y+size,b+s):
            raise ValueError('Outgoing face patch overlaps the incoming face crop')
    # The settling face eases back to the original over the whole tail rather than switching off.
    tail_frames = len(patch)
    sidecar = Path(req.patch_path).with_suffix('.discs.json')
    discs = json.loads(sidecar.read_text()) if sidecar.is_file() else None
    fades = getattr(req, 'fade', True) and os.environ.get('TBDUB_SETTLE_FADE','1') == '1'
    def fade(position, n):
        if not fades:
            return None
        begin = req.patch_start_frame+position-req.start_frame
        weights = fade_weights(begin, n, tail_frames, rising=False)
        # In a pause the two mouths are both near rest and differ only in how far they
        # are closed: fading between them reads as the mouth closing, where a whole
        # switch shows as a snap.
        if discs is None or len(discs) < begin+n or getattr(req, 'blend_mouth', False):
            return weights
        # The mouth switches whole; only skin and beard fade (two blended mouths ghost).
        return blend_weights(weights, discs[begin:begin+n], info['height'], info['width'], 'cuda')
    skipped = 0
    while skipped < req.patch_start_frame:
        n = min(4, req.patch_start_frame-skipped)
        patch.read(n)
        skipped += n
    output = Path(req.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.stem+'.encoding.mp4')
    if os.environ.get('TBDUB_ENCODER','legacy') == 'cuda':
        from .encoder import GpuEncoder
        writer = GpuEncoder(output,info['width'],info['height'])
        try:
            position = 0
            with torch.inference_mode():
                while position < count:
                    boundary = req.start_frame if position < req.start_frame else req.start_frame+req.frames
                    n = min(4,count-position,boundary-position if position < boundary else count-position)
                    frames = source.read(n)
                    if req.start_frame <= position < req.start_frame+req.frames:
                        frames = copy_face_patch(frames,patch.read(n),req.roi,fade(position,n))
                    writer.write(frames)
                    position += n
            writer.finish(count)
            return {'policy':'tbdub-face-settle-v1','fade_out':fades,'mouth_switches_whole':fades and discs is not None and not getattr(req,'blend_mouth',False),'frames':count,'patched_frames':req.frames,
                'start_frame':req.start_frame,'roi':req.roi,'cpu_offload':False,
                'encoder':'PyNvVideoCodec CUDA input','raw_frame_host_transfer_bytes':0,
                'source_decoder':source.audit(),'patch_decoder':patch.audit()}
        finally:
            writer.abort()
    command = ['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f"{info['width']}x{info['height']}",'-r','25','-i','pipe:0','-an',
        '-c:v','h264_nvenc','-preset','p7','-tune','hq','-rc','vbr','-cq','16','-b:v','0',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    with output.with_suffix('.encode.log').open('wb') as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            position = 0
            with torch.inference_mode():
                while position < count:
                    # Split at patch boundaries so only the required tail is decoded.
                    boundary = req.start_frame if position < req.start_frame else req.start_frame+req.frames
                    n = min(4, count-position, boundary-position if position < boundary else count-position)
                    frames = source.read(n)
                    if req.start_frame <= position < req.start_frame+req.frames:
                        frames = copy_face_patch(frames,patch.read(n),req.roi,fade(position,n))
                    process.stdin.write(frames.permute(0,2,3,1).contiguous().cpu().numpy().tobytes())
                    position += n
            process.stdin.close()
            if process.wait(timeout=120):
                raise RuntimeError('Face-tail NVENC encoding failed')
            actual = int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                '-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(tmp)],text=True).strip())
            if actual != count:
                raise RuntimeError('Face-tail layering changed the frame count')
            os.replace(tmp,output)
            return {'policy':'tbdub-face-settle-v1','fade_out':fades,'mouth_switches_whole':fades and discs is not None and not getattr(req,'blend_mouth',False),'frames':count,'patched_frames':req.frames,
                'start_frame':req.start_frame,'roi':req.roi,'cpu_offload':False,
                'source_decoder':source.audit(),'patch_decoder':patch.audit()}
        finally:
            if process.poll() is None:
                process.kill();process.wait(timeout=10)
            tmp.unlink(missing_ok=True)
