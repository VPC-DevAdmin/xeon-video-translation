#!/usr/bin/env python3
"""Check batched CUDA pixel order against one-frame NVDEC reads.

Run inside the TBDub container with PYTHONPATH=/app:/opt/TBDub. Use the actual
25 fps renderer input, including its final partial batch and B-frames. No model
weights are loaded. This supplements PTS checks: bad images can retain valid PTS.
"""
import argparse
import json
import torch
import PyNvVideoCodec as nvc
from app.decoder import SequentialCudaDecoder


def check(source):
    if not torch.cuda.is_available():
        raise RuntimeError('This regression check requires CUDA and NVDEC')
    reference = nvc.SimpleDecoder(source, gpu_id=0, use_device_memory=True,
                                 output_color_type=nvc.OutputColorType.RGBP)
    tested = SequentialCudaDecoder(source)
    count = len(tested)
    mismatches = []
    with torch.inference_mode():
        for start in range(0, count, 4):
            size = min(4, count - start)
            actual = tested.read(size)
            for offset in range(size):
                frames = reference.get_batch_frames(1)
                if len(frames) != 1:
                    raise RuntimeError('Reference NVDEC ended early')
                expected = torch.from_dlpack(frames[0]).clone()
                torch.cuda.current_stream().synchronize()
                if not torch.equal(actual[offset], expected):
                    mismatches.append(start + offset)
    report = {**tested.audit(), 'pixel_reference': 'one-frame NVDEC reads',
              'mismatched_frames': mismatches}
    if mismatches:
        raise RuntimeError(json.dumps(report))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video')
    args = parser.parse_args()
    print(json.dumps(check(args.video), indent=2))
