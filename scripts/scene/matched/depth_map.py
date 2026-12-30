"""Estimate relative nearness for one sharp, fixed plate using local model weights."""

import argparse
import hashlib
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def estimate(model, sources, device):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(model, local_files_only=True)
    net = (
        AutoModelForDepthEstimation.from_pretrained(model, local_files_only=True)
        .to(device)
        .eval()
    )
    for src in sources:
        with Image.open(src) as image:
            inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        with torch.inference_mode():
            d = net(**{k: v.to(device) for k, v in inputs.items()}).predicted_depth
            depth = d[0].float().cpu().numpy()
        lo, hi = np.percentile(depth, [1, 99.5])
        if not np.isfinite(depth).all() or hi <= lo:
            raise ValueError(f"Invalid relative depth for {src}")
        near = np.clip((depth - lo) / (hi - lo), 0, 1).astype(np.float32)
        with Path(src.stem + ".depth.npz").open("xb") as f:
            np.savez_compressed(f, near=near, source_sha256=digest(src))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    estimate(args.model, args.sources, args.device)
