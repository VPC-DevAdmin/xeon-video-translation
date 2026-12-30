"""Prepare reusable native mattes and low-frequency surface geometry once per recording."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .media import FPS, probe, reader, size


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(root, source, alpha, normals=None):
    """Ingest an aligned lossless matte and optional DAViD crop normals."""
    root = Path(root) / "sources"
    root.mkdir(parents=True, exist_ok=True)
    key = digest(source)
    target = root / key
    if target.exists():
        raise FileExistsError(f"Source already prepared in {target}")
    h, w = size(probe(source))
    info = probe(alpha)
    if (
        size(info) != (h, w)
        or info["codec_name"] != "ffv1"
        or info["pix_fmt"] != "gray"
    ):
        raise ValueError("Use native-resolution FFV1 gray alpha")
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "source"
        stage.mkdir()
        shutil.copyfile(alpha, stage / "alpha.mkv")
        count = 0
        with (
            reader(source, source=True) as frames,
            reader(stage / "alpha.mkv", gray=True) as masks,
        ):
            while frames() is not None:
                mask = masks()
                if mask is None or mask.max() < 128 or mask.min() > 127:
                    raise ValueError(f"Missing or empty matte at frame {count}")
                count += 1
            if not count or masks() is not None:
                raise ValueError("Source and matte duration differ")
        meta = {
            "version": 1,
            "source": key,
            "height": h,
            "width": w,
            "frames": count,
            "fps": FPS,
            "alpha_sha256": digest(stage / "alpha.mkv"),
        }
        if normals:
            with np.load(normals, allow_pickle=False) as data:
                x, s = int(data["x0"]), int(data["size"])
                n = data["n"]
                if (
                    int(data["start"]) != 0
                    or x < 0
                    or x + s > w
                    or s != h
                    or n.ndim != 4
                    or n.shape[0] != count
                    or n.shape[-1] != 3
                    or n.shape[1] != n.shape[2]
                ):
                    raise ValueError(
                        "Normals must cover the source timeline and a full-height square"
                    )
                # Keep broad light geometry, never a low resolution copy of the skin.
                step = max(1, n.shape[1] // 128)
                small = n[:, ::step, ::step].astype(np.float16)
                if not np.isfinite(small).all():
                    raise ValueError("Invalid surface normals")
                np.save(stage / "normals.npy", small)
                meta.update(normal_x=x, normals_sha256=digest(stage / "normals.npy"))
        (stage / "analysis.json").write_text(json.dumps(meta, indent=2))
        stage.rename(target)
    return target
