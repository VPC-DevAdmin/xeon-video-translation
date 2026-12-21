"""Prepare a bounded luma detail layer from five original capture frames."""

import json
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .media import FPS, probe, reader, size
from .prepare import digest


def center_index(i, rate):
    # Last input timestamp that rounds to output tick i in FFmpeg's fps filter.
    return ((2 * i + 1) * rate.numerator - 1) // (2 * FPS * rate.denominator)


def recover(frames):
    """Only reinforce detail supported by neighbors on both sides of the center."""
    center = frames[2]
    h, w = center.shape
    small = (max(48, w // 3), max(48, h // 3))
    images = [cv2.resize(f, small, interpolation=cv2.INTER_AREA) for f in frames]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)
    y = center.astype(np.float32)
    detail = y - cv2.GaussianBlur(y, (7, 7), 1.15)
    support = []
    for j in (0, 1, 3, 4):
        field = flow.calc(images[2], images[j], None)
        field *= (w / small[0], h / small[1])
        displacement = cv2.resize(field, (w, h))
        aligned = cv2.remap(
            frames[j],
            grid + displacement,
            None,
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        ).astype(np.float32)
        other = aligned - cv2.GaussianBlur(aligned, (7, 7), 1.15)
        # Reject occlusions, large motion, cuts and inconsistent edges.
        error = cv2.blur(np.abs(aligned - y), (5, 5))
        moving = np.maximum(
            np.abs(displacement[:, :, 0]), np.abs(displacement[:, :, 1])
        )
        confidence = np.clip((9 - error) / 6, 0, 1) * np.clip((11 - moving) / 6, 0, 1)
        evidence = np.clip(other * np.sign(detail), 0, np.abs(detail) * 1.3)
        support.append(confidence * evidence)
    # No temporal RGB blending, changes of edge polarity, or foreign textures.
    both = np.minimum(support[0] + support[1], support[2] + support[3]) * 0.5
    boost = (
        0.55 * both * np.sign(detail) * np.clip((np.abs(detail) - 0.65) / 1.75, 0, 1)
    )
    return np.rint(np.clip(boost, -5, 5) * 16).astype(np.int8)


def prepare_detail(root, source, workers=4, *, reconstruction=False):
    """Attach a reusable native-frame analysis to an already prepared source."""
    from .reconstruct import reconstruct

    name = "reconstruction" if reconstruction else "detail"
    process = reconstruct if reconstruction else recover
    key = digest(source)
    folder = Path(root) / "sources" / key
    meta = json.loads((folder / "analysis.json").read_text())
    info = probe(source)
    h, w = size(info)
    rate = Fraction(info["avg_frame_rate"])
    if (
        rate != Fraction(info["r_frame_rate"])
        or rate <= FPS
        or float(info.get("start_time", 0)) != 0
    ):
        raise ValueError("Five-frame recovery requires zero-origin CFR above 25 fps")
    if (
        meta["version"] != 1
        or meta["source"] != key
        or meta["fps"] != FPS
        or (h, w) != (meta["height"], meta["width"])
        or digest(folder / "alpha.mkv") != meta["alpha_sha256"]
    ):
        raise ValueError("Unverified source analysis")
    count = meta["frames"]
    target = folder / name
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        path = stage / "delta.npy"
        output = np.lib.format.open_memmap(
            path, mode="w+", shape=(count, h, w), dtype=np.int8
        )
        pending = deque()

        def store():
            i, box, future = pending.popleft()
            output[i][box] = future.result()

        with (
            reader(source, gray=True, native=True) as native,
            reader(source, source=True, gray=True) as cfr,
            reader(folder / "alpha.mkv", gray=True) as matte,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            buffer = {}
            cursor = 0
            for i in range(count):
                k = center_index(i, rate)
                while cursor <= k + 2:
                    f = native()
                    if f is None:
                        break
                    buffer[cursor] = f[:, :, 0]
                    cursor += 1
                buffer = {idx: img for idx, img in buffer.items() if idx >= k - 2}
                check = cfr()
                if check is None or not np.array_equal(buffer.get(k), check[:, :, 0]):
                    raise ValueError(f"Capture and output grids disagree at {i}")
                mask = matte()[:, :, 0]
                output[i] = 0
                if len(buffer) != 5:
                    continue
                x, y, b, a = cv2.boundingRect(mask)
                box = np.s_[
                    max(0, y - 12) : min(h, y + a + 12),
                    max(0, x - 12) : min(w, x + b + 12),
                ]
                pending.append(
                    (
                        i,
                        box,
                        pool.submit(
                            process, [buffer[n][box] for n in range(k - 2, k + 3)]
                        ),
                    )
                )
                if len(pending) >= 2 * workers:
                    store()
                if i % 200 == 0:
                    print("frame", i, flush=True)
            while pending:
                store()
        output.flush()
        (stage / f"{name}.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    **({"method": "backprojection-v1"} if reconstruction else {}),
                    "source": key,
                    "rate": str(rate),
                    "frames": count,
                    "alpha_sha256": meta["alpha_sha256"],
                    "sha256": digest(path),
                }
            )
        )
        stage.rename(target)
    return target
