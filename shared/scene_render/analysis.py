"""Optional adapters for preinstalled BEN3 and DAViD. No implicit weight downloads."""

import subprocess

import numpy as np

from .media import FPS, probe, reader, size


def matte(source, checkpoint, out, device):
    from ben3 import BEN3
    from PIL import Image

    model = BEN3(str(checkpoint), device=device)
    h, w = size(probe(source))
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        f"{w}x{h}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "ffv1",
        str(out),
    ]
    with (
        reader(source, source=True) as frames,
        subprocess.Popen(command, stdin=subprocess.PIPE) as process,
    ):
        while True:
            batch = []
            for _ in range(8):
                rgb = frames()
                if rgb is None:
                    break
                batch.append(Image.fromarray(rgb))
            if not batch:
                break
            _, masks = model.inference(batch)
            if len(masks) != len(batch):
                raise ValueError("Incomplete BEN3 matte batch")
            for mask in masks:
                if mask.size != (w, h):
                    raise ValueError("BEN3 matte is not native resolution")
                process.stdin.write(mask.convert("L").tobytes())
    if process.returncode:
        raise RuntimeError("Lossless alpha encoding failed")


def geometry(source, alpha, model, out, provider):
    """Use a fixed square crop so person movement does not change the lighting basis."""
    import cv2
    import onnxruntime as ort

    if provider not in ort.get_available_providers():
        raise ValueError(f"Unavailable ONNX Runtime provider {provider}")
    if provider == "CUDAExecutionProvider" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    session = ort.InferenceSession(str(model), providers=[provider])
    if session.get_providers()[0] != provider:
        raise RuntimeError("Surface model did not load on the requested provider")
    inp = session.get_inputs()[0]
    h, w = size(probe(source))
    if w < h:
        raise ValueError("DAViD adapter requires a landscape recording")
    occupied = np.zeros(w, dtype=bool)
    count = 0
    with reader(alpha, gray=True) as masks:
        while (mask := masks()) is not None:
            occupied |= mask[:, :, 0].max(0) > 128
            count += 1
    columns = np.flatnonzero(occupied)
    if not len(columns) or columns[-1] - columns[0] >= h:
        raise ValueError("Presenter does not fit one stable surface crop")
    x = int(np.clip((columns[0] + columns[-1] - h) // 2, 0, w - h))
    # This DAViD export expects BGR inputs and returns XYZ normals.
    normals = np.empty((count, 128, 128, 3), np.float16)
    with reader(source, source=True) as frames:
        for i in range(count):
            rgb = frames()
            if rgb is None:
                raise ValueError("Matte outlasts source")
            crop = cv2.resize(
                rgb[:, x : x + h, ::-1],
                tuple(inp.shape[2:][::-1]),
                interpolation=cv2.INTER_AREA,
            )
            batch = crop.transpose(2, 0, 1)[None].astype(np.float32) / 255
            field = session.run(None, {inp.name: batch})[0][0].transpose(1, 2, 0)
            n = cv2.resize(field, (128, 128), interpolation=cv2.INTER_AREA)
            normals[i] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
        if frames() is not None:
            raise ValueError("Matte shorter than source")
    np.savez(out, n=normals, x0=x, size=h, start=0)
