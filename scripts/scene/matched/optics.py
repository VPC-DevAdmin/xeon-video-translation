"""Match a fixed generated plate to presenter framing and vary focus with depth."""

import subprocess

import cv2
import numpy as np

from .depth_map import digest


def framing(size, horizon, target, max_top, anchor):
    """Solve (horizon - top) * height/(height - top) = target.

    All rows are in delivery pixels. Keep the original bottom and enough headroom
    above the landmark. Zoom around an x anchor to keep it beside the speaker.
    """
    _, h = size
    if not (
        0 <= target < h and 0 <= horizon < h and 0 <= max_top < h and 0 <= anchor <= 1
    ):
        raise ValueError("Bad camera framing")
    top = round(min(max_top, max(0, h * (horizon - target) / (h - target))))
    if top >= h:
        raise ValueError("Empty camera crop")
    zoom = h / (h - top)
    return top, zoom, (horizon - top) * zoom


def focus(plate, near, far_sigma):
    """Blend a Gaussian scale space in linear light using relative inverse depth."""
    if not 0 < far_sigma <= 30:
        raise ValueError("Expected positive far defocus up to 30")
    # Focus lies in front of all background objects. Near objects still receive
    # a small amount of blur. Blur radii are relative, not metrical lens data.
    near = cv2.GaussianBlur(near, (0, 0), 2.0).clip(0, 1)
    linear = (plate.astype(np.float32) / 255) ** 2.2
    result = np.zeros_like(linear)
    for i in range(5):
        weight = np.maximum(0, 1 - np.abs(4 * near - i))
        sigma = far_sigma * (1 - 0.18 * i)
        # At discontinuities prevent unrelated depths bleeding into each layer.
        support = np.maximum(0, 1 - np.abs(4 * near - i) / 1.6)
        den = cv2.GaussianBlur(support, (0, 0), sigma)
        num = cv2.GaussianBlur(linear * support[..., None], (0, 0), sigma)
        result += num * (weight / np.maximum(den, 1e-6))[..., None]
    return np.rint(255 * result.clip(0, 1) ** (1 / 2.2)).astype(np.uint8)


def prepare(paths, scene, size, sigma, *, focus_only=False):
    src, cache = paths
    if digest(src) != scene["source_sha256"]:
        raise ValueError("Camera input differs from sharp source")
    with np.load(cache, allow_pickle=False) as data:
        if data["source_sha256"].item() != scene["source_sha256"]:
            raise ValueError("Depth belongs to another source")
        near = data["near"].astype(np.float32)
    if (
        near.ndim != 2
        or not near.size
        or not np.isfinite(near).all()
        or near.min() < 0
        or near.max() > 1
    ):
        raise ValueError("Bad nearness map")
    frame = cv2.imread(str(src))
    w, h = size
    if (
        frame is None
        or frame.shape[1] * h != frame.shape[0] * w
        or abs(near.shape[1] / near.shape[0] - w / h) > 0.05
    ):
        raise ValueError("Expected an aligned sharp image and depth map")
    cfg = scene.get("framing")
    if not cfg:
        raise ValueError("Missing framing settings for depth-aware plate")
    if focus_only:
        # Reuse the baseline rasterization up to (but excluding) the uniform blur.
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(src),
                "-vf",
                f"scale={w}:{h}:flags=lanczos,format=gbrp,format=bgr24",
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        plate = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        near = cv2.resize(near, size, interpolation=cv2.INTER_LINEAR)
        return focus(plate, near, sigma), {
            "top": 0,
            "zoom": 1.0,
            "horizon": cfg["horizon"],
            "target": cfg["horizon"],
        }
    top, zoom, actual = framing(size, **cfg)
    anchor = cfg["anchor"] * w
    scale = zoom * w / frame.shape[1]
    matrix = np.float32([[scale, 0, anchor * (1 - zoom)], [0, scale, -top * zoom]])
    plate = cv2.warpAffine(
        frame, matrix, size, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
    )
    near = cv2.resize(near, frame.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    near = cv2.warpAffine(near, matrix, size, borderMode=cv2.BORDER_REPLICATE)
    return focus(plate, near, sigma), {
        "top": top,
        "zoom": zoom,
        "horizon": actual,
        "target": cfg["target"],
    }
