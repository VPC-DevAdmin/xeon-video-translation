"""Prepare single-presenter MediaPipe and DAViD inputs once per translated shot."""

import argparse
import itertools
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import aligned, media


def crop(masks, w, h):
    occupied = np.zeros(w, bool)
    for a in masks:
        occupied |= a.max(0) > 128
    cols = np.flatnonzero(occupied)
    if not cols.size:
        raise ValueError("Empty matte in selected range")
    return int(np.clip((cols[0] + cols[-1]) // 2 - h // 2, 0, w - h))


def hands(detections, width, fps):
    """Associate hands by distance and interpolate only short, bounded gaps."""
    points = np.full((len(detections), 2, 21, 2), np.nan, np.float32)
    centers = np.array([[0.25 * width, 0], [0.75 * width, 0]])
    for i, found in enumerate(detections):
        if not found:
            continue
        candidates = np.asarray(found)
        dist = np.linalg.norm(candidates.mean(1)[:, None] - centers, axis=-1)
        if len(found) == 1:
            slots = [dist[0].argmin()]
        else:
            slots = [0, 1] if dist.trace() <= dist[::-1].trace() else [1, 0]
        points[i, slots] = candidates
        centers[slots] = candidates.mean(1)
    conf = np.isfinite(points[:, :, 0, 0]).astype(np.float32)
    for slot in range(2):
        seen = np.flatnonzero(conf[:, slot])
        for left, right in itertools.pairwise(seen):
            if right - left > float(fps) * 0.4:
                continue
            for i in range(left + 1, right):
                fraction = (i - left) / (right - left)
                points[i, slot] = (1 - fraction) * points[
                    left, slot
                ] + fraction * points[right, slot]
                conf[i, slot] = 1 - min(i - left, right - i) / (0.4 * float(fps))
    return points, conf


def prepare(args):
    import mediapipe as mp
    import onnxruntime as ort
    from mediapipe.tasks.python import BaseOptions, vision

    info = media.probe(args.fg)
    w, h = media.dimensions(info)
    fps = media.rate(info)
    start, count = args.start, args.frames
    if w < h or start < 0 or count < 1 or fps <= 0:
        raise ValueError("Expected landscape CFR video and a positive frame count")
    alpha = aligned(args.alpha, info)
    with media.decode(args.alpha, alpha, start, count, alpha=True) as masks:
        x0 = crop(masks, w, h)
    if args.provider not in ort.get_available_providers():
        raise ValueError(f"Unavailable ONNX provider {args.provider}")
    session = ort.InferenceSession(
        str(args.models / "david/normal-model-vitl16_384.onnx"),
        providers=[args.provider],
    )
    model = session.get_inputs()[0]
    res = model.shape[2]
    normals = np.empty((count, res, res, 3), np.float16)

    def options(name):
        return BaseOptions(
            model_asset_path=str(args.models / "mediapipe" / f"{name}_landmarker.task")
        )

    face_options = vision.FaceLandmarkerOptions(
        base_options=options("face"), running_mode=vision.RunningMode.VIDEO, num_faces=1
    )
    hand_options = vision.HandLandmarkerOptions(
        base_options=options("hand"),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    def xy(landmarks):
        return np.array([(p.x * w, p.y * h) for p in landmarks], np.float32)

    faces, found = [], []
    warm = min(start, round(fps))
    with (
        vision.FaceLandmarker.create_from_options(face_options) as face,
        vision.HandLandmarker.create_from_options(hand_options) as hand,
        media.decode(args.fg, info, start - warm, count + warm) as frames,
    ):
        for index, bgr in enumerate(frames):
            i = index - warm
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            )
            timestamp = round(index * 1000 / fps)
            mesh = face.detect_for_video(image, timestamp).face_landmarks
            found.append(
                [
                    xy(points)
                    for points in hand.detect_for_video(image, timestamp).hand_landmarks
                ]
            )
            if i < 0:
                continue
            if not mesh:
                raise ValueError(f"Missing face at source frame {i + start}")
            faces.append(xy(mesh[0]))
            square = cv2.resize(
                bgr[:, x0 : x0 + h], (res, res), interpolation=cv2.INTER_AREA
            )
            data = square.transpose(2, 0, 1)[None].astype(np.float32) / 255
            n = session.run(None, {model.name: data})[0][0].transpose(1, 2, 0)
            normals[i] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    points, conf = hands(found, w, fps)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "geometry.npz"
        np.savez(
            path,
            start=start,
            width=w,
            fps=str(fps),
            size=h,
            x0=x0,
            n=normals,
            face=np.stack(faces),
            hand=points[warm:],
            hconf=conf[warm:],
        )
        path.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fg", "alpha", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz" or args.output.resolve() in (
        args.fg.resolve(),
        args.alpha.resolve(),
    ):
        parser.error("Choose a separate .npz output")
    prepare(args)


if __name__ == "__main__":
    main()
