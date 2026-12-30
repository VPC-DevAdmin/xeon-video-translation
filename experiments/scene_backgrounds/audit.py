"""Reproduce the December scene review locally. Requires NumPy and OpenCV.

The edge strips exclude the centered presenter in these specific exports.
Pixel deltas flag times to inspect. They cannot judge realism or anatomy.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_clip(path):
    stream = cv2.VideoCapture(str(path))
    frames, times = [], []
    try:
        while True:
            ok, frame = stream.read()
            if not ok:
                break
            times.append(stream.get(cv2.CAP_PROP_POS_MSEC))
            small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        if len(frames) < 2 or len(frames) != int(stream.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"Missing or incomplete video: {path}")
        if not np.allclose(np.diff(times), 40, atol=0.01):
            raise ValueError(f"Expected the original 25 fps timeline: {path}")
    finally:
        stream.release()
    return np.stack(frames)


def edges(frames):
    return np.concatenate((frames[:, :, :96], frames[:, :, -96:]), axis=2)


def summarize(frames, period=None):
    samples = edges(frames)[:, ::3, ::3].astype(np.float32)
    changes = np.abs(np.diff(samples, axis=0)).mean(axis=(1, 2))
    summary = {
        "frames": len(frames),
        "median_delta": float(np.median(changes)),
        "largest_deltas_by_second": {
            (int(i) + 1) / 25: float(changes[i]) for i in np.argsort(-changes)[:5]
        },
    }
    if period:
        summary["mean_error_by_lag_seconds"] = {
            lag / 25: float(np.abs(samples[lag:] - samples[:-lag]).mean())
            for lag in (period - 25, period, period + 25)
        }
    return summary


def river_features(frames):
    # Side regions containing the bridge and boats. Keep every third pixel.
    sides = edges(frames)[:, 25:140:3, ::3].reshape(len(frames), -1)
    # Approximate position of the right edge of the moving boat's roof light.
    lamp = {}
    for second in range(7, 17):
        cols = np.where(frames[25 * second, 80:94, :135] > 235)[1]
        lamp[second] = int(cols.max()) * 4 if cols.size else None
    return sides.astype(np.float32), lamp


def compare_rivers(reference, candidate):
    # Independent nearest neighbors, no time or ordering constraint.
    _, nearest = cv2.batchDistance(candidate, reference, cv2.CV_32F, normType=cv2.NORM_L2, K=1)
    ticks = np.arange(len(candidate))
    hypothesis = np.minimum(ticks, 225 + (ticks - 225) / 4)
    return {
        "matched_v12_second_by_v13_second": {
            int(i) / 25: int(nearest[i, 0]) / 25 for i in ticks[::25]
        },
        "max_error_frames_for_quarter_speed_after_9s": float(np.max(np.abs(nearest[:, 0] - hypothesis))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[2] / "artifacts/review/scene-dec10")
    folder = parser.parse_args().folder
    results, rivers = {}, []
    for name, period in [
        ("square3-long15", None), ("parth-square3-v10", 228), ("parth-square4-v11", 488),
        ("parth-river6-v12", None), ("parth-river6-v13", None),
    ]:
        frames = read_clip(folder / (name + ".mp4"))
        results[name] = summarize(frames, period)
        if "river6" in name:
            samples, lamp = river_features(frames)
            rivers.append(samples)
            results[name]["lamp_x_by_second"] = lamp
        del frames
    results["alignment"] = compare_rivers(*rivers)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
