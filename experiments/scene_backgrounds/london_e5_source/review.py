"""Review the two 30-second deliveries and compare their native speaker crops."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from app.pipeline.delivery_review import video_packets


def review(folder, baseline):
    paths = [baseline, folder / "V13-English.mp4", folder / "V13-Gujarati.mp4"]
    labels = ["V11E", "Original speech", "Gujarati"]
    timing = [video_packets(p) for p in paths]
    if any(t["frames"] != 750 or t["fps"] != 25 for t in timing):
        raise ValueError("Expected synchronized 30-second London comparison")
    videos = [cv2.VideoCapture(str(p)) for p in paths]
    rows = []
    prev = None
    deltas = []
    differences = []
    for i in range(750):
        frames = [v.read()[1] for v in videos]
        if any(f is None or f.shape != (1080, 1920, 3) for f in frames):
            raise ValueError(f"Missing native frame {i}")
        if i in (120, 250, 500, 668):
            tiles = []
            for f, label in zip(frames, labels):
                crop = f[205:637, 1110:1542].copy()
                tile = cv2.copyMakeBorder(
                    crop, 38, 0, 0, 0, cv2.BORDER_CONSTANT, value=(29, 26, 24)
                )
                cv2.putText(
                    tile,
                    f"{label}   {i / 25:.2f} s",
                    (14, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.57,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA,
                )
                tiles.append(tile)
            rows.append(np.hstack(tiles))
        if i == 120:
            cv2.imwrite(str(folder / "V13-4.8s.png"), frames[2])
        diff = cv2.absdiff(frames[1], frames[2])
        differences.append(
            [
                diff[260:410, 1200:1450].mean(),
                diff[620:950, 1120:1580].mean(),
                diff[430:505, 1260:1400].mean(),
            ]
        )
        now = np.stack([f[424:506, 1250:1400].astype(np.float32) for f in frames[1:]])
        if prev is not None:
            deltas.append(np.abs(now - prev).mean((1, 2, 3)))
        prev = now
    for v in videos:
        v.release()
    cv2.imwrite(str(folder / "V13-comparison.png"), np.vstack(rows))
    d = np.array(deltas)
    result = {
        "timing": timing,
        "mean_absolute_code_difference": dict(
            zip(
                ["forehead_and_eyes", "torso", "mouth"],
                np.mean(differences, 0).tolist(),
            )
        ),
        "mouth_motion_english_gujarati": {
            "p95": np.percentile(d, 95, axis=0).tolist(),
            "at_10s": d[249].tolist(),
            "at_20s": d[499].tolist(),
        },
        "perceptual_quality_certified": False,
    }
    (folder / "verification.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    review(Path(sys.argv[1]), Path(sys.argv[2]))
