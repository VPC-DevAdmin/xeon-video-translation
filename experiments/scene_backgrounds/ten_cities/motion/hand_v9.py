"""Compare the final hands with V8Mix on identical skin and badge samples."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review import camera


def evaluate():
    masks = np.load("../v8/mix/focus.npz")["maps"][:, 0].astype("f")
    sources = [
        cv.VideoCapture(str(Path(folder) / "Budapest-English.mp4"))
        for folder in ("../v8/mix", ".")
    ]
    rows = []
    last = []
    for n in range(360):
        j = ((2 * n + 1) * 25) // 48
        z, dx, dy = camera(j / 25)
        m = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
        m[:, 2] += [dx, dy] + m[:, :2] @ np.array([540, 592])
        mask = cv.resize(masks[j], (1040, 520))[32:, 150:934] > 0.73
        crop = []
        values = []
        for i, c in enumerate(sources):
            ok, bgr = c.read()
            assert ok
            gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
            roi = cv.warpAffine(
                gray, m, (784, 488), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP
            ).astype("f")
            crop.append(roi)
            high = roi - cv.GaussianBlur(roi, (0, 0), 1.35)
            values.extend(
                [
                    np.sqrt(np.mean(high[mask] ** 2)),
                    np.sqrt(np.mean(high[230:300, 365:435] ** 2)),
                    np.abs(roi - last[i]).mean() if last else 0.0,
                ]
            )
        rows.append(values)
        last = crop
    data = np.array(rows)
    assert np.isfinite(data).all()
    stats = {
        "order": ["V8Mix", "V9"],
        "gesture_frame_change_correlation": float(
            np.corrcoef(data[1:, 2], data[1:, 5])[0, 1]
        ),
    }
    for name, begin, end in [
        ("clasped", 0, 24),
        ("small_gesture", 132, 149),
        ("open", 296, 306),
        ("return", 314, 333),
    ]:
        stats[name] = np.median(data[begin:end, [0, 3]], axis=0).round(3).tolist()
    stats["badge_open"] = np.median(data[296:306, [1, 4]], axis=0).round(3).tolist()
    Path("hand-review.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    evaluate()
