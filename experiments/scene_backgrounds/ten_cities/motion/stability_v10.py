"""Audit decoded frames. Report measurements, not a synthetic realism score."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review import camera
from review_motion_v10 import CLIPS, CONTROL


def run():
    streams = [
        cv.VideoCapture(str(p))
        for p in [*CLIPS.values(), CONTROL / "Budapest-English.mp4"]
    ]
    rows = []
    static = []
    previous = []
    for n in range(360):
        images = []
        for cap in streams:
            ok, im = cap.read()
            assert ok, n
            images.append(im)
        z, dx, dy = camera(((2 * n + 1) * 25 // 48) / 25)
        m = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
        m[:, 2] += [dx, dy]
        gray = [cv.cvtColor(a, cv.COLOR_BGR2GRAY) for a in images]
        current = [
            im[690:1060, 600 + shift : 1270 + shift]
            for im, shift in zip(gray, [0, 0, 10, 0], strict=True)
        ]
        hand = [
            cv.absdiff(a, b).mean()
            for a, b in zip(current, previous or current, strict=True)
        ]
        previous = current
        delta = cv.GaussianBlur(
            images[1][80:865, 750:1500].astype("f") - images[3][80:865, 750:1500],
            (0, 0),
            3,
        )
        chroma = delta[..., 0] - delta[..., 2]
        lum = delta @ np.float32([0.114, 0.587, 0.299])
        rows.append(
            [
                *hand,
                np.percentile(lum[494:559, 510:673], 3),
                np.percentile(lum[644:745, 570:698], 3),
                np.percentile(chroma[:106, 123:348], 90),
                np.percentile(chroma[275:420, 280:492], 90),
                np.mean(np.abs(lum[114:247, 100:228])),
            ]
        )
        positions = []
        for j, (x, y) in enumerate([(46, 711), (1690, 727), (102, 50)]):
            crop = m.copy()
            crop[:, 2] += m[:, :2] @ [x, y]
            patch = cv.warpAffine(
                gray[1], crop, (220, 224), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP
            )
            patch = cv.GaussianBlur(patch, (5, 5), 1.2)
            if not n:
                corners = cv.goodFeaturesToTrack(patch, 25, 0.08, 12)
                assert len(corners) > 2
                static.append((patch, corners))
            ref, pts = static[j]
            new, ok, _ = cv.calcOpticalFlowPyrLK(
                ref, patch, pts, None, winSize=(31, 31), maxLevel=1
            )
            positions.append(np.median((new - pts)[ok[:, 0] > 0, 0], axis=0))
        rows[-1].extend(np.ravel(positions))
    for cap in streams:
        cap.release()
    a = np.asarray(rows)
    assert np.isfinite(a).all()
    result = {
        "frames": len(rows),
        "gesture_change_correlation_vs_lit": np.corrcoef(a[1:, :4].T)[1]
        .round(5)
        .tolist(),
        "order": ["V9b", "E2MixLight", "SeineF", "E2Mix"],
        "peak_gesture_frames": (a[1:, :4].argmax(0) + 1).tolist(),
    }
    for j, key in enumerate(
        [
            "upper_rail_p03",
            "lower_rail_p03",
            "hair_blue_minus_red_p90",
            "shoulder_blue_minus_red_p90",
            "face_luma_MAE",
        ]
    ):
        result[key] = np.percentile(a[:, 4 + j], [5, 50, 95]).round(3).tolist()
    for j, key in enumerate(["left_post", "right_foot", "castle"]):
        movement = np.linalg.norm(a[:, 9 + j * 2 : 11 + j * 2], axis=1)
        result[key + "_residual_px"] = (
            np.percentile(movement, [50, 95, 100]).round(3).tolist()
        )
    print(result)
    Path("stability.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
