"""Compare locked presenter patches, registered iron, lights and hill contrast."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review import camera
from review_motion_v13 import MOVIES, TRIALS
from stability_v11 import POSTS


def evaluate(key):
    cap = cv.VideoCapture(str(MOVIES[key]))
    rows = []
    markers = {}
    lastface = lasthand = None
    hot_track, deck_track = [], []
    for n in range(360):
        ok, f = cap.read()
        assert ok, n
        im = cv.cvtColor(f, cv.COLOR_BGR2GRAY)
        z, dx, dy = camera(((2 * n + 1) * 25 // 48) / 25)
        m = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
        m[:, 2] += [dx, dy]

        def roi(x, y, w, h, m=m, im=im):
            q = m.copy()
            q[:, 2] += m[:, :2] @ [x, y]
            return cv.warpAffine(
                im,
                q,
                (w, h),
                flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_REPLICATE,
            )

        data = []
        for j, box in enumerate(POSTS.get(key, POSTS["V11C"])):
            a = cv.GaussianBlur(roi(*box), (5, 5), 1.2)
            if n == 0:
                markers[j] = a, cv.goodFeaturesToTrack(a, 36, 0.06, 8)
            ref, pts = markers[j]
            dest, good, _ = cv.calcOpticalFlowPyrLK(
                ref, a, pts, None, winSize=(25, 25), maxLevel=1
            )
            data.append(
                np.linalg.norm(np.median((dest - pts)[good[:, 0] > 0, 0], axis=0))
            )
        paris = key == "SeineF"
        if paris:
            data.append(0)
        x = 10 if paris else 0
        face = im[177:353, 856 + x : 991 + x].copy()
        hand = im[696:1000, 680 + x : 1192 + x].copy()
        if n:
            data.extend(
                [cv.absdiff(face, lastface).mean(), cv.absdiff(hand, lasthand).mean()]
            )
        else:
            data.extend([0, 0])
        lastface, lasthand = face, hand
        if not paris:
            hill = roi(70, 265, 415, 112).astype("f")
            residual = hill - cv.GaussianBlur(hill, (0, 0), 16)
            data.extend([hill.mean(), np.std(residual)])
        else:
            data.extend([0, 0])
        hot = roi(22, 187, 592, 78) if paris else roi(126, 153, 410, 96)
        deck = roi(47, 255, 512, 44) if paris else roi(1290, 371, 261, 90)
        data.extend([hot.mean(), deck.mean()])
        rows.append(data)
        hot_track.append(hot[::3, ::3])
        deck_track.append(deck[::3, ::3])
    assert not cap.read()[0]
    cap.release()
    a = np.array(rows)
    result = {
        "max_post_px": a[:, :2].max(),
        "peak_hand": int(a[:, 4].argmax()),
        "largest_lamp_zone_mean_step": np.max(np.abs(np.diff(a[:, 7]))),
    }
    if not paris:
        result.update(
            max_ornament_px=a[:, 2].max(),
            hill_mean=a[:, 5].mean(),
            hill_local_contrast=a[:, 6].mean(),
        )
    for name, samples in (("lamp", hot_track), ("deck", deck_track)):
        blocks = np.array(samples).reshape(36, 10, -1).mean(axis=1)
        if name == "lamp":
            result["bright_sd"] = np.median(
                blocks.std(axis=0)[blocks.mean(axis=0) > 175]
            )
        else:
            result["deck_p95_sd"] = np.percentile(blocks.std(axis=0), 95)
            result["deck_max_step_frame"] = int(np.argmax(abs(np.diff(a[:, 8])))) + 1
    return result, a


if __name__ == "__main__":
    cv.setNumThreads(2)
    report = {}
    for k in ("V11C", "SeineF", *TRIALS):
        r, a = evaluate(k)
        if k == "V11C":
            ref = a
        for idx, part in ((3, "face"), (4, "hands")):
            r[part + "_correlation"] = np.corrcoef(a[1:, idx], ref[1:, idx])[0, 1]
        report[k] = {m: round(float(v), 6) for m, v in r.items()}
        print(k, report[k], flush=True)
    Path("stability.json").write_text(
        json.dumps(
            {
                "frames": 360,
                "timing": "24 fps, 10-frame blocks for time SD. Light and deck regions differ by scene. Post estimates are median feature displacements after camera compensation.",
                "clips": report,
            },
            indent=2,
        )
    )
