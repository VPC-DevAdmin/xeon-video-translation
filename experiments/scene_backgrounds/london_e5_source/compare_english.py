"""Verify London English renders and make matched comparisons at the reference size."""

import json
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from app.pipeline.delivery_review import video_packets

LABELS = ["V13", "V14A", "V14B", "V14C"]
PRECISION = (1672, 941)
# The photographic guide is a still of a different expression. Use fixed scene
# coordinates only for rough material measurements at the original 4.8s pose.
REGIONS = {
    "forehead": (1301, 313, 1383, 352),
    "knit": (1110, 638, 1205, 765),
    "brick": (870, 285, 951, 505),
    "ground": (760, 852, 940, 912),
    "bridge": (545, 210, 702, 490),
}


def stats(im):
    image = cv.resize(im, PRECISION, interpolation=cv.INTER_AREA)
    gray = image.astype(np.float32) @ np.array([0.0722, 0.7152, 0.2126], np.float32)
    high = gray - cv.GaussianBlur(gray, (0, 0), 1)
    out = {}
    for name, box in REGIONS.items():
        x, y, r, b = np.rint(
            np.array(box) * np.tile([1672 / 1920, 941 / 1080], 2)
        ).astype(int)
        crop = np.s_[y:b, x:r]
        out[name] = {
            "luma": round(float(gray[crop].mean()), 2),
            "fine_rms": round(float(high[crop].std()), 2),
        }
    return out


def strip(images, rect=None, width=None):
    result = []
    for title, frame in images:
        frame = cv.resize(frame, PRECISION, interpolation=cv.INTER_AREA)
        if rect is not None:
            x, y, w, h = rect
            frame = frame[y : y + h, x : x + w]
        if width:
            frame = cv.resize(
                frame,
                (width, round(width * frame.shape[0] / frame.shape[1])),
                interpolation=cv.INTER_AREA,
            )
        size = frame.shape[1]
        height = max(42, round(size * 0.059))
        tile = cv.copyMakeBorder(
            frame, height, 0, 0, 5, cv.BORDER_CONSTANT, value=(36, 29, 23)
        )
        cv.putText(
            tile,
            title,
            (16, round(0.66 * height)),
            cv.FONT_HERSHEY_SIMPLEX,
            height / 58,
            (245, 245, 245),
            max(1, round(height / 25)),
            cv.LINE_AA,
        )
        result.append(tile)
    return np.hstack(result)


def audio(path):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a",
            "-c",
            "copy",
            "-f",
            "hash",
            "-",
        ],
        text=True,
    ).strip()


def verify(folder):
    base = folder.parent / "v13/final"
    paths = [base / "V13-English.mp4"] + [
        folder / f"{name}-English.mp4" for name in LABELS[1:]
    ]
    manifest = json.loads((base / "control.scene.json").read_text())
    if manifest["profile"]["scale"] != 0.85 or manifest["windows"] != [
        {"start": 437, "end": 1187, "edit_sha256": []}
    ]:
        raise ValueError("Use the original English V13 London calibration")
    for name in LABELS[1:]:
        audit = json.loads((folder / f"{name}.scene.json").read_text())
        for key in (
            "analysis",
            "start",
            "windows",
            "plate_start",
            "plate_sha256",
            "depth_sha256",
        ):
            if audit[key] != manifest[key]:
                raise ValueError(f"{name} has different {key}")
        for key, value in manifest["profile"].items():
            if audit["profile"][key] != value:
                raise ValueError(f"V13 setting changed in {name} for {key}")
    hashes = [audio(path) for path in paths]
    timings = [video_packets(path) for path in paths]
    if len(set(hashes)) != 1 or any(
        t["frames"] != 750 or t["fps"] != 25 for t in timings
    ):
        raise ValueError("English audio or frame grid differs")
    ref = cv.imread(str(folder.parent / "reference/London-E5-target.png"))
    captures = [cv.VideoCapture(str(p)) for p in paths]
    rows = []
    prev = None
    changes = []
    weave = []
    results = {
        "audio": hashes[0],
        "timing": timings,
        "frame_120": {"Photo": stats(ref)},
    }
    for i in range(750):
        frames = [capture.read()[1] for capture in captures]
        if any(frame is None or frame.shape != (1080, 1920, 3) for frame in frames):
            raise ValueError(f"Incomplete frame {i}")
        if i in (120, 250, 500, 668):
            items = [
                (f"{label}   {i / 25:.2f} s", f) for label, f in zip(LABELS, frames)
            ]
            rows.append(strip(items, (928, 175, 455, 474)))
        if i == 120:
            items = [(label, frame) for label, frame in zip(LABELS, frames)]
            target = ("AI reference", ref)
            for label, frame in items:
                results["frame_120"][label] = stats(frame)
                cv.imwrite(str(folder / f"{label}-4.8s.png"), frame)
            for item in items[1:]:
                cols = [items[0], item, target]
                wide = strip(cols, width=710)
                torso = strip(cols, (806, 181, 710, 760))
                cv.imwrite(
                    str(folder / f"{item[0]}-comparison.png"), np.vstack((wide, torso))
                )
            all_items = items + [target]
            cv.imwrite(
                str(folder / "all.png"),
                strip(all_items, (833, 179, 656, 762), width=405),
            )
            cv.imwrite(
                str(folder / "scene.png"),
                strip([items[0], items[-1], target], width=700),
            )
        # Registered screen patches, deliberately no flow compensation.
        # Changes include genuine movement, sensor noise and codec differences.
        samples = np.stack(
            [
                np.concatenate(
                    [
                        cv.cvtColor(f[y : y + 80, x : x + 80], cv.COLOR_BGR2GRAY)[None]
                        for x, y in ((1108, 663), (861, 338), (660, 904))
                    ]
                )
                for f in frames
            ]
        ).astype(np.float32)
        # Use the quietest quarter of V13 frame pairs to separate texture gain
        # from changes caused by gestures. Record contrast and its variation.
        patch = samples[:, 0]
        weave.append([float((x - cv.GaussianBlur(x, (0, 0), 1)).std()) for x in patch])
        if prev is not None:
            changes.append(np.abs(samples - prev).mean((2, 3)))
        prev = samples
    for cap in captures:
        cap.release()
    cv.imwrite(str(folder / "poses.png"), np.vstack(rows))
    results["temporal_p95"] = {
        label: dict(zip(("knit", "brick", "ground"), row))
        for label, row in zip(
            LABELS, np.percentile(changes, 95, axis=0).astype(float).round(3).tolist()
        )
    }
    movement = np.asarray(changes)[:, 0, 0]
    quiet = movement <= np.percentile(movement, 25)
    detail = np.asarray(weave)
    steps = np.diff(detail, axis=0)
    results["quiet_knit"] = {
        label: {
            "median_contrast": round(float(np.median(detail[1:, i][quiet])), 3),
            "p95_contrast_step": round(
                float(np.percentile(np.abs(steps[quiet, i]), 95)), 3
            ),
        }
        for i, label in enumerate(LABELS)
    }
    print(results["quiet_knit"])
    (folder / "verification.json").write_text(json.dumps(results, indent=2))
    print(results["frame_120"])
    print(results["temporal_p95"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
