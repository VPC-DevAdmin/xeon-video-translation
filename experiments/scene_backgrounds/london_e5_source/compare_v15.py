"""Matched original English tests. Run from the local v15 review folder."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from compare_english import REGIONS, audio, stats, strip, video_packets
from scene_render.finish import Profile
from v15 import CONTROLS, VARIANTS

REGIONS.update(eyes=(1245, 353, 1450, 425), strap=(1198, 565, 1270, 733))
PATCHES = {
    "knit": (1108, 663),
    "brick": (861, 338),
    "forehead": (1306, 310),
    "cheek": (1270, 420),
    "hair": (1310, 249),
    "strap": (1212, 633),
}


def verify(
    names,
    *,
    base=Path("../v14/V14C"),
    controls=CONTROLS,
    variants=VARIANTS,
    plate_hashes=None,
    alternate_audio=(),
):
    paths = [Path(str(base) + "-English.mp4")]
    original = json.loads(base.with_suffix(".scene.json").read_text())
    if original["profile"]["scale"] != 0.85 or original["windows"] != [
        {"start": 437, "end": 1187, "edit_sha256": []}
    ]:
        raise ValueError(f"Expected original English {base.name}")
    digest = original.get("detail", {}).get("sha256")
    for name in names:
        audit = json.loads(Path(name + ".scene.json").read_text())
        for k in (
            "analysis",
            "plate_sha256",
            "depth_sha256",
            "windows",
            "start",
            "plate_start",
        ):
            target = original[k]
            if k == "plate_sha256" and plate_hashes:
                target = plate_hashes.get(name, target)
            if audit[k] != target:
                raise ValueError(f"Mismatch {name} {k}")
        expected = {
            **original["profile"],
            **dict.fromkeys(controls, 0),
            **variants[name],
        }
        if Profile(**audit["profile"]) != Profile(**expected) or audit["scene"] != name:
            raise ValueError(f"Wrong profile {name}")
        if expected.get("reconstruction"):
            data = audit["reconstruction"]
            if (
                data["method"] != "backprojection-v1"
                or data["source"] != original["analysis"]["source"]
                or data["alpha_sha256"] != original["analysis"]["alpha_sha256"]
            ):
                raise ValueError("Reconstruction source changed")
        if expected["temporal_detail"]:
            current = audit["detail"]["sha256"]
            if digest and digest != current:
                raise ValueError("Temporal source changed")
            digest = current
        paths.append(Path(name + "-English.mp4"))
    hashes = [audio(p) for p in paths]
    timing = [video_packets(p) for p in paths]
    alternate = {h for n, h in zip(names, hashes[1:]) if n in alternate_audio}
    if alternate_audio and (len(alternate) != 1 or hashes[0] in alternate):
        raise ValueError("Expected one distinct replacement soundtrack")
    if any(
        h != hashes[0] for n, h in zip(names, hashes[1:]) if n not in alternate_audio
    ) or any(
        t["frames"] != 750
        or t["fps"] != 25
        or not t["uniform_pts"]
        or t["seconds"] != 30
        for t in timing
    ):
        raise ValueError("Frame grid or English track differs")
    labels = [base.name, *names]
    results = {
        "timing": dict(zip(labels, timing)),
        "audio": dict(zip(labels, hashes)) if alternate_audio else hashes[0],
        "detail": digest,
    }
    ref = cv.imread("../reference/London-E5-target.png")
    captures = [cv.VideoCapture(str(p)) for p in paths]
    rows = []
    changes = []
    prev = None
    contrasts = []
    for i in range(750):
        frames = [cap.read()[1] for cap in captures]
        if any(f is None or f.shape != (1080, 1920, 3) for f in frames):
            raise ValueError(f"Incomplete frame {i}")
        if i in (120, 250, 500, 668):
            rows.append(
                strip(
                    [(f"{k}   {i / 25:.2f} s", f) for k, f in zip(labels, frames)],
                    (928, 175, 455, 474),
                )
            )
        if i == 120:
            items = list(zip(labels, frames))
            target = ("AI reference", ref)
            results["frame_120"] = {k: stats(f) for k, f in items + [target]}
            for k, f in items:
                cv.imwrite(k + "-4.8s.png", f)
            for item in items[1:]:
                cols = [items[0], item, target]
                cv.imwrite(
                    item[0] + "-comparison.png",
                    np.vstack(
                        [strip(cols, width=710), strip(cols, (806, 181, 710, 760))]
                    ),
                )
            cv.imwrite("faces.png", strip(items + [target], (988, 187, 345, 310)))
            cv.imwrite(
                "preview.png",
                strip([items[0], items[-1], target], (832, 185, 656, 756), width=450),
            )
        patches = np.stack(
            [
                [
                    cv.cvtColor(f[y : y + 40, x : x + 64], cv.COLOR_BGR2GRAY)
                    for x, y in PATCHES.values()
                ]
                for f in frames
            ]
        ).astype(np.float32)
        contrasts.append(
            [
                [float((p - cv.GaussianBlur(p, (0, 0), 1)).std()) for p in group]
                for group in patches
            ]
        )
        if prev is not None:
            changes.append(abs(patches - prev).mean(axis=(2, 3)))
        prev = patches
    for cap in captures:
        cap.release()
    cv.imwrite("poses.png", np.vstack(rows))
    for j, roi in enumerate(PATCHES):
        movement = np.asarray(changes)[:, :, j]
        quiet = movement[:, 0] <= np.percentile(movement[:, 0], 25)
        detail = np.asarray(contrasts)[:, :, j]
        steps = abs(np.diff(detail, axis=0))
        results[roi] = {
            k: {
                "quiet_median": round(float(np.median(detail[1:, n][quiet])), 3),
                "quiet_step95": round(float(np.percentile(steps[quiet, n], 95)), 3),
                "change95": round(float(np.percentile(movement[:, n], 95)), 3),
                "largest_excess_frame": int(np.argmax(steps[:, n] - steps[:, 0])) + 1,
            }
            for n, k in enumerate(labels)
        }
    Path("verification.json").write_text(json.dumps(results, indent=2))
    for name in labels:
        print(name, results["knit"][name], results["forehead"][name])


if __name__ == "__main__":
    verify(list(VARIANTS))
