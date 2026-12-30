"""Run from v15-motion with v14-motion next to it. Inspect decoded deliveries."""

import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from review import FF, camera, packet, same_clock
from review_motion_v11 import writer

OLD = Path("../v14-motion")
SOURCE = OLD / "Budapest-English.mp4"
OUTPUT = Path("Budapest-English.mp4")


def deliver(old=OLD, name="V15"):
    source = old / OUTPUT
    a, b = [
        json.loads((d / "Budapest.scene.json").read_text()) for d in (old, Path("."))
    ]
    for key in (
        "start",
        "profile",
        "analysis",
        "windows",
        "restoration",
        "detail",
        "depth_sha256",
    ):
        assert a[key] == b[key], key
    for key, value in a["treatment"].items():
        if key != "name":
            assert b["treatment"][key] == value, key
    assert b["profile"]["scale"] == 1 and b["treatment"]["name"] == name
    assert np.allclose(
        np.loadtxt(old / "interaction.csv", delimiter=","),
        np.loadtxt("interaction.csv", delimiter=","),
        rtol=1e-5,
    )
    sp.run(
        FF
        + [
            "-i",
            "Budapest.mp4",
            "-i",
            str(source),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map_metadata",
            "-1",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(OUTPUT),
        ],
        check=True,
    )


def label(s, w):
    a = np.full((44, w, 3), (36, 26, 16), np.uint8)
    cv.putText(
        a, s, (16, 29), cv.FONT_HERSHEY_SIMPLEX, 0.68, (235, 232, 218), 1, cv.LINE_AA
    )
    return a


def frame(f, n):
    z, dx, dy = camera(((2 * n + 1) * 25 // 48) / 25)
    return cv.warpAffine(
        f,
        np.float32(
            [[z, 0, 959.5 * (1 - z) + dx], [0, z, 539.5 * (1 - z) + dy + 430 * z]]
        ),
        (815, 200),
        flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP,
    )


def match(ref, f, x, y, w, h, dx):
    xx = x + round(dx) - 9
    res = cv.matchTemplate(
        f[y - 7 : y + h + 8, xx : xx + w + 19],
        ref[y : y + h, x : x + w],
        cv.TM_CCOEFF_NORMED,
    )
    j, i = np.unravel_index(res.argmax(), res.shape)

    def offset(r, k):
        if k == 0 or k == len(r) - 1:
            return 0
        p, q, s = r[k - 1 : k + 2]
        return 0.5 * (p - s) / (p + s - 2 * q)

    return [i + offset(res[j], i) + xx - x, j + offset(res[:, i], j) - 7, res[j, i]]


def track(frames):
    ref = frames[96]
    # Fixed locations on the cabin windows at 4 s. End each series
    # before Parth masks the template. Exclude the stern behind the post.
    zones = {
        "stern": (193, 112, 63, 27, 64, 348),
        "middle": (265, 111, 119, 30, 0, 238),
        "bow": (405, 111, 73, 29, 0, 144),
        "post": (43, 48, 60, 71, 0, 360),
    }
    result = {}
    for region, (x, y, w, h, start, end) in zones.items():
        t = np.arange(start, end) / 24
        speed = 0 if region == "post" else 29.51
        samples = np.array(
            [
                match(ref, f, x, y, w, h, speed * (time - 4))
                for time, f in zip(t, frames[start:end], strict=True)
            ]
        )
        horizontal, vertical, score = samples.T
        vertical -= np.polyval(np.polyfit(t, vertical, 1), t)
        result[region] = {
            "interval": [start, end],
            "min_correlation": float(score.min()),
            "drift_px_s": float(np.polyfit(t, horizontal, 1)[0]),
            "vertical_range_detrended": float(np.ptp(vertical)),
            "max_vertical_step": float(np.max(abs(np.diff(vertical)))),
            "advance_range": [
                float(np.diff(horizontal).min()),
                float(np.diff(horizontal).max()),
            ],
        }
    return result


def review(
    source=SOURCE, versions=("V14", "V15"), *, max_travel=0.85, report_only=False
):
    cv.setNumThreads(2)
    sources = [source, OUTPUT]
    captures = [cv.VideoCapture(str(path)) for path in sources]
    patches = [[], []]
    wide = f"{versions[0]}-vs-{versions[1]}.mp4"
    close = "Ferry-closeup.mp4"
    with writer(wide, 924) as compare, writer(close, 968) as detail:
        for n in range(360):
            panels, enlarged = [], []
            for j, cap in enumerate(captures):
                ok, f = cap.read()
                assert ok and f.shape == (1080, 1920, 3)
                patch = frame(f, n)
                patches[j].append(cv.cvtColor(patch, cv.COLOR_BGR2GRAY))
                caption = f"Budapest {versions[j]}     /     {n / 24:05.2f} s"
                full = cv.resize(f, (960, 540), interpolation=cv.INTER_AREA)
                # Same fixed crop on both deliveries. No stabilization in playback.
                crop = f[443:619, :768]
                zoom = cv.resize(crop, (1920, 440), interpolation=cv.INTER_CUBIC)
                enlarged.append(
                    np.vstack(
                        [
                            label(caption + "     /     2.5x    -    Real time", 1920),
                            zoom,
                        ]
                    )
                )
                native = cv.resize(
                    f[420:630, :672], (960, 300), interpolation=cv.INTER_CUBIC
                )
                panels.append(
                    np.vstack(
                        [
                            label(caption, 960),
                            full,
                            label("Ferry     /     1.43x", 960)[:40],
                            native,
                        ]
                    )
                )
            grid = np.hstack(panels)
            pair = np.vstack(enlarged)
            compare.stdin.write(grid.tobytes())
            detail.stdin.write(pair.tobytes())
            if n in (124, 165, 222, 320):
                cv.imwrite(f"compare-{n}.png", grid)
                cv.imwrite(f"ferry-{n}.png", pair)
        compare.stdin.close()
        detail.stdin.close()
    assert compare.returncode == detail.returncode == 0
    for cap in captures:
        assert not cap.read()[0]
        cap.release()
    audio = packet(source)
    for path in [*sources, wide, close]:
        assert same_clock(path) and packet(path) == audio, path
    results = {key: track(p) for key, p in zip(versions, patches, strict=True)}
    Path("tracking.json").write_text(json.dumps(results, indent=2))
    print(results)
    warnings = []
    for name, zones in results.items():
        for zone, res in zones.items():
            if res["min_correlation"] <= 0.93:
                warnings.append(f"{name} {zone} template match <= 0.93")
    for key, res in results[versions[1]].items():
        if res["vertical_range_detrended"] >= (0.85 if key == "post" else max_travel):
            warnings.append(f"{key} vertical travel")
        if abs(res["drift_px_s"] - results[versions[0]][key]["drift_px_s"]) >= 0.15:
            warnings.append(f"{key} mean speed")
        if key != "post" and (
            res["advance_range"][0] <= 0.85 or res["advance_range"][1] >= 1.6
        ):
            warnings.append(f"{key} instantaneous speed")
    if report_only:
        Path("tracking-alerts.json").write_text(json.dumps(warnings, indent=2))
        print("Tracking alerts", warnings, flush=True)
    else:
        assert not warnings, warnings


if __name__ == "__main__":
    deliver()
    review()
