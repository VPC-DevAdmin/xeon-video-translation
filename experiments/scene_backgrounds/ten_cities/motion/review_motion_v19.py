"""Run from v19-motion. One named test per subfolder and V18 next door."""

import json
import sys
from contextlib import chdir
from pathlib import Path

import cv2 as cv
import numpy as np

from review import packet, same_clock
from review_motion_v11 import writer
from review_motion_v15 import OUTPUT, deliver, frame, label, review
from review_motion_v16 import inspect
from review_motion_v17 import river
from review_motion_v18 import follow, transitions

ROOT = Path.cwd()
OLD = (ROOT / "../v18-motion").resolve()
TITLES = {
    "V18": "Baseline",
    "V19A": "Bow wave",
    "V19B": "Persistent wake",
    "V19C": "River and shore lights",
    "V19D": "Hull contact",
    "V19Mix": "Combined",
}


def compare(name):
    assert name in TITLES and name != "V18"
    with chdir(ROOT / name):
        deliver(OLD, name)
        source = OLD / OUTPUT
        review(source, ("V18", name), max_travel=2.4, report_only=True)
        if name == "V19Mix":
            follow((("V18", source), (name, OUTPUT)))
        data, aligned = inspect(OUTPUT)
        data["motion_compensated_step"] = transitions(OUTPUT)
        data["waterline_quarter_second_median_change"] = river(OUTPUT)
        Path("waterline.json").write_text(json.dumps(data, indent=2))
        cv.imwrite("aligned.png", aligned)
        print(name, "reviewed", flush=True)


def measure(values):
    # Follow the same water patches as the Ferry2/Ferry4 review. The
    # minimum channel distinguishes neutral foam from warm shore lights.
    report = {}
    for zone, frames in values.items():
        a = np.stack(frames).astype("f")
        report[zone] = {
            "neutral_p90": float(np.percentile(a, 90)),
            "median_change_250ms": float(np.median(abs(a[6:] - a[:-6]))),
            "mean_image_variance_over_total": float(a.mean(0).var() / a.var()),
        }
    return report


def grid():
    names = list(TITLES)
    paths = [OLD / OUTPUT] + [ROOT / k / OUTPUT for k in names[1:]]
    caps = [cv.VideoCapture(str(path)) for path in paths]
    measures = {key: {"bow": [], "stern": []} for key in names}
    output = "Ferry-all.mp4"
    with writer(output, 792) as movie:
        for n in range(360):
            panels = []
            for key, cap in zip(names, caps, strict=True):
                ok, im = cap.read()
                assert ok
                t = n / 24
                if 1.5 <= t < 5 or 8 <= t < 14:
                    if t < 5:
                        zone, center, width = "bow", 377 + 29.55 * t, 68
                    else:
                        zone, center, width = "stern", 43 + 29.55 * t - 58, 100
                    strip = cv.getRectSubPix(frame(im, n), (width, 13), (center, 149))
                    measures[key][zone].append(strip.min(2))
                crop = cv.resize(
                    im[443:619, :768], (960, 220), interpolation=cv.INTER_CUBIC
                )
                panels.append(
                    np.vstack(
                        (
                            label(
                                f"{key}    /    {TITLES[key]}    /    {t:05.2f} s", 960
                            ),
                            crop,
                        )
                    )
                )
            result = np.vstack([np.hstack(panels[i : i + 2]) for i in range(0, 6, 2)])
            movie.stdin.write(result.tobytes())
            if n in (60, 124, 224, 284):
                cv.imwrite(f"all-{n}.png", result)
        movie.stdin.close()
        assert movie.wait() == 0
    for cap in caps:
        assert not cap.read()[0]
        cap.release()
    assert same_clock(output) and packet(output) == packet(paths[0])
    report = {k: measure(v) for k, v in measures.items()}
    Path("metrics.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    cv.setNumThreads(2)
    if sys.argv[1:] == ["grid"]:
        grid()
    else:
        for name in sys.argv[1:] or list(TITLES)[1:]:
            compare(name)
        if not sys.argv[1:]:
            grid()
