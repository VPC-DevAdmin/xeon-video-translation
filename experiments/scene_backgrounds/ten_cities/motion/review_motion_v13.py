"""Generate matched 24 fps reviews from the original V11C and Seine F exports."""

import json
import shutil
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from review import BASE, FF, REF, packet, same_clock
from review_motion_v11 import writer

HOME = Path("../v11-motion/V11C")
TRIALS = {
    "V13A": "Atmosphere",
    "V13B": "Moving lights",
    "V13C": "Water reflections",
    "V13D": "Floodlights",
    "V13Mix": "Combined",
}
TITLES = {"V11C": "Budapest baseline", "SeineF": "Seine F benchmark", **TRIALS}
MOVIES = {
    "V11C": HOME / "Budapest-English.mp4",
    "SeineF": BASE,
    **{k: Path(k) / "Budapest-English.mp4" for k in TRIALS},
}


def mux():
    ref = json.loads((HOME / "Budapest.scene.json").read_text())
    check = np.loadtxt(HOME / "interaction.csv", delimiter=",")
    for k in TRIALS:
        root = Path(k)
        job = json.loads((root / "Budapest.scene.json").read_text())
        for name in ("start", "analysis", "windows", "restoration", "detail"):
            assert job[name] == ref[name] == REF[name], name
        for name in ("profile", "depth_sha256"):
            assert job[name] == ref[name], name
        assert job["profile"]["scale"] == 1
        assert job["treatment"]["presenter_plate"] == ref["plate_sha256"]
        for name, value in ref["treatment"].items():
            if name != "name":
                assert job["treatment"][name] == value, name
        assert job["treatment"]["name"] == k
        assert np.allclose(
            np.loadtxt(root / "interaction.csv", delimiter=","), check, rtol=1e-5
        )
        sp.run(
            FF
            + [
                "-i",
                str(root / "Budapest.mp4"),
                "-i",
                str(BASE),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "-metadata",
                "comment=Original English with generated Budapest plate. Matched Seine F audio.",
                str(MOVIES[k]),
            ],
            check=True,
        )
    print("V11C lighting, sources and camera verified", flush=True)


def card(k, f, water=False):
    title = np.full((44, 640, 3), (37, 26, 16), np.uint8)
    text = k + "   /   " + TITLES[k] if k != "SeineF" else TITLES[k]
    color = (201, 229, 138) if k in TRIALS else (237, 228, 222)
    cv.putText(
        title, text, (14, 29), cv.FONT_HERSHEY_SIMPLEX, 0.68, color, 1, cv.LINE_AA
    )
    wide = cv.resize(f, (640, 360), interpolation=cv.INTER_AREA)
    # Matched subject, native image scale for the edited regions below.
    x = 0 if k == "SeineF" else 48
    a, b = (99, 188) if k == "SeineF" else (55, 294)
    if water:
        a = 330 if k == "SeineF" else 466
        x = 0
    return np.vstack(
        (
            title,
            wide,
            title[:8],
            f[a : a + 260, x : x + 640],
            title[:8],
            f[b : b + 400, 1280:],
        )
    )


def quantify(frames):
    # Report luma change at delivery size and after 4x4 area averaging.
    values = []
    baseline = cv.cvtColor(frames["V11C"], cv.COLOR_BGR2GRAY)
    for key in TRIALS:
        candidate = cv.cvtColor(frames[key], cv.COLOR_BGR2GRAY)
        raw = cv.absdiff(baseline, candidate)

        def small(v):
            return cv.resize(v, (480, 270), interpolation=cv.INTER_AREA)

        delta = cv.absdiff(small(candidate), small(baseline))
        values.append(
            [
                raw.mean(),
                (raw >= 10).mean(),
                (delta >= 10).mean(),
                delta[66:94, 18:121].mean(),
                delta[93:116, 323:388].mean(),
                # Sample the water through three openings below the top rail.
                np.mean([delta[163:172, j : j + 13].mean() for j in (48, 76, 103)]),
                np.mean([delta[162:172, j : j + 13].mean() for j in (370, 396, 420)]),
                delta[34:91, 408:463].mean(),
                raw[180:353, 856:991].mean(),
                raw[720:1000, 738:1150].mean(),
            ]
        )
    return values


def cut():
    caps = {k: cv.VideoCapture(str(f)) for k, f in MOVIES.items()}
    with ExitStack() as stack:
        videos = {
            k: stack.enter_context(writer(k + "-compare.mp4", 1080)) for k in TRIALS
        }
        videos["switch"] = stack.enter_context(writer("switch-compare.mp4", 1080))
        visibility = []
        try:
            for n in range(360):
                frames = {k: c.read()[1] for k, c in caps.items()}
                assert all(im.shape == (1080, 1920, 3) for im in frames.values())
                cards = {k: card(k, f) for k, f in frames.items()}
                for key in TRIALS:
                    cols = ("V11C", key, "SeineF")
                    grid = np.hstack(
                        [
                            card(k, frames[k], True) if key == "V13C" else cards[k]
                            for k in cols
                        ]
                    )
                    videos[key].stdin.write(grid.tobytes())
                    if n == 140:
                        assert cv.imwrite(key + "-compare.png", grid)
                k = "V13Mix" if (n // 36) % 2 else "V11C"
                view = frames[k].copy()
                cv.rectangle(view, (28, 984), (279, 1052), (37, 26, 16), -1)
                cv.putText(
                    view,
                    k,
                    (51, 1031),
                    cv.FONT_HERSHEY_SIMPLEX,
                    1.13,
                    (239, 242, 241),
                    2,
                    cv.LINE_AA,
                )
                videos["switch"].stdin.write(view.tobytes())
                if n in (0, 140, 300, 359):
                    wide = np.vstack(
                        [
                            np.hstack([cards[q][:404] for q in row])
                            for row in [
                                ("V11C", "V13Mix", "SeineF"),
                                ("V13A", "V13B", "V13C"),
                                ("V11C", "V13D", "V13Mix"),
                            ]
                        ]
                    )
                    assert cv.imwrite(f"all-{n}.png", wide)
                visibility.append(quantify(frames))
        finally:
            for proc in videos.values():
                proc.stdin.close()
            for cap in caps.values():
                cap.release()
        assert all(proc.wait() == 0 for proc in videos.values())

    summary = {}
    fields = (
        "luma_mae",
        "fraction_10",
        "block_fraction_10",
        "hill",
        "deck",
        "water_left",
        "water_right",
        "tower",
        "face",
        "hands",
    )
    for j, key in enumerate(TRIALS):
        summary[key] = dict(
            zip(fields, np.mean(visibility, axis=0)[j].round(6), strict=True)
        )
    Path("visibility.json").write_text(json.dumps(summary, indent=2))
    shutil.copyfile(Path(__file__).with_name("viewer_v13.html"), "index.html")


def verify():
    source = packet(BASE)
    for p in [*MOVIES.values(), *Path(".").glob("*-compare.mp4")]:
        assert same_clock(p) and packet(p) == source, p
        print("360 matched frames and English audio", p, flush=True)


if __name__ == "__main__":
    mux()
    cut()
    verify()
