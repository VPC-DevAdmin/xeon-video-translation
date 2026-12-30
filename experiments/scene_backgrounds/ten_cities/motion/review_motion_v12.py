"""Generate matched 24 fps reviews from the original V11C and Seine F exports."""

import json
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from review import BASE, FF, REF, packet, same_clock
from review_motion_v11 import writer

HOME = Path("../v11-motion/V11C")
TRIALS = {
    "V12A": "Light variation",
    "V12B": "Atmosphere",
    "V12C": "Traffic and reflections",
    "V12Mix": "All three",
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


def card(k, f, details):
    title = np.full((44, 640, 3), (37, 26, 16), np.uint8)
    text = k + "   /   " + TITLES[k] if k != "SeineF" else TITLES[k]
    color = (201, 229, 138) if k in TRIALS else (237, 228, 222)
    cv.putText(
        title, text, (14, 29), cv.FONT_HERSHEY_SIMPLEX, 0.68, color, 1, cv.LINE_AA
    )
    wide = cv.resize(f, (640, 360), interpolation=cv.INTER_AREA)
    if not details:
        return np.vstack((title, wide))
    # Matched subject, native image scale for the edited regions below.
    x = 0 if k == "SeineF" else 48
    a, b = (99, 188) if k == "SeineF" else (55, 294)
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


def cut():
    caps = {k: cv.VideoCapture(str(f)) for k, f in MOVIES.items()}
    with ExitStack() as stack:
        videos = {
            k: stack.enter_context(writer(k + "-compare.mp4", 1080)) for k in TRIALS
        }
        videos["all"] = stack.enter_context(writer("all-compare.mp4", 808))
        try:
            for n in range(360):
                frames = {k: c.read()[1] for k, c in caps.items()}
                assert all(im.shape == (1080, 1920, 3) for im in frames.values())
                cards = {k: card(k, f, True) for k, f in frames.items()}
                for key in TRIALS:
                    grid = np.hstack([cards["V11C"], cards[key], cards["SeineF"]])
                    videos[key].stdin.write(grid.tobytes())
                    if n == 140:
                        assert cv.imwrite(key + "-compare.png", grid)
                wide = np.vstack(
                    [
                        np.hstack([cards[k][:404] for k in row])
                        for row in [
                            ("V11C", "V12Mix", "SeineF"),
                            ("V12A", "V12B", "V12C"),
                        ]
                    ]
                )
                videos["all"].stdin.write(wide.tobytes())
                if n in (0, 140, 300, 359):
                    assert cv.imwrite(f"all-{n}.png", wide)
        finally:
            for proc in videos.values():
                proc.stdin.close()
            for cap in caps.values():
                cap.release()
        assert all(proc.wait() == 0 for proc in videos.values())


def verify():
    source = packet(BASE)
    for p in [*MOVIES.values(), *Path(".").glob("*-compare.mp4")]:
        assert same_clock(p) and packet(p) == source, p
        print("360 matched frames and English audio", p, flush=True)


if __name__ == "__main__":
    mux()
    cut()
    verify()
