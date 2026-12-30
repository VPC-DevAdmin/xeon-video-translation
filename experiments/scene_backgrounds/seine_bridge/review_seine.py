"""Run in the local seine-bridge-01 folder with the existing E5 audio stems."""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
for module in ("london_lounge", "london_e5_source"):
    sys.path.insert(0, str(HERE.parent / module))

from deliver_lounge import FF, header, lum, packet, verify
from review_d import comparison
from sound_v17 import RATE, rms, terrace

NAMES = ["SeineA-English.mp4", "SeineB-English.mp4"]
LABELS = ["A   /   Seine at dusk, 85%", "B   /   Reference framing, 100%"]


def audio():
    folder = Path("../london-e5-05/v17")

    def stem(name):
        a, sr = sf.read(folder / (name + ".wav"), frames=15 * RATE)
        assert sr == RATE and a.shape == (15 * RATE, 2)
        return a

    # Remove the prior terrace bed including every pigeon cue.
    voice = stem("outdoor") - stem("ambience")
    clock = np.arange(750) / 25
    wind = np.column_stack(
        [clock, 0.53 + 0.19 * np.sin(clock * 0.93) + 0.13 * np.sin(clock * 1.47)]
    )
    bed = terrace(wind, departures=[])[: len(voice)]
    t = np.arange(len(bed)) / RATE
    # A subdued boat motor moves out to camera left, with a slow sound tail.
    phase = (
        2
        * np.pi
        * np.cumsum(61 - 1.1 * np.tanh((t - 2.5) / 4) + 0.16 * np.sin(t * 3.7))
        / RATE
    )
    engine = 0.39 * np.sin(phase) + 0.25 * np.sin(phase * 2) + 0.12 * np.sin(phase * 3)
    bed += (engine * np.exp(-(((t + 0.5) / 6.8) ** 2)))[:, None] * [0.98, 0.55]
    bed *= 10 ** (-39 / 20) / rms(bed)
    assert abs(voice + bed).max() < 0.99
    sf.write("river.wav", voice + bed, RATE, subtype="PCM_24")
    sp.run(
        FF + ["-i", "river.wav", "-c:a", "aac", "-b:a", "256k", "river.m4a"], check=True
    )


def deliver():
    a, b = [json.loads(Path(f"Seine{k}.scene.json").read_text()) for k in "AB"]
    assert a["profile"]["scale"] == 0.85
    assert b == dict(a, scene="SeineB", profile=dict(a["profile"], scale=1.0, x=0, y=0))
    assert a["windows"] == [{"start": 437, "end": 812, "edit_sha256": []}]
    for key, name in zip("AB", NAMES):
        src = f"Seine{key}.mp4"
        sp.run(
            FF
            + [
                "-i",
                src,
                "-i",
                "river.m4a",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c",
                "copy",
                "-metadata",
                "comment=Original English footage with a generated Paris-inspired background and layered motion",
                "-movflags",
                "+faststart",
                name,
            ],
            check=True,
        )
        verify(name)
        assert packet(name, "v") == packet(src, "v")
        assert packet(name, "a") == packet("river.m4a", "a")
        sp.run(
            FF
            + [
                "-i",
                name,
                "-vf",
                "select='eq(n,0)+eq(n,101)+eq(n,287)',scale=in_color_matrix=bt709:out_range=full",
                "-fps_mode",
                "vfr",
                f"Seine{key}-%d.png",
            ],
            check=True,
        )


def review():
    # Use the same camera compensation as the lounge. Mask off the presenter
    # envelope for both framings. Compare to fixed stone after the boat exits.
    patches = {
        "traffic": np.s_[267:305, 140:493],
        "water": np.s_[436:541, 30:455],
        "through_rail": np.s_[657:709, 216:255],
        "stone": np.s_[572:603, 5:436],
        "moored": np.s_[422:528, 1547:1704],
        "sky": np.s_[32:94, 1013:1300],
    }
    samples = {k: [] for k in patches}

    def observe(i, frames):
        for k, r in patches.items():
            samples[k].append(lum(frames[0][r]))

    comparison(NAMES, "Seine-AB", LABELS, observe)
    report = {}
    for k, a in samples.items():
        arr = np.asarray(a[168:])
        report[k] = {
            "mean_temporal_std": float(arr.std(0).mean()),
            "peak_mean_step": float(np.abs(np.diff(arr.mean(axis=(1, 2)))).max()),
        }
    print(report, flush=True)
    Path("motion.json").write_text(json.dumps(report, indent=2))
    proof = []
    for title, key in zip(
        ["Reference   /   Supplied clip", *LABELS],
        ["ref-1.png", "SeineA-1.png", "SeineB-1.png"],
    ):
        proof.append(
            np.vstack(
                [
                    header(640, title),
                    cv.resize(cv.imread(key), (640, 360), interpolation=cv.INTER_AREA),
                ]
            )
        )
    cv.imwrite("Seine-framing.png", np.hstack(proof))


if __name__ == "__main__":
    cv.setNumThreads(1)
    audio()
    deliver()
    review()
