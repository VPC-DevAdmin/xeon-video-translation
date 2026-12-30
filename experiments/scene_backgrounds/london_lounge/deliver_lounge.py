"""Run locally in london-lounge-01. Compare matched frames and validate deliveries."""

import json
import subprocess as sp
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "london_e5_v22"))
from inspect_clips import header, lum, reader
from publish import FF, packet, verify

E5 = Path("../london-e5-05")


def sound():
    # Preserve the checked early reflections and the original English timing.
    base, sr = sf.read(E5 / "v22/outdoor-23.wav")
    air, rate = sf.read(E5 / "v17/ambience.wav", frames=15 * 48000)
    assert base.shape == air.shape == (720000, 2) and sr == rate == 48000
    voice = base - air * 10 ** (3 / 20)
    rng = np.random.default_rng(1002)
    dry = rng.normal(size=air.shape)
    room = sosfilt(
        butter(2, [76, 775], fs=rate, btype="bandpass", output="sos"), dry, axis=0
    )
    room += 0.52 * room.mean(axis=1, keepdims=True)
    mix = voice + room * 10 ** (-48 / 20) / np.sqrt(np.mean(room**2))
    assert np.abs(mix).max() < 0.99
    sf.write("room.wav", mix, sr, subtype="PCM_24")
    sp.run(
        FF + ["-i", "room.wav", "-c:a", "aac", "-b:a", "256k", "room.m4a"], check=True
    )


def publish(key):
    out = key + "-English.mp4"
    sp.run(
        FF
        + [
            "-i",
            key + ".mp4",
            "-i",
            "room.m4a",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-metadata",
            "comment=Original English presenter in an AI-generated Tower Bridge lounge",
            out,
        ],
        check=True,
    )
    verify(out)
    assert packet(out, "v") == packet(key + ".mp4", "v") and packet(out, "a") == packet(
        "room.m4a", "a"
    )
    samples = []
    with ExitStack() as stack:
        stream = reader(stack, out)
        for i in range(360):
            f = np.frombuffer(stream.stdout.read(1920 * 1080 * 3), np.uint8).reshape(
                1080, 1920, 3
            )
            if i in [32, 101, 136, 185, 287, 350]:
                cv.imwrite(f"{key}-{i}.png", f)
            if i == 0:
                tpl = lum(f[354:408, 1255:1399])
            _, q, _, (x, y) = cv.minMaxLoc(
                cv.matchTemplate(lum(f[260:545, 1160:1490]), tpl, cv.TM_CCOEFF_NORMED)
            )
            assert q > 0.64
            x -= 95
            y -= 94

            def exposure(crop):
                a = crop.astype("f") / 255
                return lum(
                    np.where(a < 0.081, a / 4.5, ((a + 0.099) / 1.099) ** (1 / 0.45))
                ).mean()

            key_skin = exposure(f[y + 313 : y + 335, x + 1294 : x + 1350])
            sky = exposure(f[124:330, 174:741])
            samples.append(
                [
                    np.log2(key_skin / sky),
                    lum(f[168:236, 1100:1190]).mean(),
                    lum(f[710:870, 555:642]).copy().std(),
                ]
            )
        assert stream.wait() == 0
    a = np.array(samples)
    print(
        key,
        "forehead to sky EV",
        np.median(a[:, 0]),
        "wall max step",
        np.max(np.abs(np.diff(a[:, 1]))),
    )
    return a


def proof():
    def panel(prefix, name):
        f = cv.imread(str(prefix) + "-101.png")
        return np.vstack(
            [
                header(610, name),
                cv.resize(f, (610, 344), interpolation=cv.INTER_AREA),
                f[190:612, 1010:1620],
                cv.imread(str(prefix) + "-136.png")[768:1048, 1020:1630],
            ]
        )

    a = panel("Lounge", "A   /   Neutral")
    b = panel("LoungeB", "B   /   Warm bounce")
    cv.imwrite("looks.png", np.hstack([a, b]))
    cv.imwrite(
        "locations.png", np.hstack([panel(E5 / "v25/V25", "V25   /   Terrace"), b])
    )
    sp.run(
        FF
        + [
            "-i",
            "LoungeB-English.mp4",
            "-i",
            E5 / "v25/V25-English.mp4",
            "-filter_complex",
            "[1:v]scale=960:540[a];[0:v]scale=960:540[b];[a][b]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-map",
            "0:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "15",
            "-colorspace",
            "bt709",
            "-movflags",
            "+faststart",
            "terrace-lounge.mp4",
        ],
        check=True,
    )
    verify("terrace-lounge.mp4", (1920, 540))


if __name__ == "__main__":
    cv.setNumThreads(1)
    sound()
    for k in ["Lounge", "LoungeB"]:
        meta = json.loads(Path(k + ".scene.json").read_text())
        assert meta["profile"]["scale"] == 0.85 and meta.get("room_bounce", False) == (
            k == "LoungeB"
        )
        publish(k)
    proof()
