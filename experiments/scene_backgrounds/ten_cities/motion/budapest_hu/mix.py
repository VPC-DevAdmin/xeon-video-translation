import json
import subprocess

import numpy as np
import soundfile as sf

rate = 24000
lines = json.load(open("lines.json"))
mix = np.zeros(round(48.72 * rate))
takes = [
    "fix-0-1",
    "hu-1-1",
    "hu-2-1",
    "hu-3-2",
    "fix-4-0",
    "last-5-0",
    "hu-6-2",
    "new-7-0",
]
for (lo, hi, text, _), name in zip(lines, takes):
    w, r = sf.read(name + ".wav")
    assert r == rate
    # Keep the selected utterances clear of a leading breath and trailing artifacts.
    if name == "fix-0-1":
        w = w[round(0.42 * r) :]
    if name == "fix-4-0":
        w = w[: round(3.935 * r)]
    if name == "hu-6-2":
        w = w[: round(6.80 * r)]
    hits = np.flatnonzero(abs(w) > 0.005)
    w = w[max(0, hits[0] - 960) : hits[-1] + 2400]
    ratio = len(w) / (rate * (hi - lo))
    print(name, round(ratio, 3))
    buf = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-i",
            "-",
            "-af",
            f"highpass=f=70,atempo={ratio:.5f}",
            "-f",
            "f32le",
            "-",
        ],
        input=w.astype("f").tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    a = np.frombuffer(buf, "f").astype(float)
    a *= 0.103 / np.sqrt(np.mean(a * a))
    a = np.tanh(a * 1.05) * 0.96
    a[:240] *= np.linspace(0, 1, 240)
    a[-480:] *= np.linspace(1, 0, 480)
    i = round(lo * rate)
    mix[i : i + len(a)] += a
sf.write("revised/hungarian.wav", mix, rate)
