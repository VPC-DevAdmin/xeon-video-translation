"""Mix the completed tram field effect over Wan 03 English, keeping speech unity."""

import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from review_buda_evening import FF, REF, audit
from review_line2 import run

RATE = 48000


def pcm(file):
    return np.frombuffer(
        run(*FF, "-i", file, "-ac", 2, "-ar", RATE, "-f", "f32le", "-"), "<f4"
    ).reshape(-1, 2)


def rms(x):
    return np.sqrt(np.mean(x**2))


def db(x):
    return float(20 * np.log10(max(1e-9, rms(x))))


def main():
    src = pcm(REF)[: 15 * RATE]
    raw = pcm(next(Path(".").glob("music-5.5s-*.wav"))).mean(1)
    assert len(raw) == 264000
    # Keep the impacts forward. Bring the rolling section to the start,
    # crossfade into the quieter distant portion for the receding sound.
    filtered = signal.sosfilt(
        signal.butter(2, [48, 8200], btype="bandpass", fs=RATE, output="sos"), raw
    )
    mid = signal.sosfilt(
        signal.butter(1, [950, 4000], btype="bandpass", fs=RATE, output="sos"), filtered
    )
    x = filtered - 0.44 * mid
    level = gaussian_filter1d(np.mean(x.reshape(-1, 480) ** 2, axis=1), 12)
    x /= np.sqrt(
        np.interp(np.arange(len(x)) / 480, np.arange(len(level)) + 0.5, level) + 2e-7
    )
    t = np.arange(len(raw)) / RATE
    a = np.roll(x, -int(2.08 * RATE))
    b = np.roll(x, int(2.71 * RATE))
    fade = np.clip((t - 2.81) / 0.47, 0, 1) * np.pi / 2
    effect = a * np.cos(fade) + b * np.sin(fade)
    pan = np.interp(t, [0, 1.1, 2.05, 3.13, 5.5], [-0.12, -0.06, 0, 0.36, 0.41])
    level = np.interp(
        t,
        [0, 0.48, 1, 1.72, 2.38, 3.13, 4.07, 4.85, 5.35],
        [0, 1.5, 0.3, -0.7, -2, -5, -12, -22, -70],
    )
    effect *= 10 ** (level / 20) * np.clip(t / 0.009, 0, 1)
    fx = effect[:, None] * np.sqrt(np.stack([1 - pan, 1 + pan], axis=1))
    active = src.reshape(-1, 4800, 2)
    speech = active[np.std(active, axis=(1, 2)) > 0.045]
    fx *= rms(speech) * 10 ** (-18 / 20) / rms(fx[:RATE])
    mix = src.copy()
    mix[: len(fx)] += fx
    assert abs(mix).max() < 0.99
    mix.astype("<f4").tofile("mix.f32")
    run(
        *FF,
        "-f",
        "f32le",
        "-ar",
        RATE,
        "-ac",
        2,
        "-i",
        "mix.f32",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "pass.m4a",
    )
    Path("mix.f32").unlink()
    target = "Budapest-05A-English.mp4"
    run(
        *FF,
        "-i",
        REF,
        "-i",
        "pass.m4a",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c",
        "copy",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        target,
    )
    assert audit(target) != audit(REF)
    report = {
        "active_db": db(speech),
        "effect_half_sec_db": [db(s) for s in np.split(fx, 11)],
        "peak": float(abs(pcm(target)).max()),
    }
    print(report)
    Path("sound.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
