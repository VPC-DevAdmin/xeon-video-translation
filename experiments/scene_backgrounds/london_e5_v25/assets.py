"""Rebuild only the wing cue and the branch in the original E5 job directory."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "london_e5_source"), str(ROOT / "london_e5_v23")]
from sound_v17 import RATE, db, terrace


def audio():
    gusts = np.loadtxt("v17/gusts.csv", delimiter=",")
    n = 15 * RATE
    old = sf.read("v17/ambience.wav", frames=n)[0]
    base = sf.read("v22/outdoor-23.wav")[0]
    model = terrace(gusts)[:n]
    gain = np.sum(old * model) / np.sum(model**2)
    assert db(old - gain * model) < -110
    air = terrace(gusts, departures=[])[:n]
    cue = 185 / 24
    bed = terrace(gusts, departures=[(25 * cue, -0.32, 0.144, 0.92)])[:n]
    flutter = bed - air
    active = np.where(np.abs(flutter).max(1) > 1e-7)[0] / RATE
    assert cue <= active.min() < cue + 0.025 and active.max() < cue + 0.86
    target = bed * gain * 10 ** (8 / 20)
    # Preserve the exact V24Quiet voice and short reflections.
    mix = base - old * 10 ** (3 / 20) + target
    assert abs(mix).max() < 0.99 and -41 <= db(target) <= -37
    sf.write("v25/outdoor.wav", mix, RATE, subtype="PCM_24")
    stats = {
        "start": active.min(),
        "end": active.max(),
        "bed_dbfs": db(target),
        "control_dbfs": db(old) + 3,
        "peak_dbfs": 20 * np.log10(abs(mix).max()),
    }
    print(stats, flush=True)
    Path("v25/audio.json").write_text(json.dumps(stats, indent=2))


def branch():
    from environment import Empty, Weather, skyline, weather_v17

    cv.setNumThreads(2)
    scene = weather_v17.generate(Empty())
    next(scene)
    import wind as w

    env = Weather(w.e)
    env.sky_mask = skyline(env.clean)
    prev = np.load("v23/sheltered.npy")
    frames = []
    for n in range(375):
        # Same sky under both mattes. Save only their signed difference.
        def draw(amplitude, n=n):
            out = w.e.base.copy()
            phase = np.arccos(amplitude * np.cos(w.phase[n]))
            alpha = env.update(out, n / 25, phase, w.wind(n / 25))
            return out[:198, 100:452, ::-1].astype("int16"), alpha

        before, old = draw(0.33)
        assert np.array_equal(prev[n], old)
        after, new = draw(0.13)
        frames.append(np.dstack([after - before, new]))
    np.savez_compressed("v25/branch.npz", change=np.stack(frames))


if __name__ == "__main__":
    audio()
    branch()
