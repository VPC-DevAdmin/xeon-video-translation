"""Finish the Hungarian dub with the project's single departing tram and ambient bed."""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "london_e5_source"))
from sound_v17 import rms, terrace  # noqa: E402

RATE = 48000


def tram(src):
    raw, rate = sf.read(
        next(Path("../wan-b-05").glob("music-5.5s-*.wav")), always_2d=True
    )
    assert rate == RATE
    raw = raw.mean(1)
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
    active = src[: 15 * RATE].reshape(-1, 4800, 2)
    speech = active[np.std(active, axis=(1, 2)) > 0.045]
    fx *= rms(speech) * 10 ** (-18 / 20) / rms(fx[:RATE])
    mix = src.copy()
    mix[: len(fx)] += fx
    return mix


def stamp(t):
    s, ms = divmod(round(1000 * t), 1000)
    return f"00:00:{s:02d},{ms:03d}"


def captions():
    cues = [
        (0.05, 1.63, "Üdvözlök mindenkit!"),
        (1.75, 6.09, "Las Vegasból, az Intel Vision\nrendezvényéről jelentkezem."),
        (6.35, 8.53, "Ha még nem hallották,\nörömmel jelentjük be,"),
        (
            8.53,
            13.32,
            "hogy az Intel Gaudi 3 gyorsítói\nmár az IBM Cloudban is elérhetők.",
        ),
        (13.78, 17.54, "A Gaudi 3-at vállalati MI-modellek\nfuttatására tervezték."),
        (17.72, 19.85, "A legtöbb vállalati feladatnál"),
        (
            19.85,
            24.65,
            "jóval versenyképesebb teljesítményt\nnyújt, nagyon alacsony költséggel.",
        ),
        (
            24.80,
            28.70,
            "Ilyen például a chatbotok futtatása\nvagy a szövegek összefoglalása.",
        ),
        (28.80, 30.62, "Több nyílt modell is használható,"),
        (
            30.62,
            35.29,
            "például a Llama, a Mixtral\nés az IBM saját Granite modelljei.",
        ),
        (35.59, 38.22, "Örülünk, hogy több ügyfelünkkel is\negyütt dolgozhatunk,"),
        (38.22, 42.90, "hogy ezt a valós alternatívát\njóval olcsóbban kínálhassuk."),
        (43.09, 48.2, "Várjuk, hogyan teljesít a Gaudi\naz erős piaci versenyben."),
    ]
    lines = json.loads(Path(__file__).with_name("lines.json").read_text())
    assert " ".join(" ".join(t.split()) for _, _, t in cues) == " ".join(
        line[2] for line in lines
    )
    with open("Parth-Budapest-26B.hu.srt", "w") as f:
        for n, (lo, hi, text) in enumerate(cues, 1):
            print(n, stamp(lo) + " --> " + stamp(hi), text, "", sep="\n", file=f)


if __name__ == "__main__":
    captions()
    mono, rate = sf.read("hungarian.wav")
    assert rate == 24000 and len(mono) == 1169280
    voice = np.repeat(signal.resample_poly(mono, 2, 1)[:, None], 2, axis=1)
    result = tram(voice)
    base = terrace(
        np.array([[0, 0.15], [8, 0.47], [15, 0.19], [22, 0.35], [29, 0.1]]),
        departures=[],
    )
    bed = base.copy()
    # A long equal-power overlap of the quiet air and road bed.
    n = 3 * RATE
    phase = np.linspace(0, np.pi / 2, n)[:, None]
    bed[-n:] = bed[-n:] * np.cos(phase) + base[:n] * np.sin(phase)
    bed = np.vstack((bed, base[n:]))[: len(result)]
    bed *= 10 ** (-42 / 20) / rms(bed)
    bed[:960] *= np.linspace(0, 1, 960)[:, None]
    bed[-9600:] *= np.linspace(1, 0, 9600)[:, None]
    result += bed
    result *= min(1, 0.89 / np.max(abs(result)))
    print("rms dB", 20 * np.log10(rms(result)), "peak", np.max(abs(result)))
    sf.write("soundtrack.wav", result, RATE, subtype="PCM_24")
