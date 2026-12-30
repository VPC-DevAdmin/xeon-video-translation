"""Build an original stereo terrace bed and mix it with the isolated English take."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

RATE = 48000
N = 30 * RATE


def rms(a):
    return np.sqrt(np.mean(a * a))


def db(a):
    return 20 * np.log10(max(1e-10, rms(a)))


def terrace(gusts, *, departures=None):
    # Diffuse distant road and air, with a more directional river to the left.
    rng = np.random.default_rng(1744)
    t = np.arange(N) / RATE
    gust = np.interp(t, gusts[:, 0], gusts[:, 1])

    def noise(lo, hi, n=N):
        sos = signal.butter(3, [lo, hi], fs=RATE, btype="bandpass", output="sos")
        a = signal.sosfilt(sos, rng.standard_normal(n))
        return a / rms(a)

    def spatial(lo, hi):
        return 0.68 * noise(lo, hi)[:, None] + 0.72 * np.column_stack(
            [noise(lo, hi), noise(lo, hi)]
        )

    bed = spatial(65, 255) * (0.64 + 0.17 * gust[:, None])
    bed += spatial(230, 1200) * 0.31
    bed += spatial(1400, 6400) * (0.042 + 0.16 * gust[:, None])
    bed += spatial(470, 2400) * (0.08 + 0.07 * gust[:, None]) * [1, 0.48]
    for center, width, direction in [
        (2.5, 1.8, 1),
        (8.5, 2.4, -1),
        (14, 2, 1),
        (19, 1.7, -1),
        (24.7, 2.5, 1),
        (29, 1.8, -1),
    ]:
        q = (t - center) / width
        envelope = np.exp(-0.5 * q * q)
        pan = -0.48 + 0.24 * direction * np.tanh(q)
        motor = np.sin(
            2 * np.pi * np.cumsum(rng.uniform(88, 129) - 5 * np.tanh(q)) / RATE
        )
        car = 0.43 * noise(116, 490) + 0.17 * noise(760, 3100) + 0.13 * motor
        bed += (envelope * car)[:, None] * np.sqrt(np.column_stack([1 - pan, 1 + pan]))
    # Original V7b toe-off frames. Rapid, asymmetric air pulses recede with each bird.
    original = [
        (230, -0.13, 0.144, 0.52),
        (236, -0.34, 0.132, 0.87),
        (241, -0.04, 0.152, 0.98),
        (244, 0.72, 0.141, 0.68),
    ]
    for frame, pan, period, level in (original if departures is None else departures):
        for j in range(6):
            first = round((frame / 25 + period * j + rng.uniform(0.004, 0.017)) * RATE)
            n = int(RATE * 0.106)
            u = np.arange(n) / RATE
            pulse = (
                (1 - np.exp(-u / 0.008)) * np.exp(-u / 0.028) * np.hanning(2 * n)[n:]
            )
            flutter = (noise(170, 620, n) + 0.56 * noise(950, 3300, n)) * pulse
            bed[first : first + n] += (4.5 * level * np.exp(-j / 2.65) * flutter)[
                :, None
            ] * np.sqrt([1 - pan, 1 + pan])
    return bed


def prepare(source, voice, gusts):
    if (
        source.shape != (N,)
        or voice.shape != (N,)
        or not np.isfinite(voice).all()
        or rms(voice) < 1e-5
    ):
        raise ValueError("Expected exactly 30 seconds of isolated mono speech")
    if gusts.shape != (750, 2) or not np.allclose(gusts[:, 0], np.arange(750) / 25):
        raise ValueError("Weather grid changed")
    # Suppress late energy modestly after the dominant-speaker isolator.
    voice = signal.sosfiltfilt(
        signal.butter(2, 65, btype="highpass", fs=RATE, output="sos"), voice
    )
    _, _, spectrum = signal.stft(voice, fs=RATE, nperseg=1536, noverlap=1152)
    power = ndimage.uniform_filter(abs(spectrum) ** 2, (7, 5))
    late = signal.lfilter([0.1], [1, -0.90], np.maximum(power, 0), axis=1)
    gain = np.clip(
        1 - 0.038 * late[:, :-7] / (power[:, 7:].clip(min=0) + 0.0000002), 0.79, 1
    )
    spectrum[:, 7:] *= ndimage.gaussian_filter(gain, (1.5, 1.8))
    clean = signal.istft(spectrum, fs=RATE, nperseg=1536, noverlap=1152)[1][:N]
    active = np.repeat(
        np.mean(voice.reshape(-1, 2400) ** 2, 1) > 10 ** (-32 / 10), 2400
    )
    if not active.any():
        raise ValueError("No active speech")
    clean *= rms(source[active]) / rms(clean[active])
    bed = terrace(gusts)
    bed *= rms(clean[active]) * 10 ** (-26 / 20) / rms(bed)
    mix = clean[:, None] + bed
    scale = min(1, 0.94 / abs(mix).max())
    mix *= scale
    offsets = []
    for start in range(0, N, 10 * RATE):
        a = source[start : start + 10 * RATE]
        b = mix[start : start + 10 * RATE].mean(1)
        offsets.append(int(signal.correlate(a, b).argmax() - len(b) + 1))
    if any(abs(d) > RATE * 0.002 for d in offsets):
        raise ValueError(f"Voice shifted {offsets}")
    stats = {
        "speech_offsets_samples": offsets,
        "ambient_relative_db": db(bed) - db(clean[active]),
        "voice_level_change_db": db(mix[active]) - db(source[active]),
        "peak_dbfs": 20 * np.log10(abs(mix).max()),
        "pause_18s_dbfs": [
            db(a[18 * RATE : int(18.55 * RATE)]) for a in (source, clean, mix)
        ],
    }
    return mix, bed * scale, stats


if __name__ == "__main__":
    files = [sf.read(f) for f in ("english.wav", "vocals.wav")]
    if any(rate != RATE for _, rate in files):
        raise ValueError("Use 48 kHz stems")
    output, bed, stats = prepare(
        files[0][0], files[1][0], np.loadtxt("gusts.csv", delimiter=",")
    )
    sf.write("outdoor.wav", output, RATE, subtype="PCM_24")
    sf.write("ambience.wav", bed, RATE, subtype="PCM_24")
    Path("sound.json").write_text(json.dumps(stats, indent=2))
    print(stats)
