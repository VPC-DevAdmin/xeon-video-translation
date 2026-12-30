"""Generate the optional 48 kHz stereo atmosphere. No narration or music."""

from pathlib import Path
import sys
import json
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "london_e5_source"))
import sound_v17 as air  # noqa: E402

rate = 48000
n = rate * 60
raw, sr = sf.read(sys.argv[1], always_2d=True)
assert sr == rate and len(raw) == 264000
exit_time = json.loads(Path("crossing.json").read_text())["end_exclusive"] / 25
# Short nonverbal field recording from the original Line 2 study.
mono = raw.mean(1)
f = signal.sosfilt(
    signal.butter(2, [48, 8200], btype="bandpass", fs=rate, output="sos"), mono
)
f -= 0.44 * signal.sosfilt(
    signal.butter(1, [950, 4000], btype="bandpass", fs=rate, output="sos"), f
)
ms = gaussian_filter1d((f.reshape(-1, 480) ** 2).mean(1), 12)
f /= np.sqrt(np.interp(np.arange(len(f)) / 480, np.arange(len(ms)) + 0.5, ms) + 2e-7)
# Two rolling sections overlap at a constant power between bogies.
t = np.arange(10 * rate) / rate
a = np.pad(f, (0, len(t) - len(f)))
b = np.pad(f, (len(t) - len(f), 0))
phase = np.clip(t - 4.5, 0, 1) * np.pi / 2
tram = a * np.cos(phase) + b * np.sin(phase)
start = 10.9
pan = np.interp(
    t + start,
    [start, 12.4, 14.7, exit_time - 2, exit_time, 20.9],
    [-0.7, -0.53, -0.04, 0.11, 0.56, 0.79],
)
gain = np.interp(
    t + start,
    [start, 11.6, 12.4, 13.5, exit_time - 1.8, exit_time, 20.85],
    [-90, -48, -35, -32, -32, -38, -90],
)
fx = (tram * 10 ** (gain / 20))[:, None] * np.sqrt(np.stack([1 - pan, 1 + pan], 1))
air.N = n
bed = air.terrace(
    np.array(
        [
            [0, 0.22],
            [9, 0.39],
            [16, 0.17],
            [26, 0.35],
            [35, 0.19],
            [44, 0.44],
            [54, 0.25],
            [60, 0.34],
        ]
    ),
    departures=[],
)
bed *= 10 ** (-42 / 20) / air.rms(bed)
bed[round(start * rate) : round(start * rate) + len(fx)] += fx
bed[:2400] *= np.linspace(0, 1, 2400)[:, None]
bed[-9600:] *= np.linspace(1, 0, 9600)[:, None]
assert bed.shape == (n, 2) and abs(bed).max() < 0.99
sf.write("ambience.wav", bed, rate, subtype="PCM_24")
