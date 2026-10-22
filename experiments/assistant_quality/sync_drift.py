"""Lip-sync offset over time in a browser recording (received.webm from the benchmark).

    python sync_drift.py received.webm [--window 10]

Re-times the recording to constant 25 fps by its timestamps, measures inner-lip aperture
(MediaPipe) and the audio envelope per frame, and reports, per window with speech, the
lag that best aligns them (positive: the mouth moves after the sound). A growing lag is
drift between the received audio and video; a steady one is a fixed offset."""
import argparse, json, subprocess, tempfile
from pathlib import Path
import numpy as np
from mouth_sync import aperture


def envelope(path, frames, fps=25, rate=16000):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    audio = np.frombuffer(raw, np.int16).astype(np.float32)
    hop = rate // fps
    return np.array([np.sqrt(np.mean(audio[i * hop:(i + 1) * hop] ** 2)) if (i + 1) * hop <= len(audio) else 0.0
                     for i in range(frames)])


def main():
    p = argparse.ArgumentParser(); p.add_argument("recording"); p.add_argument("--window", type=float, default=10.0); a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        cfr = Path(d) / "cfr.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-i", a.recording, "-vf", "fps=25", "-c:v", "libx264", "-crf", "12",
                        "-c:a", "aac", str(cfr)], check=True)
        mouth = np.array(aperture(cfr), dtype=float)
        env = envelope(cfr, len(mouth))
    win = int(a.window * 25)
    rows = []
    for start in range(0, len(mouth) - win, win // 2):
        m, e = mouth[start:start + win], env[start:start + win]
        if np.isnan(m).any() or e.max() < 300 or np.std(m) < 1e-3:
            continue                                      # no face or no speech in this window
        best = max(range(-10, 11), key=lambda lag: np.corrcoef(m[max(0, lag):len(m) + min(0, lag)],
                                                             e[max(0, -lag):len(e) - max(0, lag)])[0, 1])
        r = np.corrcoef(m[max(0, best):len(m) + min(0, best)], e[max(0, -best):len(e) - max(0, best)])[0, 1]
        rows.append({"t": round(start / 25, 1), "lag_ms": best * 40, "corr": round(float(r), 2)})
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
