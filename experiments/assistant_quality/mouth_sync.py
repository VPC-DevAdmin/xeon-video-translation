"""Objective mouth/audio diagnostics for a rendered talking-head clip (mp4 with audio).

    python mouth_sync.py clip.mp4 [--chunk-frames 28]

Per frame: inner-lip aperture from MediaPipe FaceMesh (normalized by face height) and
the audio RMS over that frame. Reports
  corr_lag0       Pearson correlation of aperture with audio envelope at zero lag
  best_lag_ms     lag maximizing it (positive: mouth follows audio later)
  boundary_jump   mean |frame-to-frame aperture change| across renderer chunk edges
  interior_jump   the same inside chunks; boundary/interior > 1 means edge glitches.
A diagnostic, not a perceptual score: watch the clips too."""
import argparse, json, subprocess, tempfile
from pathlib import Path
import cv2, numpy as np


def aperture(path):
    import mediapipe as mp
    out = []
    capture = cv2.VideoCapture(str(path))
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True) as mesh:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not result.multi_face_landmarks:
                out.append(np.nan); continue
            p = result.multi_face_landmarks[0].landmark
            face = abs(p[10].y - p[152].y) or 1.0
            out.append(abs(p[13].y - p[14].y) / face)
    return np.array(out)


def envelope(path, frames, fps=25, rate=16000):
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.raw"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(rate), "-f", "s16le", str(wav)], check=True)
        audio = np.frombuffer(wav.read_bytes(), np.int16).astype(np.float32)
    step = rate // fps
    return np.array([np.sqrt(np.mean(audio[i * step:(i + 1) * step] ** 2)) if (i + 1) * step <= len(audio) else 0.0 for i in range(frames)])


def main():
    p = argparse.ArgumentParser(); p.add_argument("clip"); p.add_argument("--chunk-frames", type=int, default=28); a = p.parse_args()
    mouth = aperture(a.clip); energy = envelope(a.clip, len(mouth))
    valid = ~np.isnan(mouth)
    m = (mouth - np.nanmean(mouth)) / (np.nanstd(mouth) or 1); e = (energy - energy.mean()) / (energy.std() or 1)
    def corr(lag):
        x, y = (m[lag:], e[:len(e) - lag]) if lag >= 0 else (m[:lag], e[-lag:])
        ok = ~np.isnan(x)
        return float(np.corrcoef(x[ok], y[ok])[0, 1])
    lags = range(-8, 9)
    scores = {lag: corr(lag) for lag in lags}
    best = max(scores, key=scores.get)
    jumps = np.abs(np.diff(mouth))
    edges = np.array([i for i in range(len(jumps)) if (i + 1) % a.chunk_frames == 0])
    interior = np.array([i for i in range(len(jumps)) if (i + 1) % a.chunk_frames != 0])
    boundary_jump, interior_jump = float(np.nanmean(jumps[edges])), float(np.nanmean(jumps[interior]))
    print(json.dumps({"clip": Path(a.clip).name, "frames": len(mouth), "face_coverage": round(float(valid.mean()), 3),
                      "corr_lag0": round(scores[0], 3), "best_lag_ms": best * 40, "corr_best": round(scores[best], 3),
                      "boundary_jump": round(boundary_jump, 4), "interior_jump": round(interior_jump, 4),
                      "boundary_ratio": round(boundary_jump / interior_jump, 2) if interior_jump else None}))


if __name__ == "__main__":
    main()
