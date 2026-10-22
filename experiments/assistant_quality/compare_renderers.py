"""Motion and mouth diagnostics for renderer comparison videos (same audio, same portrait).

    python compare_renderers.py /d/cmp/*.mp4

Per video: lurch frames (sampled change > 4; scale-normalized to 512 px), largest change,
blinks per minute, mouth-aperture/audio-envelope correlation (best lag), and mouth
articulation range (p95 - p05 of inner-lip aperture / face height)."""
import json, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np

LEFT, RIGHT = (33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)


def ear(p, idx):
    q = [np.array(p[i]) for i in idx]
    return (np.linalg.norm(q[1] - q[5]) + np.linalg.norm(q[2] - q[4])) / (2 * np.linalg.norm(q[0] - q[3]))


def analyse(path):
    import mediapipe as mp
    cap = cv2.VideoCapture(path); frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (512, 512)))
    frames = np.stack(frames)
    s = frames[:, ::4, ::4].astype(np.int16); change = np.abs(np.diff(s, axis=0)).mean(axis=(1, 2, 3))
    eyes, mouth = [], []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=False, refine_landmarks=True) as mesh:
        for f in frames:
            r = mesh.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            if not r.multi_face_landmarks:
                eyes.append(np.nan); mouth.append(np.nan); continue
            pts = [(l.x * 512, l.y * 512) for l in r.multi_face_landmarks[0].landmark]
            eyes.append((ear(pts, LEFT) + ear(pts, RIGHT)) / 2)
            mouth.append(abs(pts[13][1] - pts[14][1]) / (abs(pts[10][1] - pts[152][1]) or 1))
    eyes, mouth = np.array(eyes), np.array(mouth)
    closed = eyes < 0.6 * np.nanmedian(eyes)
    blinks = int(sum(closed[i] and not closed[i - 1] for i in range(1, len(closed))))
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "a.raw"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", str(raw)], check=True)
        audio = np.frombuffer(raw.read_bytes(), np.int16).astype(np.float32)
    env = np.array([np.sqrt(np.mean(audio[i * 640:(i + 1) * 640] ** 2)) if (i + 1) * 640 <= len(audio) else 0 for i in range(len(mouth))])
    m = (mouth - np.nanmean(mouth)) / (np.nanstd(mouth) or 1); e = (env - env.mean()) / (env.std() or 1)
    def corr(lag):
        x, y = (m[lag:], e[:len(e) - lag]) if lag >= 0 else (m[:lag], e[-lag:])
        ok = ~np.isnan(x)
        return float(np.corrcoef(x[ok], y[ok])[0, 1])
    lags = {lag: corr(lag) for lag in range(-6, 7)}
    best = max(lags, key=lags.get)
    speaking = env > 0.1 * env.max()
    return {"video": Path(path).name, "frames": len(frames), "lurch_frames": int((change > 4).sum()), "max_change": round(float(change.max()), 2),
            "median_change": round(float(np.median(change)), 2), "blinks_per_min": round(blinks * 60 * 25 / len(frames), 1),
            "mouth_audio_corr_best": round(lags[best], 3), "best_lag_ms": best * 40,
            "articulation_range": round(float(np.nanpercentile(mouth[speaking], 95) - np.nanpercentile(mouth[speaking], 5)), 4)}


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(json.dumps(analyse(path)), flush=True)
