"""Eye openness through a persona's cached idle loops, as the assistant would play them.

    python idle_eyes.py /jobs/personas/<id>/assistant-cache [--out dir]

For each idle-*.npz: frames stored, frames played after the listening-loop trim the
service applies (stable_idle_end), and per-frame eye aspect ratio (MediaPipe) with the
blinks found. A blink inside a short played loop repeats every loop length."""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ingest")
from app.timeline import stable_idle_end  # noqa: E402

LEFT, RIGHT = (33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)


def ear(points, idx):
    p = [np.array(points[i]) for i in idx]
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * np.linalg.norm(p[0] - p[3]))


def eyes(frames):
    import mediapipe as mp
    out = []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=False, refine_landmarks=True) as mesh:
        for f in frames:
            r = mesh.process(np.ascontiguousarray(f))
            if not r.multi_face_landmarks:
                out.append(np.nan); continue
            h, w = f.shape[:2]
            pts = [(l.x * w, l.y * h) for l in r.multi_face_landmarks[0].landmark]
            out.append((ear(pts, LEFT) + ear(pts, RIGHT)) / 2)
    return np.array(out)


def main():
    a = argparse.ArgumentParser(); a.add_argument("cache"); a.add_argument("--out"); args = a.parse_args()
    for path in sorted(glob.glob(f"{args.cache}/idle-*.npz")):
        with np.load(path) as d:
            frames = d["idle"]
        played = stable_idle_end(frames, 25, 6.0, min_seconds=2.0) if "idle-front" in path else len(frames)
        e = eyes(frames)
        open_level = np.nanmedian(e)
        closed = e < 0.6 * open_level
        starts = [i for i in range(len(e)) if closed[i] and (i == 0 or not closed[i - 1])]
        report = {"file": Path(path).name, "stored_frames": len(frames), "played_frames": int(played),
                  "played_seconds": round(played / 25, 2), "ear_open": round(float(open_level), 3),
                  "blinks_at_frames": starts, "blinks_in_played_loop": [s for s in starts if s < played],
                  "min_ear_in_played": round(float(np.nanmin(e[:played])), 3)}
        print(json.dumps(report))
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            np.save(Path(args.out) / (Path(path).stem + "-ear.npy"), e)


if __name__ == "__main__":
    main()
