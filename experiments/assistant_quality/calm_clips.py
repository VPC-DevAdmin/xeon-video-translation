"""Re-render a persona's cached filler clips N times each and keep the calmest take.

    python calm_clips.py --url http://127.0.0.1:8197 --image <session image.png> --cache <assistant-cache> --out <dir> [--takes 6]

Same audio, same renderer calls and the same silent-tail trim as Assistant.make_clip;
only the motion take changes. Writes replacement .npz files (same names and keys) to
--out, plus report.json with before/after lurch scores. Copying them into the cache is
a separate, reversible step."""
import argparse, base64, glob, json, sys, urllib.request
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, "/ingest")
from app.timeline import closest_anchor_end, motion_spikes  # noqa: E402

FPS, TAIL = 25, 0.8


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read(), r.headers


def render(url, sid, pcm16, step):
    parts = []
    for i in range(0, len(pcm16), step):
        data, h = post(f"{url}/sessions/{sid}/render", {"pcm_b64": base64.b64encode(pcm16[i:i + step].astype(np.int16).tobytes()).decode(), "reset": i == 0})
        n, hh, ww = (int(h[k]) for k in ("X-Frames", "X-Height", "X-Width"))
        parts.append(np.frombuffer(data, np.uint8).reshape(n, hh, ww, 3))
    return np.concatenate(parts)


def main():
    a = argparse.ArgumentParser()
    for k in ("url", "image", "cache", "out"):
        a.add_argument("--" + k, required=True)
    a.add_argument("--takes", type=int, default=6)
    args = a.parse_args()
    raw, _ = post(f"{args.url}/sessions", {"image_path": args.image, "seed": 42})
    info = json.loads(raw); sid, step = info["session_id"], info["samples_per_chunk"]
    anchor = np.load(glob.glob(f"{args.cache}/idle-front-*.npz")[0])["idle"][0]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    report = []
    for path in sorted(glob.glob(f"{args.cache}/clips/*.npz")):
        d = np.load(path)
        audio48 = d["audio48"]
        voiced = np.flatnonzero(np.abs(audio48) > 0)
        speech48 = audio48[:voiced[-1] + 1] if len(voiced) else audio48
        speech16 = resample_poly(speech48.astype(np.float32), 1, 3).round().astype(np.int16)
        pcm16 = np.concatenate((speech16, np.zeros(int(TAIL * 16000), np.int16)))
        best, best_frames = None, None
        for take in range(args.takes):
            frames = render(args.url, sid, pcm16, step)
            score = motion_spikes(frames)
            if best is None or score < best:
                best, best_frames = score, frames
        speech_frames = (len(speech48) * FPS + 47999) // 48000
        frames = best_frames[:closest_anchor_end(best_frames, anchor, speech_frames + int(0.16 * FPS))]
        samples = len(frames) * 48000 // FPS
        new_audio = np.pad(speech48[:samples], (0, max(0, samples - len(speech48))))
        np.savez(out / Path(path).name, audio48=new_audio, frames=frames, text=d["text"], kind=d["kind"], pose=d["pose"])
        row = {"file": Path(path).name, "text": str(d["text"]), "before": motion_spikes(d["frames"]), "after": motion_spikes(frames),
               "frames_before": len(d["frames"]), "frames_after": len(frames)}
        report.append(row); print(json.dumps(row), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
