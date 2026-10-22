"""Speech-onset lurch: does it come from the first chunk after a renderer reset?

    python onset_lurch.py --url http://127.0.0.1:8197 --image /jobs/.../image.png --clips /jobs/.../clips --out dir

For each cached filler clip, re-renders its audio three ways and counts frames whose
sampled change exceeds 4 (the lurch signature) and the largest change:
  A  reset, then speech                       (current behaviour)
  B  A with renderer audio lookahead
  C  reset, one silent lead-in chunk (discarded), then speech continuing the motion
Writes a contact sheet per variant for the worst clip so the result can be seen."""
import argparse, base64, glob, json, urllib.request
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read(), r.headers


def render(url, sid, pcm, reset, ahead=None):
    body = {"pcm_b64": base64.b64encode(pcm.astype(np.int16).tobytes()).decode(), "reset": reset}
    if ahead is not None:
        body["lookahead_b64"] = base64.b64encode(ahead.astype(np.int16).tobytes()).decode()
    data, h = post(f"{url}/sessions/{sid}/render", body)
    n, hh, ww = (int(h[k]) for k in ("X-Frames", "X-Height", "X-Width"))
    return np.frombuffer(data, np.uint8).reshape(n, hh, ww, 3)


def run(url, sid, speech, step, ahead_len, variant):
    frames = []
    if variant == "C":
        render(url, sid, np.zeros(step, np.int16), True)
    for i in range(0, len(speech), step):
        ahead = speech[i + step:i + step + ahead_len] if variant == "B" else None
        frames.append(render(url, sid, speech[i:i + step], variant != "C" and i == 0, ahead))
    return np.concatenate(frames)


def lurch(frames):
    s = frames[:, ::4, ::4].astype(np.int16)
    ch = np.abs(np.diff(s, axis=0)).mean(axis=(1, 2, 3))
    return int((ch > 4).sum()), round(float(ch.max()), 2), round(float(np.median(ch)), 2)


def main():
    a = argparse.ArgumentParser()
    for k in ("url", "image", "clips", "out"):
        a.add_argument("--" + k, required=True)
    a.add_argument("--variants", default="ABC")
    args = a.parse_args()
    raw, _ = post(f"{args.url}/sessions", {"image_path": args.image, "seed": 42})
    info = json.loads(raw); sid, step, ahead_len = info["session_id"], info["samples_per_chunk"], info.get("lookahead_samples", 0)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    totals, worst = {"A": [], "B": [], "C": []}, None
    for path in sorted(glob.glob(f"{args.clips}/*.npz")):
        d = np.load(path)
        audio16 = resample_poly(d["audio48"].astype(np.float32), 1, 3).astype(np.int16)
        row = {"text": str(d["text"])}
        for v in args.variants:
            frames = run(args.url, sid, audio16, step, ahead_len, v)
            row[v] = lurch(frames); totals[v].append(row[v][0])
            np.save(out / f"{Path(path).stem}-{v}.npy", frames)
        print(json.dumps(row), flush=True)
        if worst is None or row["A"][0] > worst[1]:
            worst = (Path(path).stem, row["A"][0])
    print(json.dumps({"lurch_frames_total": {v: sum(t) for v, t in totals.items() if t}, "worst_clip": worst[0]}))
    import cv2
    for v in args.variants:
        f = np.load(out / f"{worst[0]}-{v}.npy")
        tiles = [cv2.resize(f[i][110:310, 156:356], (150, 150)) for i in range(16, min(len(f), 40), 2)]
        cv2.imwrite(str(out / f"sheet-{v}.png"), cv2.cvtColor(np.concatenate(tiles, axis=1), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
