"""Per-frame eye openness and frame-to-frame change through a received recording.

    python recording_motion.py received.webm [--events raw.json]

Prints blink count per phase (listening / acknowledgement+thinking / reply) and the
largest frame-to-frame changes (jumps, cuts) with their recording times, so a viewer
can go straight to them. Times are seconds from the recording start."""
import argparse, json
import cv2, numpy as np

LEFT, RIGHT = (33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)


def ear(p, idx):
    q = [np.array(p[i]) for i in idx]
    return (np.linalg.norm(q[1] - q[5]) + np.linalg.norm(q[2] - q[4])) / (2 * np.linalg.norm(q[0] - q[3]))


def main():
    a = argparse.ArgumentParser(); a.add_argument("video"); a.add_argument("--events"); args = a.parse_args()
    import mediapipe as mp
    cap = cv2.VideoCapture(args.video)
    times, ears, diffs, prev = [], [], [], None
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=False, refine_landmarks=True) as mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            r = mesh.process(rgb)
            if r.multi_face_landmarks:
                h, w = frame.shape[:2]
                pts = [(l.x * w, l.y * h) for l in r.multi_face_landmarks[0].landmark]
                ears.append((ear(pts, LEFT) + ear(pts, RIGHT)) / 2)
            else:
                ears.append(np.nan)
            small = cv2.resize(frame, (128, 128)).astype(np.int16)
            diffs.append(float(np.abs(small - prev).mean()) if prev is not None else 0.0)
            prev = small; times.append(t)
    times, ears, diffs = np.array(times), np.array(ears), np.array(diffs)
    level = np.nanmedian(ears); closed = ears < 0.6 * level
    blinks = [times[i] for i in range(1, len(ears)) if closed[i] and not closed[i - 1]]
    phases = [("all", times[0], times[-1])]
    if args.events:
        run = json.load(open(args.events)); base = run["recordingAt"] / 1000
        ev = {}
        for e in run["events"]:
            ev.setdefault(e["type"], []).append(e["at"] / 1000 - base)
        think = ev.get("thinking", [None])[0]; speak = ev.get("speaking", [None])[0]
        listen = [t for t in ev.get("listening", []) if speak and t > speak]
        if think and speak:
            phases += [("listening before turn", times[0] + 1, think), ("ack + thinking", think, speak),
                       ("reply", speak, listen[0] if listen else times[-1]),
                       ("listening after", listen[0] if listen else times[-1], times[-1])]
        print(json.dumps({"events_recording_s": {k: [round(x, 2) for x in v] for k, v in ev.items()
                                                  if k in ("thinking", "acknowledging", "reply_scheduled", "speaking", "listening")}}))
    for name, lo, hi in phases:
        n = int(sum(lo <= b < hi for b in blinks)); span = float(max(1e-6, hi - lo)); lo = float(lo)
        print(json.dumps({"phase": name, "start": round(lo, 2), "seconds": round(span, 1), "blinks": n,
                          "blinks_per_min": round(60 * n / span, 1)}))
    order = np.argsort(diffs)[::-1][:15]
    typical = float(np.median(diffs[1:]))
    print(json.dumps({"median_frame_change": round(typical, 2),
                      "largest_changes": [{"t": round(float(times[i]), 2), "change": round(float(diffs[i]), 2)} for i in sorted(order)]}))


if __name__ == "__main__":
    main()
