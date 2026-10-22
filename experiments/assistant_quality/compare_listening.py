"""Old (trimmed FlashHead) vs new (bounded LivePortrait) listening loop: blinks, wrap jump,
largest frame change, and a side-by-side 24 s preview as each would actually loop."""
import json, subprocess, sys
import cv2, numpy as np
sys.path.insert(0, "/ingest"); sys.path.insert(0, "/t")
from app.timeline import stable_idle_end
from idle_eyes import eyes

old_all = np.load(sys.argv[1])["idle"]; new = np.load(sys.argv[2])["idle"]
old = old_all[:stable_idle_end(old_all, 25, 6.0, min_seconds=2.0)]
seconds = 24
for name, loop in (("old", old), ("new", new)):
    played = np.concatenate([loop] * (seconds * 25 // len(loop) + 1))[:seconds * 25]
    e = eyes(played); level = np.nanmedian(e); closed = e < 0.6 * level
    blinks = int(sum(closed[i] and not closed[i - 1] for i in range(1, len(e))))
    small = np.stack([cv2.resize(f, (128, 128)) for f in played]).astype(np.int16)
    change = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2, 3))
    print(json.dumps({"loop": name, "loop_seconds": round(len(loop) / 25, 2), "blinks_per_min": round(blinks * 60 / seconds, 1),
                      "median_change": round(float(np.median(change)), 2), "max_change": round(float(change.max()), 2),
                      "wrap_change": round(float(np.abs(small[len(loop) - 1] - small[len(loop) % len(played)]).mean()), 2)}))
    if name == "old": old_played = played
    else: new_played = played
side = np.concatenate([old_played, new_played], axis=2)
w = cv2.VideoWriter("/t/listening/preview-raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (side.shape[2], side.shape[1]))
for f in side: w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
w.release()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "/t/listening/preview-raw.mp4", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "/t/listening/listening-old-vs-new.mp4"], check=True)
