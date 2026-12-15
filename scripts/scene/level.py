# level.py IN_loop.mp4 OUT_loop.mp4 : hold each frame of a scene loop to the same per-channel level and contrast as the first pass
import sys, subprocess, cv2, numpy as np
src, out = sys.argv[1:3]; c = cv2.VideoCapture(src); fr = []
while True:
    ok, f = c.read()
    if not ok: break
    fr.append(f)
n = len(fr); h, w = fr[0].shape[:2]
mu = np.array([f.reshape(-1, 3).mean(0) for f in fr]); sd = np.array([f.reshape(-1, 3).std(0) for f in fr])
k = np.array([0.25, 0.5, 0.25])                      # light circular smoothing so the correction itself cannot flicker
sm = lambda x: sum(k[j] * np.roll(x, 1 - j, axis=0) for j in range(3))
mu, sd = sm(mu), sm(sd); tm, ts = np.median(mu[10:115], 0), np.median(sd[10:115], 0)
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "-",
                       "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
for i, f in enumerate(fr):
    o = (f.astype(np.float32) - mu[i]) * (ts / sd[i]) + tm
    ff.stdin.write(np.clip(o + 0.5, 0, 255).astype(np.uint8).tobytes())
ff.stdin.close(); ff.wait()
c = cv2.VideoCapture(out); y = []
while True:
    ok, f = c.read()
    if not ok: break
    y.append(f.mean())
y = np.array(y); print(out, "luma min %.1f max %.1f, largest frame-to-frame step %.2f, wrap step %.2f" % (y.min(), y.max(), np.abs(np.diff(y)).max(), abs(y[0] - y[-1])))
