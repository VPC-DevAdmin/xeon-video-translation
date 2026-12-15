# soft.py IN_loop.mp4 REF_loop.mp4 OUT_loop.mp4 RADIUS : even lens-style (disc) defocus on every frame, then hold every frame to the
# level and contrast of the reference loop (frames 10-115)
import sys, subprocess, cv2, numpy as np
src, ref, out, rad = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
def frames(p):
    c = cv2.VideoCapture(p); r = []
    while True:
        ok, f = c.read()
        if not ok: break
        r.append(f)
    return r
k = np.zeros((2 * rad + 1,) * 2, np.float32); cv2.circle(k, (rad, rad), rad, 1, -1); k /= k.sum()
def soft(f):      # blur in linear light so bright lamps bloom into discs the way a lens does
    l = (f.astype(np.float32) / 255) ** 2.2; l = cv2.filter2D(l, -1, k, borderType=cv2.BORDER_REFLECT); return (np.clip(l, 0, 1) ** (1 / 2.2) * 255)
rf = frames(ref)[10:115]; tm = np.median([f.reshape(-1, 3).mean(0) for f in rf], 0); ts = np.median([cv2.filter2D(f, -1, k).reshape(-1, 3).std(0) for f in rf], 0)
def med(f):
    g = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.abs(cv2.GaussianBlur(g, (0, 0), 3) - cv2.GaussianBlur(g, (0, 0), 8)).mean()
k0 = k; raw = frames(src); fr = [soft(f) for f in raw]; h, w = fr[0].shape[:2]
r2 = rad + 5; k = np.zeros((2 * r2 + 1,) * 2, np.float32); cv2.circle(k, (r2, r2), r2, 1, -1); k /= k.sum()
m = np.array([med(f) for f in fr]); tgt = np.median(m[10:115]); ws = []
for f, r, v in zip(fr, raw, m):          # frames with more detail than the first half get a slightly wider defocus
    if v <= tgt * 1.01: ws.append(0.0); continue
    g = soft(r); lo, hi = 0.0, 1.0
    for _ in range(7):
        x = (lo + hi) / 2
        if med(f * (1 - x) + g * x) > tgt: lo = x
        else: hi = x
    ws.append(hi)
ws = np.array(ws); k5 = np.array([1, 2, 3, 2, 1]) / 9.0; ws = sum(k5[j] * np.roll(ws, 2 - j) for j in range(5))
fr = [f if x < 0.01 else f * (1 - x) + soft(r) * x for f, r, x in zip(fr, raw, ws)]; k = k0
print("extra defocus weight every 10th:", " ".join("%.2f" % v for v in ws[::10]))
mu = np.array([f.reshape(-1, 3).mean(0) for f in fr]); sd = np.array([f.reshape(-1, 3).std(0) for f in fr])
kk = np.array([0.25, 0.5, 0.25]); sm = lambda x: sum(kk[j] * np.roll(x, 1 - j, axis=0) for j in range(3)); mu, sd = sm(mu), sm(sd)
def chroma(fs): return float(np.median([(f.astype(np.float32) - (f.astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32))[..., None]).std() for f in fs]))
cur = chroma([np.clip((f - mu[i]) * (ts / sd[i]) + tm, 0, 255) for i, f in list(enumerate(fr))[::25]]); SAT = min(1.0, chroma(rf[::10]) / cur) * 0.95
print("colour strength vs original scene %.2f -> scaled by %.2f" % (cur / chroma(rf[::10]), SAT))
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "-",
                       "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
y = []
for i, f in enumerate(fr):
    o = np.clip((f - mu[i]) * (ts / sd[i]) + tm, 0, 255)
    yy = o @ np.array([0.114, 0.587, 0.299], np.float32); o = yy[..., None] + (o - yy[..., None]) * SAT      # calmer colour, as a camera gives
    o = np.clip(o + 0.5, 0, 255).astype(np.uint8); y.append(o.mean()); ff.stdin.write(o.tobytes())
ff.stdin.close(); ff.wait(); y = np.array(y)
print(out, "luma min %.1f max %.1f largest step %.2f wrap step %.2f" % (y.min(), y.max(), np.abs(np.diff(y)).max(), abs(y[0] - y[-1])))
