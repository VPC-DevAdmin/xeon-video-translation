# sharp.py IN_loop.mp4 OUT_loop.mp4 : blur each frame just enough that fine detail matches the first pass of the loop
import sys, subprocess, cv2, numpy as np
src, out = sys.argv[1:3]; c = cv2.VideoCapture(src); fr = []
while True:
    ok, f = c.read()
    if not ok: break
    fr.append(f)
h, w = fr[0].shape[:2]
def met(f):   # fine detail (1-2 px) and medium detail (about 4-8 px), on luma
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    a, b, d = cv2.GaussianBlur(g, (0, 0), 1.2), cv2.GaussianBlur(g, (0, 0), 3), cv2.GaussianBlur(g, (0, 0), 8)
    return np.abs(g - a).mean(), np.abs(b - d).mean()
def bl(f, s): return f if s < 0.05 else cv2.GaussianBlur(f, (0, 0), s)
m = np.array([met(f) for f in fr]); print("before fine  ", " ".join("%.2f" % v for v in m[::10, 0])); print("before medium", " ".join("%.2f" % v for v in m[::10, 1]))
tf, tm = np.median(m[10:115, 0]), np.median(m[10:115, 1]); sig = []
for f, (a, b) in zip(fr, m):
    lo, hi = 0.0, 6.0
    if b <= tm * 1.02 and a <= tf * 1.05: sig.append(0.0); continue
    for _ in range(9):
        s = (lo + hi) / 2; x, y = met(bl(f, s))
        if y > tm or x > tf * 1.05: lo = s
        else: hi = s
    sig.append(hi)
sig = np.array(sig); k = np.array([1, 2, 3, 2, 1]) / 9.0; sig = sum(k[j] * np.roll(sig, 2 - j) for j in range(5))
print("blur sigma   ", " ".join("%.2f" % v for v in sig[::10]))
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "-",
                       "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
res = []
for f, s in zip(fr, sig):
    o = bl(f, s)
    if s >= 0.05:      # the blur removes more of the finest detail than the first pass has: give part of it back
        hi_band = f.astype(np.float32) - cv2.GaussianBlur(f, (0, 0), 1.2).astype(np.float32); lo, hi = 0.0, 1.0
        for _ in range(7):
            k = (lo + hi) / 2; t = np.clip(o.astype(np.float32) + k * hi_band, 0, 255).astype(np.uint8)
            if met(t)[0] < tf: lo = k
            else: hi = k
        o = np.clip(o.astype(np.float32) + lo * hi_band, 0, 255).astype(np.uint8)
    res.append(met(o)); ff.stdin.write(o.tobytes())
ff.stdin.close(); ff.wait(); r = np.array(res)
print("after fine   ", " ".join("%.2f" % v for v in r[::10, 0])); print("after medium ", " ".join("%.2f" % v for v in r[::10, 1]))
