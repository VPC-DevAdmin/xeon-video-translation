# blurmap.py SHARP_loop.mp4 NATIVE_loop.mp4 OUT.npy : how much lens blur each area had in the natively defocused first render,
# found by comparing its local detail with the sharp render of the same fixed-camera scene. Output: disc radius in px per pixel.
import sys, cv2, numpy as np
sharp, nat, out = sys.argv[1:4]
def med(p, a, b, st):
    c = cv2.VideoCapture(p); r = []; i = 0
    while True:
        ok, f = c.read()
        if not ok: break
        if a <= i < b and (i - a) % st == 0: r.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32))
        i += 1
    return np.median(r, 0)
S, D = med(sharp, 0, 250, 6), med(nat, 10, 115, 3)
def en(g):
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1); return cv2.blur(np.hypot(gx, gy), (81, 81)) + 0.05
sig = [0, 1, 2, 3, 4, 5, 6.5, 8, 10, 12, 15]; ed = np.log(en(D))
err = np.stack([np.abs(np.log(en(S if s == 0 else cv2.GaussianBlur(S, (0, 0), s))) - ed) for s in sig])
m = np.take(np.array(sig, np.float32), err.argmin(0)); conf = en(S) ** 1.5
m = cv2.GaussianBlur(m * conf, (0, 0), 45) / cv2.GaussianBlur(conf, (0, 0), 45)
rad = (m * 1.9).astype(np.float32)                 # gaussian sigma -> roughly equivalent disc radius
np.save(out, rad); cv2.imwrite(out.replace(".npy", ".png"), np.clip(rad * 12, 0, 255).astype(np.uint8))
cv2.imwrite(out.replace(".npy", "-pair.jpg"), np.hstack([cv2.resize(x, (960, 540)) for x in (S, D)]).astype(np.uint8))
print(out, "disc radius px: min %.1f median %.1f max %.1f" % (rad.min(), np.median(rad), rad.max()))
