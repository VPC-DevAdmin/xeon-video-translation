# speed.py NAME TAG... : how fast things move in each take. Optical flow between neighbouring frames, in the bridge band and over the water; reports the 99th-percentile speed in pixels per frame.
import sys, cv2, numpy as np
n = sys.argv[1]
for t in sys.argv[2:]:
    c = cv2.VideoCapture(f"/work2/scenes/{n}-{t}.mp4" if not t.startswith("/") else t); p = None; b = []; w = []
    while True:
        ok, g = c.read()
        if not ok: break
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        if p is not None:
            fl = cv2.calcOpticalFlowFarneback(p, g, None, 0.5, 3, 21, 3, 5, 1.1, 0); m = np.hypot(fl[..., 0], fl[..., 1])
            b.append(np.percentile(m[280:335], 99)); w.append(np.percentile(m[335:425], 99))
        p = g
    print(t, "bridge band p99 px/frame: median %.2f max %.2f | water p99: median %.2f max %.2f" % (np.median(b), np.max(b), np.median(w), np.max(w)), flush=True)
