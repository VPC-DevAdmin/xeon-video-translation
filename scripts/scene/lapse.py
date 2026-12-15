# lapse.py NAME TAG... : does the picture look like a time-lapse? For the bridge band and the water band, remove what stays still over the take, then measure
# how alike neighbouring frames are (1 = moving things are in nearly the same place next frame, 0 = they have jumped somewhere unrelated).
import sys, cv2, numpy as np
n = sys.argv[1]; strips = []
for t in sys.argv[2:]:
    c = cv2.VideoCapture(f"/work2/scenes/{n}-{t}.mp4"); fr = []
    while True:
        ok, g = c.read()
        if not ok: break
        fr.append(g)
    g = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in fr]); med = np.median(g, 0); d = g - med
    out = []
    for nm, (y0, y1) in (("bridge", (285, 330)), ("water", (335, 425)), ("sky", (20, 200))):
        r = []
        for s in range(0, len(d) - 17, 16):
            cc = [np.corrcoef(d[i, y0:y1].ravel(), d[i + 1, y0:y1].ravel())[0, 1] for i in range(s, s + 16)]
            r.append(np.mean(cc))
        e = np.abs(np.diff(g[:, y0:y1], axis=0)).mean()
        out.append(nm + " alike/sec " + " ".join("%.2f" % x for x in r) + " change/frame %.2f" % e)
    print(t, "|", " | ".join(out), flush=True)
    strips.append(np.vstack([fr[i][270:345, 300:1100] for i in (40, 41, 42, 43)]))
cv2.imwrite(f"/work2/out/chk-{n}-lapse.jpg", np.vstack([np.vstack([s, np.full((6, 800, 3), 255, np.uint8)]) for s in strips]))
