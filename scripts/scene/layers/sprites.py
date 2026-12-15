# sprites.py : cut real car lights out of the clean first four seconds, with each one measured for speed and direction
import cv2, numpy as np
F = np.load("/work2/layers/F.npy", mmap_mode="r"); N = 66
A = np.asarray(F[:N]).astype(np.float32); Tm = np.median(np.asarray(F[:155:3]).astype(np.float32), 0)
Y0, Y1, X0, X1 = 296, 338, 300, 1010
R = A[:, Y0:Y1, X0:X1] - Tm[Y0:Y1, X0:X1]; E = np.abs(R).sum(3)
act = (E[:, 4:36] > 90).mean(0); ys = np.arange(4, 36)[:, None] + Y0; col = (act * ys).sum(0) / (act.sum(0) + 1e-6); ok = act.sum(0) > 0.5
xs = np.arange(X0, X1); m = ok & (xs > 450) & (xs < 990); curve = np.polyfit(xs[m], col[m], 2); cy = lambda x: np.polyval(curve, x)
print("deck curve rows at x=350,500,650,800,950:", [round(float(cy(x)), 1) for x in (350, 500, 650, 800, 950)])
PH, PW = 26, 48; out = []
for t in range(0, N - 2):
    mask = cv2.dilate((E[t] > 90).astype(np.uint8), np.ones((5, 9), np.uint8)); n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        x, y, w, h, a = st[i]; cx, cyy = cen[i]
        if w > 40 or a < 40 or cx < PW or cx > (X1 - X0) - PW or cyy < PH / 2 + 1 or cyy > (Y1 - Y0) - PH / 2 - 1: continue
        xa, ya = int(round(cx)) - PW // 2, int(round(cyy)) - PH // 2
        own = cv2.GaussianBlur(cv2.dilate((lab[ya:ya + PH, xa:xa + PW] == i).astype(np.float32), np.ones((7, 7), np.uint8)), (0, 0), 2)[..., None]
        e = E[t, ya:ya + PH, xa:xa + PW]
        if (e * (1 - own[..., 0])).sum() > 0.12 * e.sum(): continue                      # another car or a lamp flicker inside the patch
        if Tm[Y0 + ya:Y0 + ya + PH, X0 + xa:X0 + xa + PW].max() > 235: continue           # a street lamp sits in the patch
        p = R[t, ya:ya + PH, xa:xa + PW] * own; best = (-1, 0)
        for dx in range(-9, 10):
            if dx == 0 or xa + dx < 0 or xa + 2 * dx < 0 or xa + 2 * dx + PW > X1 - X0: continue
            q1 = R[t + 1, ya:ya + PH, xa + dx:xa + dx + PW] * own; q2 = R[t + 2, ya:ya + PH, xa + 2 * dx:xa + 2 * dx + PW] * own
            c = min(np.corrcoef(p.ravel(), q1.ravel())[0, 1], np.corrcoef(p.ravel(), q2.ravel())[0, 1])
            if c > best[0]: best = (c, dx)
        if best[0] < 0.75: continue
        out.append((best[0], best[1], float(cyy + Y0 - cy(cx + X0)), p, t, cx + X0))
out.sort(key=lambda o: -o[0]); print("car lights found:", len(out))
for s in (1, -1):
    v = [o[1] for o in out if np.sign(o[1]) == s]; print("direction", s, "count", len(v), "speeds px/frame", sorted(set(v)), "median", np.median(v) if v else None)
keep = []
for s in (1, -1):
    got = []
    for o in [o for o in out if np.sign(o[1]) == s]:
        if all(abs(o[4] - g[4]) > 6 or abs((o[5] - g[5]) - g[1] * (o[4] - g[4])) > 25 for g in got): got.append(o)   # one cut-out per car per stretch
    keep += got[:14]
print("kept", len(keep), [(round(o[0], 2), o[1], round(o[2], 1), o[4], int(o[5])) for o in keep])
np.savez("/work2/layers/sprites.npz", patch=np.stack([o[3] for o in keep]), v=np.array([o[1] for o in keep], np.float32), dy=np.array([o[2] for o in keep], np.float32), curve=curve)
bg = Tm[306:332, 600:648]; sheet = np.concatenate([np.clip(bg + o[3], 0, 255) for o in keep], 1).astype(np.uint8)
cv2.imwrite("/work2/out/sprites.jpg", cv2.resize(sheet, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
