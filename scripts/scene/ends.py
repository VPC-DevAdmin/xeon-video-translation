import cv2, numpy as np
def fr(t):
    c = cv2.VideoCapture(f"/work2/scenes/river6-{t}.mp4"); f = []
    while True:
        ok, g = c.read()
        if not ok: break
        f.append(g)
    return f
rows = []
for t, idx in (("a", (0, 40, 79, 80)), ("x1", (0, 40, 76, 80)), ("x2", (0, 4, 8, 16))):
    f = fr(t)
    for i in idx:
        s = cv2.resize(f[i][275:340, 500:1100], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC); cv2.putText(s, f"{t} f{i}", (5, 20), 0, 0.6, (255, 255, 255), 2); rows.append(s)
    b = f[-1][275:340].astype(np.float32); hsv = cv2.cvtColor(f[-1], cv2.COLOR_BGR2HSV)
    print(t, "last frame: saturation mean %.1f, bridge band horizontal/vertical gradient ratio %.2f" % (hsv[..., 1].mean(), np.abs(np.diff(cv2.cvtColor(f[-1][295:325], cv2.COLOR_BGR2GRAY).astype(np.float32), axis=0)).mean() / np.abs(np.diff(cv2.cvtColor(f[-1][295:325], cv2.COLOR_BGR2GRAY).astype(np.float32), axis=1)).mean()))
for t in ("x3", "x5", "x7", "x9"):
    f = fr(t); hsv = cv2.cvtColor(f[-1], cv2.COLOR_BGR2HSV); g = cv2.cvtColor(f[-1][295:325], cv2.COLOR_BGR2GRAY).astype(np.float32)
    print(t, "last frame: saturation mean %.1f, bridge band horizontal/vertical gradient ratio %.2f" % (hsv[..., 1].mean(), np.abs(np.diff(g, axis=0)).mean() / np.abs(np.diff(g, axis=1)).mean()))
cv2.imwrite("/work2/out/chk-river6-ends.jpg", np.vstack(rows))
