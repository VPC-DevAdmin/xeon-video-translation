import cv2, numpy as np, sys
n = sys.argv[1]; tiles = []
for tag in ["a", "x1", "x2"]:
    c = cv2.VideoCapture(f"/work2/scenes/{n}-{tag}.mp4"); L = []; D = []; F = []
    while True:
        ok, f = c.read()
        if not ok: break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        L.append(g.mean()); D.append(np.abs(g - cv2.GaussianBlur(g, (0, 0), 3)).mean()); F.append(f)
    q = lambda v, a, b: round(float(np.mean(v[a:b])), 2)
    print(tag, len(L), "luma first8/mid/last8", q(L, 0, 8), q(L, 36, 44), q(L, -8, None), "detail", q(D, 0, 8), q(D, 36, 44), q(D, -8, None), "bgr mid", [round(float(x), 1) for x in F[40].reshape(-1, 3).mean(0)])
    tiles += [cv2.resize(F[8], (800, 450)), cv2.resize(F[-1], (800, 450))]
cv2.imwrite(f"/work2/out/chk-{n}-joins.jpg", np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])]))
