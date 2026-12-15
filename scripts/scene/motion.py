import cv2, numpy as np, sys
n = sys.argv[1]; tiles = []
for tag in sys.argv[2:]:
    c = cv2.VideoCapture(f"/work2/scenes/{n}-{tag}.mp4"); G = []; F = []
    while True:
        ok, f = c.read()
        if not ok: break
        G.append(cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)); F.append(f)
    d = np.abs(np.stack(G[16:]) - np.stack(G[:-16]))
    print(tag, "share of picture changing by more than 8 levels over 1 s: %.2f%%" % (100 * (d > 8).mean()), "luma first/last %.1f %.1f" % (G[4].mean(), G[-4].mean()), "detail first/last %.2f %.2f" % tuple(np.abs(cv2.cvtColor(F[i], cv2.COLOR_BGR2GRAY).astype(np.float32) - cv2.GaussianBlur(cv2.cvtColor(F[i], cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 3)).mean() for i in (4, -4)))
    tiles.append(np.hstack([cv2.resize(F[i], (640, 360)) for i in (10, 45, 80)]))
cv2.imwrite(f"/work2/out/chk-{n}-motion.jpg", np.vstack(tiles))
