import cv2, numpy as np
def fr(t):
    c = cv2.VideoCapture(f"/work2/scenes/river6-{t}.mp4"); f = []
    while True:
        ok, g = c.read()
        if not ok: break
        f.append(g)
    return f
F = fr("a")[6:] + fr("x1")[1:] + fr("x2")[1:] + fr("x3")[1:]
np.save("/work2/layers/F.npy", np.stack(F))
print("frames", len(F))
rows = []
for i in (0, 40, 80, 120, 154, 170, 190, 210, 234, 260, 314):
    s = F[i][250:450, 0:1100].copy(); cv2.putText(s, "f%d %.1fs" % (i, i / 16), (5, 20), 0, 0.6, (255, 255, 255), 2); rows.append(s)
cv2.imwrite("/work2/out/chk-layers-look.jpg", np.vstack(rows))
cv2.imwrite("/work2/out/chk-layers-full0.jpg", F[0])
