import cv2, numpy as np
F = np.load("/work2/layers/F.npy", mmap_mode="r"); A = np.asarray(F[:66, 270:350, :1010]).astype(np.float32)
med = np.median(A, 0); D = np.abs(A - med).sum(3)            # 66 x 80 x 1010
act = (D > 90).mean(0)                                        # how often each pixel holds a car light
ys = np.arange(80)[:, None]; w = act + 1e-6; cy = (w * ys).sum(0) / w.sum(0) + 270; strength = act.max(0)
print("deck row by column (x: row, strength):", [(x, round(float(cy[x]), 1), round(float(strength[x]), 2)) for x in range(0, 1010, 40)])
img = np.asarray(F[30]).copy()
for x in range(0, 1010, 2):
    if strength[x] > 0.05: cv2.circle(img, (x, int(cy[x])), 1, (0, 255, 0), -1)
cv2.rectangle(img, (330, 304), (990, 334), (255, 0, 255), 1); cv2.rectangle(img, (213, 190), (1067, 670), (0, 255, 255), 1)
cv2.imwrite("/work2/out/geo.jpg", img[150:480])
h = cv2.resize((act / act.max() * 255).astype(np.uint8), None, fx=1, fy=4, interpolation=cv2.INTER_NEAREST); cv2.imwrite("/work2/out/geo-act.jpg", h)
