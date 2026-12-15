import cv2, numpy as np
F = np.load("/work2/layers/F.npy", mmap_mode="r"); B = np.asarray(F[:155, 300:334, 330:1000]).astype(np.float32)
med = np.median(B, 0); D = np.abs(B - med).sum(3)            # how far each pixel is from the empty bridge
idx = D.argmax(1)                                            # per frame and column: the row where the car light is strongest
K = np.take_along_axis(B, idx[:, None, :, None].repeat(3, 3), 1)[:, 0]   # frame x column x colour
K = np.where((D.max(1) > 60)[..., None], K, K * 0.25)
K = cv2.resize(K.astype(np.uint8), (670 * 2, 155 * 8), interpolation=cv2.INTER_NEAREST)
for t in range(0, 155, 10):
    cv2.line(K, (0, t * 8), (14, t * 8), (255, 255, 255), 1); cv2.putText(K, str(t), (16, t * 8 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
cv2.line(K, (0, 75 * 8), (1340, 75 * 8), (0, 255, 0), 1)
cv2.imwrite("/work2/out/kymo.jpg", K)
