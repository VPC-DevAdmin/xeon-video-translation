import cv2, numpy as np
c = cv2.VideoCapture("/work2/layers/s3.mp4"); f = []
while len(f) < 330:
    ok, g = c.read()
    if not ok: break
    f.append(g[300:334, 330:1000])
B = np.stack(f).astype(np.float32); med = np.median(B, 0); D = np.abs(B - med).sum(3); idx = D.argmax(1)
K = np.take_along_axis(B, idx[:, None, :, None].repeat(3, 3), 1)[:, 0]; K = np.where((D.max(1) > 60)[..., None], K, K * 0.25)
K = cv2.resize(K.astype(np.uint8), (1340, 330 * 4), interpolation=cv2.INTER_NEAREST)
for t in range(0, 330, 16):
    cv2.line(K, (0, t * 4), (14, t * 4), (255, 255, 255), 1); cv2.putText(K, "%ds" % (t // 16), (16, t * 4 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
cv2.imwrite("/work2/out/kymo-s3f.jpg", K)
