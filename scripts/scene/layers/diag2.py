import cv2, numpy as np
c = cv2.VideoCapture("/work2/layers/s3.mp4"); f = []
while True:
    ok, g = c.read()
    if not ok: break
    f.append(g)
rows = []
for i in range(518, 536):
    r = cv2.resize(f[i][292:332, 940:1090], None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)
    cv2.putText(r, "t%d %.2fs" % (i, i / 16), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2); rows.append(r)
cv2.imwrite("/work2/out/diag-e.jpg", np.concatenate([np.concatenate(rows[:9], 0), np.concatenate(rows[9:], 0)], 1))
f = np.stack(f[429:572]).astype(np.float32); m = np.median(f, 0)
d = np.abs(f - m).max(3)[:, 292:332, 990:1090]
print("frames (loop phase) with a bright moving thing right of x=990:", [(k, int(d[k].max())) for k in range(143) if d[k].max() > 45])
