import cv2, numpy as np, sys
c = cv2.VideoCapture("/work2/layers/s3.mp4"); f = []
while True:
    ok, g = c.read()
    if not ok: break
    f.append(g)
a, b, st = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
x0, x1, y0, y1 = 760, 1080, 285, 350
rows = []
for i in range(a, b, st):
    r = cv2.resize(f[i][y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    cv2.line(r, ((990 - x0) * 4, 0), ((990 - x0) * 4, 12), (0, 0, 255), 2)
    cv2.putText(r, "t%d %.2fs k143=%d" % (i, i / 16, i % 143), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2); rows.append(r)
cv2.imwrite("/work2/out/" + sys.argv[4], np.concatenate(rows, 0))
