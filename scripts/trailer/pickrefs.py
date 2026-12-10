# pickrefs.py VIDEO OUTPREFIX : the closed-mouth, eyes-open, sharp frames of a talking video, at least 1 s apart.
import os, sys, numpy as np, cv2
P = "/work/src/Wan2.2/wan/modules/animate/preprocess"; sys.path.insert(0, P); cwd = os.getcwd(); os.chdir(P)
from pose2d import Pose2d
pose = Pose2d(checkpoint="/models/wow/Wan2.2-Animate-14B/process_checkpoint/pose2d/vitpose_h_wholebody.onnx", detector_checkpoint=None)
os.chdir(cwd); cap = cv2.VideoCapture(sys.argv[1]); rows = []; i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % 2 == 0:
        h, w = f.shape[:2]; k = np.array(pose([cv2.cvtColor(f, cv2.COLOR_BGR2RGB)])[0]["keypoints_face"])[1:, :2] * (w, h)
        fh = k[8, 1] - k[27, 1]; gap = (k[66, 1] - k[62, 1]) / fh; outer = (k[57, 1] - k[51, 1]) / fh
        eye = ((k[41, 1] - k[37, 1]) + (k[47, 1] - k[43, 1])) / 2 / fh
        x0, y0 = k.min(0).astype(int); x1, y1 = k.max(0).astype(int)
        sharp = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1], cv2.CV_64F).var()
        rows.append((i, gap, outer, eye, sharp))
    i += 1
r = np.array(rows); med_eye = np.median(r[:, 3]); med_sharp = np.median(r[:, 4])
ok = r[(r[:, 3] > 0.8 * med_eye) & (r[:, 4] > 0.7 * med_sharp)]
ok = ok[np.argsort(ok[:, 2] + ok[:, 1])]; picked = []
for row in ok:
    if all(abs(row[0] - p[0]) >= 30 for p in picked): picked.append(row)
    if len(picked) == 6: break
print("outer-lip height median %.3f min %.3f" % (np.median(r[:, 2]), r[:, 2].min()))
for n, p in enumerate(picked):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(p[0])); _, f = cap.read(); cv2.imwrite(f"{sys.argv[2]}-{n}.png", f)
    print(n, "frame", int(p[0]), "gap %.3f outer %.3f" % (p[1], p[2]))
