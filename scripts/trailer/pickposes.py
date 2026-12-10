# pickposes.py VIDEO OUTDIR : from a guided head-turn take, pick sharp closed-mouth frames at frontal, left and right turns, chin down/up and the final smirk.
import os, sys, json, numpy as np, cv2
P = "/work/src/Wan2.2/wan/modules/animate/preprocess"; sys.path.insert(0, P); cwd = os.getcwd(); os.chdir(P)
from pose2d import Pose2d
pose = Pose2d(checkpoint="/models/wow/Wan2.2-Animate-14B/process_checkpoint/pose2d/vitpose_h_wholebody.onnx", detector_checkpoint=None)
os.chdir(cwd); cap = cv2.VideoCapture(sys.argv[1]); os.makedirs(sys.argv[2], exist_ok=True); rows = []; i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % 2 == 0:
        h, w = f.shape[:2]; k = np.array(pose([cv2.cvtColor(f, cv2.COLOR_BGR2RGB)])[0]["keypoints_face"])[1:, :2] * (w, h)
        fw = k[16, 0] - k[0, 0]; fh = k[8, 1] - k[27, 1]
        yaw = (k[30, 0] - (k[0, 0] + k[16, 0]) / 2) / fw            # nose offset from the face centre: + = nose toward image right
        pitch = (k[30, 1] - (k[0, 1] + k[16, 1]) / 2) / fh           # nose height relative to the ears line
        outer = (k[57, 1] - k[51, 1]) / fh; gap = (k[66, 1] - k[62, 1]) / fh
        x0, y0 = np.maximum(k.min(0), 0).astype(int); x1, y1 = k.max(0).astype(int)
        sharp = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1], cv2.CV_64F).var()
        rows.append((i, yaw, pitch, outer + gap, sharp, fh))
    i += 1
r = np.array(rows); n = len(r); print("frames", i, "size", w, h, "face_h median", int(np.median(r[:, 5])))
print("yaw range %.3f..%.3f  pitch range %.3f..%.3f  mouth median %.3f min %.3f" % (r[:, 1].min(), r[:, 1].max(), r[:, 2].min(), r[:, 2].max(), np.median(r[:, 3]), r[:, 3].min()))
closed = r[:, 3] < np.percentile(r[:, 3], 60); sh = r[:, 4] / np.median(r[:, 4])
def best(mask, key, name):
    idx = np.nonzero(mask & closed)[0]
    if len(idx) == 0: idx = np.nonzero(mask)[0]
    if len(idx) == 0: print(name, "none"); return
    j = idx[np.argmax(key[idx] + 0.3 * sh[idx])]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(r[j, 0])); _, f = cap.read(); cv2.imwrite(f"{sys.argv[2]}/{name}.png", f)
    print(name, "frame", int(r[j, 0]), "t=%.1fs yaw %.3f pitch %.3f mouth %.3f sharp %.2f" % (r[j, 0] / cap.get(cv2.CAP_PROP_FPS), r[j, 1], r[j, 2], r[j, 3], sh[j]))
yaw, pitch = r[:, 1], r[:, 2]; y0 = np.median(yaw[: max(n // 8, 3)]); p0 = np.median(pitch[: max(n // 8, 3)]); t = np.arange(n) / n
ymax, ymin = yaw.max() - y0, yaw.min() - y0
front = np.abs(yaw - y0) < 0.03
best(front & (np.abs(pitch - p0) < 0.03) & (t < 0.3), -np.abs(yaw - y0) * 10, "front")
best(yaw - y0 > 0.85 * ymax, np.zeros(n), "turnA-full"); best(np.abs(yaw - y0 - 0.5 * ymax) < 0.12 * abs(ymax), np.zeros(n), "turnA-half")
best(yaw - y0 < 0.85 * ymin, np.zeros(n), "turnB-full"); best(np.abs(yaw - y0 - 0.5 * ymin) < 0.12 * abs(ymin), np.zeros(n), "turnB-half")
best(front & (pitch - p0 > 0.6 * (pitch.max() - p0)), np.zeros(n), "chin-down"); best(front & (pitch - p0 < 0.6 * (pitch.min() - p0)), np.zeros(n), "chin-up")
best(front & (t > 0.85), np.zeros(n), "smirk")
json.dump([[float(x) for x in row] for row in r], open(f"{sys.argv[2]}/track.json", "w"))
