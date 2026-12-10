# mouth.py OUT.json FILE... : per-frame mouth opening (inner-lip gap / face height) for clips or stills,
# and for clips the steadiest window of WIN frames (lowest peak gap, then lowest range).
import json, os, sys, numpy as np, cv2
P = "/work/src/Wan2.2/wan/modules/animate/preprocess"; sys.path.insert(0, P); cwd = os.getcwd(); os.chdir(P)
from pose2d import Pose2d
pose = Pose2d(checkpoint="/models/wow/Wan2.2-Animate-14B/process_checkpoint/pose2d/vitpose_h_wholebody.onnx", detector_checkpoint=None)
os.chdir(cwd); WIN = int(os.environ.get("WIN", 56)); res = {}
def gap(f):
    h, w = f.shape[:2]; k = np.array(pose([cv2.cvtColor(f, cv2.COLOR_BGR2RGB)])[0]["keypoints_face"])[1:, :2] * (w, h)
    fh = max(k[8, 1] - k[27, 1], 1); g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); eye = []
    for a, b in ((36, 42), (42, 48)):   # each eye, cropped relative to its landmarks so the patch follows the head
        e = k[a:b]; cx, cy = e.mean(0); hw = max((e[:, 0].max() - e[:, 0].min()) * 0.7, 4); hh = hw * 0.55
        p = g[max(int(cy - hh), 0):int(cy + hh), max(int(cx - hw), 0):int(cx + hw)]
        p = cv2.resize(p, (48, 26)).astype(np.float32) if p.size else np.zeros((26, 48), np.float32)
        eye.append((p - p.mean()) / (p.std() + 1e-6))
    eye = np.stack(eye)
    return float((k[66, 1] - k[62, 1]) / fh), float(fh), eye
for p in sys.argv[2:]:
    n = os.path.basename(p).rsplit(".", 1)[0]
    if p.endswith(".png"):
        g, fh, _ = gap(cv2.imread(p)); res[n] = {"gap": round(g, 4), "face_h": round(fh)}
    else:
        cap = cv2.VideoCapture(p); gs = []; fhs = []; es = []
        while True:
            ok, f = cap.read()
            if not ok: break
            g, fh, e = gap(f); gs.append(g); fhs.append(fh); es.append(e)
        gs = np.array(gs); es = np.array(es); best = None
        ncc = (es * es[:3].mean(0)).mean(axis=(1, 2, 3))   # similarity of each frame's eyes to the open eyes of the opening frames
        shut = ncc < 0.55
        for s in range(2, len(gs) - WIN + 1):
            w = gs[s:s + WIN]; sc = (int(shut[s:s + WIN].sum()), round(float(w.max() - w.min()), 3), float(w.max()))
            if best is None or sc < best[0]: best = (sc, s)
        res[n] = {"max": round(float(gs.max()), 4), "min": round(float(gs.min()), 4), "start": best[1], "win_shut": best[0][0], "shut_total": int(shut.sum()), "ncc_min": round(float(ncc.min()), 2), "shut_frames": [int(i) for i in np.nonzero(shut)[0]], "win_range": round(best[0][1], 4),
                  "win_max": round(best[0][2], 4), "face_h0": round(fhs[0]), "face_h1": round(fhs[-1]), "gaps": [round(float(x), 3) for x in gs]}
    print(n, {k: v for k, v in res[n].items() if k != "gaps"}, flush=True)
json.dump(res, open(sys.argv[1], "w"))
