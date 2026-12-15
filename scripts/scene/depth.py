# depth.py SHARP_loop.mp4 OUT.npy : one distance map per fixed-camera scene (median frame, so passers-by drop out). Output: nearness 0..1.
import sys, cv2, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
src, out = sys.argv[1:3]; c = cv2.VideoCapture(src); fr = []; i = 0
while True:
    ok, f = c.read()
    if not ok: break
    if i % 8 == 0: fr.append(f)
    i += 1
med = np.median(fr, 0).astype(np.uint8); P = "/work2/models/DAv2S"
proc = AutoImageProcessor.from_pretrained(P); m = AutoModelForDepthEstimation.from_pretrained(P).cuda().eval()
with torch.no_grad(): d = m(**{k: v.cuda() for k, v in proc(images=Image.fromarray(cv2.cvtColor(med, cv2.COLOR_BGR2RGB)), return_tensors="pt").items()}).predicted_depth
d = torch.nn.functional.interpolate(d[None], size=med.shape[:2], mode="bicubic")[0, 0].cpu().numpy()
lo, hi = np.percentile(d, 1), np.percentile(d, 99.5); n = np.clip((d - lo) / (hi - lo), 0, 1).astype(np.float32)
np.save(out, n); cv2.imwrite(out.replace(".npy", ".jpg"), np.hstack([cv2.resize(med, (960, 540)), cv2.cvtColor(cv2.resize((n * 255).astype(np.uint8), (960, 540)), cv2.COLOR_GRAY2BGR)]))
print(out, "nearness median %.2f" % np.median(n))
