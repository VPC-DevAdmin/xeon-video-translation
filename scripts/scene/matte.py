# matte.py IN.mp4 OUT_alpha.mkv : per-frame BEN3 alpha, written as a lossless grey video.
import sys, time, subprocess, cv2, numpy as np, torch
sys.path.insert(0, "/work2/models/BEN3")
from PIL import Image
from ben3 import BEN3
src, out = sys.argv[1], sys.argv[2]
m = BEN3("/work2/models/BEN3/ben3.safetensors", device="cuda")
cap = cv2.VideoCapture(src); w = int(cap.get(3)); h = int(cap.get(4)); fps = cap.get(5)
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                       "-c:v", "ffv1", out], stdin=subprocess.PIPE)
t = time.time(); n = 0; buf = []
def flush():
    global n
    if not buf: return
    _, masks = m.inference(buf)
    for k in masks: ff.stdin.write(np.asarray(k.convert("L")).tobytes()); n += 1
    buf.clear()
while True:
    ok, f = cap.read()
    if not ok: break
    buf.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    if len(buf) == 8: flush()
flush(); ff.stdin.close(); ff.wait()
print("frames", n, "seconds", round(time.time() - t, 1), "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 1))
