# soft3.py SHARP_loop.mp4 NEARNESS.npy REF_loop.mp4 OUT_loop.mp4 RMAX : lens blur that grows with distance behind the speaker
# (disc blur in linear light; nearest scene content stays close to sharp, farthest gets RMAX px), evened across the loop,
# then held to the level, contrast and colour strength of the reference scene.
import sys, subprocess, cv2, numpy as np, torch, torch.nn.functional as F
src, npy, ref, out, rmax = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]); dev = "cuda"
def frames(p):
    c = cv2.VideoCapture(p); r = []
    while True:
        ok, f = c.read()
        if not ok: break
        r.append(f)
    return r
near = torch.from_numpy(np.load(npy)).to(dev); near = F.avg_pool2d(near[None, None], 9, 1, 4)[0, 0]
R = [0, 2, 4, 6, 8, 10, 12, 14, 17, 20, 24]
def disc(r):
    k = np.zeros((2 * r + 1,) * 2, np.float32); cv2.circle(k, (r, r), r, 1, -1); return torch.from_numpy(k / k.sum()).to(dev)
K = [None] + [disc(r) for r in R[1:]]
def stack(f):
    l = (torch.from_numpy(f).to(dev).float() / 255).permute(2, 0, 1)[None] ** 2.2; s = [l]
    for r, k in zip(R[1:], K[1:]): s.append(F.conv2d(F.pad(l, (r,) * 4, mode="reflect"), k[None, None].repeat(3, 1, 1, 1), groups=3))
    return torch.cat(s)                                        # [len(R),3,H,W] linear
Rt = torch.tensor(R, device=dev, dtype=torch.float32)
def pick(s, g):
    rad = ((1 - near) * rmax * g).clamp(0, R[-1] - 0.01); i = torch.bucketize(rad, Rt, right=True) - 1; w = (rad - Rt[i]) / (Rt[i + 1] - Rt[i])
    a = torch.gather(s, 0, i[None, None].expand(1, 3, -1, -1))[0]; b = torch.gather(s, 0, (i + 1)[None, None].expand(1, 3, -1, -1))[0]
    return ((a * (1 - w) + b * w).clamp(0, 1) ** (1 / 2.2) * 255).permute(1, 2, 0)
def med(t):
    g = (t @ torch.tensor([0.114, 0.587, 0.299], device=dev))[None, None]
    def gb(x, s):
        n = int(s * 3); k = torch.exp(-torch.arange(-n, n + 1, device=dev).float() ** 2 / (2 * s * s)); k /= k.sum()
        x = F.conv2d(F.pad(x, (n, n, 0, 0), mode="reflect"), k.view(1, 1, 1, -1)); return F.conv2d(F.pad(x, (0, 0, n, n), mode="reflect"), k.view(1, 1, -1, 1))
    return float((gb(g, 3) - gb(g, 8)).abs().mean())
raw = frames(src); h, w = raw[0].shape[:2]
m1 = np.array([med(pick(stack(f), 1.0)) for f in raw]); tgt = np.median(m1[10:115]); gs = []
for f, v in zip(raw, m1):            # frames with more detail than the first half get slightly more blur
    if v <= tgt * 1.01: gs.append(1.0); continue
    s = stack(f); lo, hi = 1.0, 1.7
    for _ in range(6):
        x = (lo + hi) / 2
        if med(pick(s, x)) > tgt: lo = x
        else: hi = x
    gs.append(hi)
gs = np.array(gs); k5 = np.array([1, 2, 3, 2, 1]) / 9.0; gs = sum(k5[j] * np.roll(gs, 2 - j) for j in range(5))
print("blur scale every 10th:", " ".join("%.2f" % v for v in gs[::10]))
fr = [pick(stack(f), g).cpu().numpy() for f, g in zip(raw, gs)]
Y = np.array([0.114, 0.587, 0.299], np.float32)
def chroma(fs): return float(np.median([(f.astype(np.float32) - (f.astype(np.float32) @ Y)[..., None]).std() for f in fs]))
k7 = np.zeros((15, 15), np.float32); cv2.circle(k7, (7, 7), 7, 1, -1); k7 /= k7.sum()
rf = frames(ref)[10:115]; tm = np.median([f.reshape(-1, 3).mean(0) for f in rf], 0); ts = np.median([cv2.filter2D(f, -1, k7).reshape(-1, 3).std(0) for f in rf], 0)
mu = np.array([f.reshape(-1, 3).mean(0) for f in fr]); sd = np.array([f.reshape(-1, 3).std(0) for f in fr])
kk = np.array([0.25, 0.5, 0.25]); sm = lambda x: sum(kk[j] * np.roll(x, 1 - j, axis=0) for j in range(3)); mu, sd = sm(mu), sm(sd)
lev = lambda i, f: np.clip((f - mu[i]) * (ts / sd[i]) + tm, 0, 255)
SAT = min(1.0, chroma(rf[::10]) / chroma([lev(i, fr[i]) for i in range(0, len(fr), 25)])) * 0.95
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "-",
                       "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
y = []; mm = []
for i, f in enumerate(fr):
    o = lev(i, f); yy = o @ Y; o = np.clip(yy[..., None] + (o - yy[..., None]) * SAT + 0.5, 0, 255).astype(np.uint8)
    y.append(o.mean()); mm.append(med(torch.from_numpy(o).to(dev).float())); ff.stdin.write(o.tobytes())
ff.stdin.close(); ff.wait(); y = np.array(y); mm = np.array(mm)
print(out, "colour scale %.2f | luma min %.1f max %.1f largest step %.2f wrap %.2f | detail first half %.2f second half %.2f frame0 %.2f" % (SAT, y.min(), y.max(), np.abs(np.diff(y)).max(), abs(y[0] - y[-1]), mm[10:115].mean(), mm[135:240].mean(), mm[0]))
