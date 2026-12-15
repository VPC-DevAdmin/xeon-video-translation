# comp.py FG.mp4 ALPHA.mkv BG_LOOP.mp4 OUT.mp4 MODE   (MODE: paste | graded | matched)
import sys

if __name__ == "__main__" and sys.argv[5:6] == ["matched"]:
    if __package__:
        from .matched import main
    else:
        from matched import main
    main(sys.argv[1:5] + sys.argv[6:])
    sys.exit(0)

import subprocess, cv2, numpy as np, torch, torch.nn.functional as F
fgp, ap, bgp, out, mode = sys.argv[1:6]
dev = "cuda"
def blur(x, s):
    k = int(s * 6) | 1; g = torch.arange(k, device=dev) - k // 2; g = torch.exp(-g**2 / (2 * s * s)); g = (g / g.sum()).float()
    c = x.shape[1]; x = F.pad(x, (k // 2,) * 4, mode="replicate")
    x = F.conv2d(x, g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c); return F.conv2d(x, g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
def t(a): return torch.from_numpy(a).to(dev).float().div(255)
def lin(x): return x.clamp(0, 1) ** 2.2
def enc(x): return x.clamp(0, 1) ** (1 / 2.2)
fc, ac = cv2.VideoCapture(fgp), cv2.VideoCapture(ap)
bg = []; bc = cv2.VideoCapture(bgp)
while True:
    ok, f = bc.read()
    if not ok: break
    bg.append(f)
w, h, fps = int(fc.get(3)), int(fc.get(4)), fc.get(5)
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-i", fgp,
                       "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy", out], stdin=subprocess.PIPE)
# read all alphas first for a 3-frame temporal filter
al = []
while True:
    ok, a = ac.read()
    if not ok: break
    al.append(a[:, :, 0].copy())
stats = None; g = torch.Generator(device=dev).manual_seed(1); i = 0
while True:
    ok, f = fc.read()
    if not ok or i >= len(al): break
    fg = t(f).permute(2, 0, 1)[None]; b = t(bg[i % len(bg)]).permute(2, 0, 1)[None]
    a = t(al[i])[None, None]
    if mode == "graded":
        p, n = t(al[max(i - 1, 0)])[None, None], t(al[min(i + 1, len(al) - 1)])[None, None]
        still = ((p - n).abs() < 0.25).float()                      # only smooth where the edge is not moving fast
        a = a * (1 - still) + (0.25 * p + 0.5 * a + 0.25 * n) * still
        a = blur(a, 1.0); a = ((a - 0.12) / 0.80).clamp(0, 1)        # soften the stair-step and pull the edge in about a pixel
        # edge colour: replace wall-coloured fringe with colour spread out from the solid interior
        core = (a > 0.97).float(); spread = blur(fg * core, 6) / blur(core, 6).clamp_min(1e-3)
        m = ((0.97 - a) / 0.5).clamp(0, 1) * (blur(core, 6) > 0.02).float(); fg = fg * (1 - m) + spread * m
        # wall spill: near the outline, blue may not exceed the other two channels (frames are B,G,R)
        near = ((1 - blur((a > 0.5).float(), 22)) / 0.5).clamp(0, 1) * (a > 0.02).float() * (spread[:, 0:1] < spread[:, 1:3].mean(1, keepdim=True) * 1.08).float()
        lim = fg[:, 1:3].mean(1, keepdim=True) * 1.03; fg = torch.cat([torch.minimum(fg[:, 0:1], lim) * near + fg[:, 0:1] * (1 - near), fg[:, 1:3]], 1)
        # wall light on skin: where a pixel is skin-toned (red above green), blue may not exceed green
        skin = ((fg[:, 2:3] - fg[:, 1:2] - 0.02) / 0.05).clamp(0, 1) * (a > 0.5).float()
        fg = torch.cat([torch.minimum(fg[:, 0:1], fg[:, 1:2] * 0.88) * skin + fg[:, 0:1] * (1 - skin), fg[:, 1:3]], 1)
        fl, bl = lin(fg), lin(b)
        # colour: move the speaker part of the way toward the scene colour balance and level (scene stats smoothed over time)
        bm = bl.mean((2, 3), keepdim=True); wsum = a.sum().clamp_min(1); fm = (fl * a).sum((2, 3), keepdim=True) / wsum
        cur = torch.cat([bm, fm]); stats = cur if stats is None else 0.97 * stats + 0.03 * cur
        bm, fm = stats[0:1], stats[1:2]
        tint = (bm / bm.mean()) / (fm / fm.mean()); tint = tint ** 0.15; tint = tint / (tint * torch.tensor([0.0722, 0.7152, 0.2126], device=dev).view(1, 3, 1, 1)).sum()
        blk = bl.flatten(2).quantile(0.02, dim=2).mean() * 0.3; fl = fl * (1 - blk) + blk            # lift blacks toward scene haze
        # light wrap: scene light bleeding over the rim
        rim = (blur(1 - a, 6) * a).clamp(0, 1); fl = fl + blur(bl, 40) * rim * 0.28
        comp = fl * a + bl * (1 - a)
        o = enc(comp)
        amp = 0.024 - 0.014 * float(o.mean()); o = o + (torch.randn(1, 1, h, w, device=dev, generator=g) + 0.4 * torch.randn(1, 3, h, w, device=dev, generator=g)) * amp * (1 - (o.mean(1, keepdim=True) - 0.5).abs())  # shared grain
    else:
        o = fg * a + b * (1 - a)
    ff.stdin.write((o[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy().tobytes()); i += 1
ff.stdin.close(); ff.wait(); print("frames", i)
