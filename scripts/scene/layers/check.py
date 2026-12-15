import cv2, numpy as np
for s in ("s1", "s2", "s3"):
    c = cv2.VideoCapture(f"/work2/layers/{s}.mp4"); f = []
    while True:
        ok, g = c.read()
        if not ok: break
        f.append(cv2.resize(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), (480, 270)).astype(np.float32))
    f = np.stack(f); d = np.abs(np.diff(f, axis=0)).mean((1, 2)); j = int(d.argmax())
    side = np.concatenate([f[:, 70:165, 80:160], f[:, 70:165, 320:400]], 2)   # the parts of the scene visible either side of the speaker
    r = {P: np.abs(side[320:-P] - side[320 + P:]).mean() for P in range(60, 320)}; best = min(r, key=r.get); med = np.median(list(r.values()))
    med0 = f.mean(0); br = f[:, 106:126, 125:370] - np.median(f[:, 106:126, 125:370], 0)
    cc = [np.corrcoef(br[i].ravel(), br[i + 1].ravel())[0, 1] for i in range(len(br) - 1)]
    print(s, "frames", len(f), "| largest frame change %.2f at %.1fs vs median %.2f | whole-view repeat: best match every %.1fs, error %.2f vs typical %.2f | bridge continuity mean %.2f min-per-second %.2f" % (d.max(), j / 16, np.median(d), best / 16, r[best], med, np.nanmean(cc), min(np.nanmean(cc[i:i + 16]) for i in range(0, len(cc) - 16, 16))), flush=True)
