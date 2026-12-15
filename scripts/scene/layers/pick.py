import numpy as np
F = np.load("/work2/layers/F.npy", mmap_mode="r"); B = np.asarray(F[:155, 304:334, 330:990]).astype(np.float32)
med = np.median(B, 0); act = np.abs(B - med).max(3)
print("car activity per frame (share of band pixels >40 from the empty bridge):", [round(float((act[i] > 40).mean() * 100), 1) for i in range(0, 155, 5)])
for lo, hi, name in ((75, 155, "x1"), (0, 75, "a")):
    best = []
    for P in range(40, hi - lo - 8):
        for c in (8, 12):
            for s in range(lo, hi - P - c + 1):
                d = np.mean([np.abs(B[s + k] - B[s + P + k]).mean() for k in range(c)]); best.append((d, s, P, c))
    best.sort(); print(name, [(round(float(d), 2), s, P, c) for d, s, P, c in best[:6]], "worst", round(float(best[-1][0]), 2))
