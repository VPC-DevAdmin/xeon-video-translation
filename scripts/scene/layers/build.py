# build.py : layered riverside plates from the good footage. s1 = still scene + looping water (no boat, no traffic);
# s2 = s1 + the boat crossing once at real speed; s3 = s2 + bridge traffic looped from the good 9.7 s.
import subprocess, cv2, numpy as np
F = np.load("/work2/layers/F.npy"); H, W = F.shape[1:3]; N = 155; T = 795
sky = F[:, :230, :1000].reshape(len(F), -1).mean(1); gain = (sky[:N].mean() / sky).astype(np.float32)
fr = lambda i: F[i].astype(np.float32) * gain[i]
G = np.stack([fr(i) for i in range(N)])
Gmean = G.mean(0); Tmed = np.median(G[::3], 0)
late = np.median(np.stack([fr(i) for i in range(270, 315, 2)]), 0); ref = np.median(G[100:155:2], 0); L = late.copy()
for ch in range(3):
    a = late[340:425, 480:600, ch]; b = ref[340:425, 480:600, ch]; L[..., ch] = (late[..., ch] - a.mean()) / (a.std() + 1e-6) * b.std() + b.mean()
lab = np.zeros((H, W), np.uint8)                      # 0 sky and buildings
lab[430:, :] = 3                                      # 3 balustrade, promenade, water seen through the balusters
lab[336:430, :990] = 2                                # 2 open water
lab[304:334, 330:990] = 4                             # 4 bridge traffic
lab[:430, 990:] = 1                                   # 1 trees, flags and lamps on the right
lab[312:430, :330] = 5; lab[336:430, 330:470] = 5   # 5 where the boat passes (kept below the bridge deck so bridge traffic stays in its own layer)
Wt = np.stack([cv2.GaussianBlur((lab == k).astype(np.float32), (0, 0), 8) for k in range(6)]); Wt /= Wt.sum(0); Wt = Wt[..., None]
m6 = np.zeros((H, W), np.float32); m6[300:330, 996:1090] = 1; m6 = cv2.GaussianBlur(m6, (0, 0), 3)[..., None]   # trees just right of the bridge held still: the source flashes car lights inside them
PC = {0: (119, 36), 1: (143, 12), 2: (131, 24), 3: (125, 30), 4: (143, 12)}
def loop(t, P, c):
    k = t % P
    if t >= P and k < c:
        w = (k + 1) / (c + 1); return w * G[k] + (1 - w) * G[P + k]
    return G[k]
def traffic(t, s=0, P=56, c=10):   # bridge traffic from the first 4 s of the first take only: paths there are straight; the hand-over to the second take reverses cars and the second take wobbles
    k = t % P
    if t >= P and k < c:
        w = (k + 1) / (c + 1); return w * G[s + k] + (1 - w) * G[s + P + k]
    return G[s + k]
SP = np.load("/work2/layers/sprites.npz"); rng = np.random.default_rng(5); CARS = []   # non-repeating bridge traffic: real car lights cut from the clean footage, each driven straight across once
for sgn, spd, lo, hi in ((1, 5.0, 20, 50), (-1, -3.0, 32, 85)):
    pool = [i for i in range(len(SP["v"])) if np.sign(SP["v"][i]) == sgn]; tt = -460.0
    while tt < T:
        tt += rng.uniform(lo, hi); CARS.append((tt, 300.0 if sgn > 0 else 1020.0, spd * rng.uniform(0.97, 1.03), int(rng.choice(pool))))
def cars(t):
    o = Tmed.copy()
    for tt, x0, v, i in CARS:
        x = x0 + v * (t - tt)
        if t < tt or x < 296 or x > 1024: continue
        y = np.polyval(SP["curve"], x) + SP["dy"][i]; xa, ya = int(np.floor(x)) - 24, int(np.floor(y)) - 13
        q = cv2.warpAffine(np.pad(SP["patch"][i], ((1, 1), (1, 1), (0, 0))), np.float32([[1, 0, x - np.floor(x)], [0, 1, y - np.floor(y)]]), (50, 28))
        o[ya - 1:ya + 27, xa - 1:xa + 49] += q
    return o
ramp = np.clip((np.arange(H) - 336) / 8.0, 0, 1).astype(np.float32)[:, None, None]
def synth(t):
    res = (loop(t, 131, 24) - Gmean) * ramp; o = L.copy(); o[:, :470] += res[:, 471:941][:, ::-1]; return o
enc = lambda n: subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", f"/work2/layers/{n}.mp4"], stdin=subprocess.PIPE)
E = [enc("s1"), enc("s2"), enc("s3")]
for t in range(T):
    parts = {k: loop(t, *PC[k]) for k in PC}; sy = synth(t)
    if t < 196: boat = fr(t)
    elif t < 220: w = (t - 195) / 25.0; boat = w * sy + (1 - w) * fr(t)
    else: boat = sy
    common = sum(Wt[k] * parts[k] for k in (0, 1, 2, 3))
    for e, left, traf in ((E[0], sy, Tmed), (E[1], boat, Tmed), (E[2], boat, cars(t))):
        e.stdin.write(np.clip((common + Wt[4] * traf + Wt[5] * left) * (1 - m6) + Tmed * m6, 0, 255).astype(np.uint8).tobytes())
for e in E: e.stdin.close(); e.wait()
print("built", T, "frames x3", flush=True)
