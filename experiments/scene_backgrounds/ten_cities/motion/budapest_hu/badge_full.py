"""Extend the approved paper-position track using Parth's native badge logo."""

from crop import COUNT, SOURCE, Path, cv, json, np, reader

base = Path("../cities-motion-NearTram-B-wan26B")
old = json.loads(Path("../london-e5-v25/V25.scene.json").read_text())["profile"]
ref = (np.load(base / "badge.npy") - [old["x"], old["y"]]) / old["scale"]
x, y = np.rint(ref[34]).astype(int)
print("anchor", x, y)
with reader(SOURCE, 471, source=True) as read:
    template = cv.cvtColor(read()[y - 56 : y - 5, x - 53 : x + 9], cv.COLOR_RGB2GRAY)
samples = []
with reader(SOURCE, source=True) as read:
    for i in range(COUNT):
        a = cv.cvtColor(read()[y - 120 : y + 67, x - 150 : x + 110], cv.COLOR_RGB2GRAY)
        _, score, _, (u, v) = cv.minMaxLoc(
            cv.matchTemplate(a, template, cv.TM_CCOEFF_NORMED)
        )
        samples.append((x - 97 + u, y - 64 + v, score))
points = np.array(samples)
valid = (
    (points[:, 2] > 0.52) & (abs(points[:, 0] - x) < 63) & (abs(points[:, 1] - y) < 30)
)
print("matched", valid.sum(), points[valid, :2].min(0), points[valid, :2].max(0))
assert valid.sum() > 180
result = np.stack(
    [
        np.interp(np.arange(COUNT), np.flatnonzero(valid), p[valid])
        for p in points[:, :2].T
    ],
    1,
)
result = np.median(
    np.lib.stride_tricks.sliding_window_view(
        np.pad(result, ((2, 2), (0, 0)), mode="edge"), 5, axis=0
    ),
    2,
)
print("median deviation vs reference", np.median(abs(result[437:812] - ref), 0))
np.save("badge.npy", result.astype("f"))
