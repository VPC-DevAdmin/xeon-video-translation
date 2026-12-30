"""Plate gate and poster frames for ten location tests from the pinned Seine F take.

Runs locally with PYTHONPATH=shared:experiments/scene_backgrounds/{seine_bridge,...}
See README for exact invocation. No inference or synthesis of the speaker.
"""

import json
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from compare import digest, reference, verify_file
from integration import camera
from seine_finish import soft_matte

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/review/ten-cities-01"
CONTROL = HERE.parent / "benchmark"
MATTE = (
    ROOT
    / "artifacts/review/scene-dec10/relight/environments/realism-comparison/method/original-alpha.mkv"
)
FRAMES = [0, 138, 300]
TICKS = [int((i + 0.5) * 25 / 24) for i in FRAMES]
# Nominal head centre, rail fraction, far field exposure, source crop from top.
VIEWS = [
    ("Tower Bridge", 1172, 0.59, 1.08, 0),
    ("Prague", 960, 0.55, 0.85, 0.012),
    ("Budapest", 900, 0.62, 1.0, 0),
    ("Porto", 768, 0.55, 1, 0),
    ("Edinburgh", 1152, 0.56, 1.14, 0),
    ("Concorde", 1152, 0.55, 1.24, 0),
    ("Trafalgar", 1200, 0.63, 0.92, 0),
    ("Vienna", 768, 0.54, 0.89, 0),
    ("Lisbon", 1152, 0.56, 0.83, 0),
    ("Berlin", 1132, 0.66, 1.08, 0),
]
H, W = 1080, 1920
ROWS = np.arange(H, dtype="f")[:, None]
YCOEF = np.array([0.2126, 0.7152, 0.0722], "f")


def decode(file, frames, filters, prefix):
    expr = "+".join(f"eq(n,{i})" for i in frames)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            file,
            "-vf",
            f"select='{expr}'" + filters,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "3",
            OUT / (prefix + "%d.png"),
        ],
        check=True,
    )


def read(path):
    return cv.imread(str(path))[:, :, ::-1].astype("f")


def write(path, rgb):
    assert cv.imwrite(
        str(path), np.clip(np.rint(rgb), 0, 255).astype(np.uint8)[:, :, ::-1]
    )


def blur(img, s):
    return cv.GaussianBlur(img, (0, 0), s)


def ramp(v, a, b):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def transform(i):
    z, dx, dy = camera(TICKS[i] / 25)
    mat = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
    mat[:, 2] += [dx, dy]
    return mat


def warp(img, i):
    return cv.warpAffine(
        img, transform(i), (W, H), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
    )


def foreground(i):
    # Use the actual 24 Hz camera output and registered 25 Hz coverage.
    src = read(OUT / f"src{i + 1}.png")
    raw = cv.imread(str(OUT / f"matte{i + 1}.png"), cv.IMREAD_GRAYSCALE)
    a = soft_matte(torch.from_numpy(raw[None]).float() / 255)[0].numpy()
    a = warp(a, i).clip(0, 1)
    # Avoid carrying the river into fractional coverage. Pull edge colour
    # from nearby opaque pixels, keeping every interior pixel untouched.
    core = ramp(a, 0.968, 0.999)
    rgb = blur(src * core[:, :, None], 2.8) / np.maximum(
        blur(core, 2.8)[:, :, None], 1e-5
    )
    rgba = np.dstack((src * core[:, :, None] + rgb * (1 - core[:, :, None]), a))
    return rgba


def optics(path, rail, gain, crop, *, lens=None):
    rgb = read(path)
    trim = round(rgb.shape[0] * crop)
    side = round(rgb.shape[1] * crop / 2)
    rgb = cv.resize(
        rgb[trim:, side : rgb.shape[1] - side], (W, H), interpolation=cv.INTER_CUBIC
    )
    rail = (rail - crop) / (1 - crop)
    r, _g, b = cv.split(rgb)
    y = rgb @ YCOEF
    # Use only actual bright warm sources in the plate for bloom.
    warm = ramp(r - b, 18, 66) * ramp(r, 143, 225)
    emit = warm * ramp(r, 191, 250)
    sat = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    base = (
        y[:, :, None]
        + (rgb - y[:, :, None]) * np.minimum(0.87, 50 / (sat + 1))[:, :, None]
    )
    base *= np.array([0.95, 0.994, 1.045], "f")
    base = base * (1 - warm[:, :, None]) + rgb * warm[:, :, None]
    # Hold broad bright skies near the reference value without clipping lamps.
    upper = ramp(y, 133, 180) * (1 - ramp(ROWS, 120, 290)) * (1 - warm)
    base *= (1 + upper * (189 / np.maximum(y, 1) - 1))[:, :, None]
    base *= (1 + (gain - 1) * (1 - upper) * (1 - ramp(ROWS, 330, 480)))[:, :, None]
    if path.stem == "C10b":
        # Open up the dark foliage while retaining the pale dusk sky.
        lift = np.interp(y, [0, 15, 28, 45, 90, 155, 255], [7, 29, 48, 60, 38, 0, 0])
        base += (lift * (1 - ramp(ROWS, 345, 565)))[:, :, None]
    lin = np.maximum(base / 255, 0) ** 2.2
    lin += emit[:, :, None] * np.array([4.6, 2.1, 0.72], "f")
    # Far skylines, intermediate water/road and nearest barrier. All the
    # layers are sampled from the same linear exposure, avoiding stacked blur.
    far = blur(lin, 5.7)
    mid = blur(lin, 3.65)
    near = blur(lin, 3.0)
    t = ramp(ROWS, 315, 510)[:, :, None]
    u = ramp(ROWS, rail * H - 28, rail * H + 9)[:, :, None]
    focused = ((1 - t) * far + t * mid) * (1 - u) + near * u
    detail_mask = None
    if lens is not None:
        focused = lens(lin, focused)
        if isinstance(focused, tuple):
            focused, detail_mask = focused
    focused += blur(emit, 13)[:, :, None] * np.array([0.83, 0.4, 0.12], "f")
    display = np.maximum(focused, 0) ** (1 / 2.2) * 255
    # Soft shoulder for clipped lamps.
    final = np.minimum(display, 209) + 40 * (
        1 - np.exp(-np.maximum(display - 209, 0) / 40)
    )

    # Keep the most conspicuous lamps from making hard points in the plate.
    for _ in range(3):
        y = final @ YCOEF
        power = np.sqrt(
            np.maximum(cv.boxFilter((y - blur(y, 1)) ** 2, -1, (25, 25)), 0)
        )
        weight = blur(ramp(power, 0.46, 0.86), 3)
        if detail_mask is not None:
            # Do not soften resolved architecture a second time.
            weight *= 1 - detail_mask
        final += weight[:, :, None] * (blur(final, 3.0) - final)
    y = final @ YCOEF
    peak = np.maximum(final.max(axis=2), 1)
    sat = (peak - final.min(axis=2)) / peak
    limit = 0.198 + 0.31 * ramp(
        final[:, :, 0] / np.maximum(final[:, :, 2], 1), 1.2, 1.6
    )
    weight = np.minimum(1, limit / np.maximum(sat, 0.001))
    return y[..., None] + weight[..., None] * (final - y[..., None])


def head_checks(plate, mask):
    y = plate @ YCOEF
    band = mask[108:355] > 0.5
    assert band.any(1).all()
    a = band.argmax(1)
    b = W - 1 - band[:, ::-1].argmax(1)
    l, r = [], []
    for j, (u, v) in enumerate(zip(a, b, strict=True)):
        l.append(y[j + 108, u - 65 : u - 5])
        r.append(y[j + 108, v + 5 : v + 65])
    # Sample flat 96px-wide side strips, consecutive vertical extent 30px.
    flat = 0
    for j in range(0, len(a) - 29, 5):
        u, v = a[j : j + 30].min(), b[j : j + 30].max()
        for x in (u - 96, v + 1):
            flat += int(y[j + 108 : j + 138, x : x + 96].std() < 4)
    return {
        "left": np.mean(l),
        "right": np.mean(r),
        "spread": np.std([l, r]),
        "flat_strips": flat,
    }


def check(plate):
    y = plate @ YCOEF
    res = y - blur(y, 1)
    local = cv.boxFilter(res**2, -1, (32, 32)) ** 0.5
    r, _g, b = cv.split(plate)
    keep = r < 1.2 * b
    return {
        "detail_sd": res.std(),
        "worst32": local.max(),
        "sky": np.percentile(y[:80], 85),
        "cool_sat_p95": np.percentile(
            cv.cvtColor(plate.astype("uint8"), cv.COLOR_RGB2HSV)[:, :, 1][keep], 95
        ),
        "base_rb": np.median(r[keep] / np.maximum(b[keep], 1)),
        "warm_pct": 100 * (~keep).mean(),
    }


def compose(plate, rgba, index):
    rgb, a = rgba[:, :, :3], rgba[:, :, 3:]
    # The source has its original sensor texture. Only the new plate needs grain.
    noise = np.random.default_rng(7819 + index).normal(0, 1.32, (H, W, 1)).astype("f")
    p = (plate + noise).clip(0, 255)
    linear = (p / 255) ** 2.2
    # Minimal local edge interaction in fractional coverage, no face changes.
    band = blur(a[:, :, 0], 2.4)[:, :, None]
    wrap = 0.065 * (1 - band) * (1 - a)
    color = rgb + (255 - rgb) * (plate / 255) * wrap
    out = 255 * (linear * (1 - a) + (color / 255) ** 2.2 * a) ** (1 / 2.2)
    assert np.max(np.abs(out[a[:, :, 0] == 1] - rgb[a[:, :, 0] == 1])) < 0.001
    return out


def main():
    torch.set_num_threads(4)
    cv.setNumThreads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((CONTROL / "seine-f.json").read_text())
    film = ROOT / manifest["delivery"]
    ref = reference(manifest, film)
    assert ref["profile"]["scale"] == 1 and ref["start"] == 437
    verify_file(
        MATTE, "65beda9b0f179906c94abc94b21ba627923acb105ff4aff615ca8ff0e7a0332c"
    )
    decode(film, FRAMES, ",scale=in_color_matrix=bt709:out_range=full", "src")
    decode(MATTE, [ref["start"] + t for t in TICKS], "", "matte")
    speakers = [foreground(i) for i in range(3)]
    report = {}
    for k, (name, x, rail, gain, crop) in enumerate(VIEWS, 1):
        key = f"C{k:02d}"
        path = HERE / (key + ("b.png" if k in {1, 3, 5, 6, 7, 10} else ".png"))
        fixed = optics(path, rail, gain, crop)
        row = dict(name=name, source=digest(path), x=x, **check(fixed), poses=[])
        for i, speaker in enumerate(speakers):
            shift = x - 910
            rgba = np.roll(speaker, shift, axis=1)
            plate = warp(fixed, i).clip(0, 255)
            row["poses"].append(head_checks(plate, rgba[:, :, 3]))
            if i == 0:
                write(OUT / f"{key}-plate.png", plate)
            result = compose(plate, rgba, i)
            write(OUT / f"{key}-{FRAMES[i]:03d}.png", result)
        report[key] = row
        print(
            key,
            name,
            *[
                round(float(v), 2)
                for v in [
                    row["detail_sd"],
                    row["worst32"],
                    row["sky"],
                    row["cool_sat_p95"],
                    row["base_rb"],
                    row["warm_pct"],
                    *row["poses"][0].values(),
                ]
            ],
            flush=True,
        )
    (OUT / "metrics.json").write_text(
        json.dumps(report, default=lambda n: round(float(n), 3), indent=2)
    )


if __name__ == "__main__":
    main()
