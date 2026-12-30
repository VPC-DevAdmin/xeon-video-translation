"""Local decoded-frame proofs. These estimates never replace the source renderer."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from wan18_study import SAMPLES, bank18, dark_gain18, receiver18

cv.setNumThreads(3)
torch.set_num_threads(3)


def read(p):
    a = cv.imread(str(p))
    assert a is not None and a.shape == (1080, 1920, 3), p
    return a


def levels(x):
    return np.rint(x).clip(0, 255).astype("uint8")


def gray(x):
    return cv.cvtColor(x, cv.COLOR_BGR2GRAY)


def ramp(x, a, b):
    t = ((x - a) / (b - a)).clip(0, 1)
    return t * t * (3 - 2 * t)


def linear(x):
    x = x.astype("f") / 255
    return np.where(x < 0.081, x / 4.5, ((x + 0.099) / 1.099) ** (1 / 0.45))


def display(x):
    return 255 * np.where(x < 0.018, 4.5 * x, 1.099 * x**0.45 - 0.099)


def blur(a, sigma):
    factor = max(1, int(sigma / 7))
    z = cv.resize(a, None, fx=1 / factor, fy=1 / factor, interpolation=cv.INTER_AREA)
    z = cv.GaussianBlur(z, (0, 0), sigma / factor, borderType=cv.BORDER_REPLICATE)
    return cv.resize(z, (1920, 1080))


def frames(path):
    src = cv.VideoCapture(str(path))
    assert src.get(5) == 24 and src.get(7) == 360
    out = {}
    for n in range(max(SAMPLES) + 1):
        assert src.grab()
        if n in SAMPLES:
            ok, out[n] = src.retrieve()
            assert ok
    src.release()
    return out


def ambient(base, old, city, a):
    # Reconstruct the inherited 3x3 ambient bounce at frontal incidence and
    # broad flare. The normal map and pre-tram buffers live on the worker.
    def bounce(image):
        def tint(region):
            c = linear(region).mean((0, 1), dtype="d")
            return (c / c.mean() - 1).clip(-0.35, 0.35)

        return 1 + 0.11 * (tint(image[:360, :640]) + tint(image[360:720, 1280:]))

    delta = display(linear(base) * bounce(city) / bounce(old)) - base
    delta += 0.05 * (1 - base / 255) * (blur(city.astype("f") - old, 150))
    return levels(base + a[..., None] * delta)


def preview(root):
    out = root / "study"
    out.mkdir(exist_ok=True)
    src = root.parent / "wan-b-17/study"
    photo = root.parent / "wan-b-16/photo-study"
    v11 = frames(root.parent.parent / "v11-motion/V11C/Budapest.mp4")
    v17 = frames(root.parent / "wan-b-17/Mix/Budapest.mp4")
    seine = frames(root.parent / "wan-b-13/SeineF-English.mp4")
    yy, xx = np.indices((1080, 1920), dtype="f")
    for n in SAMPLES:
        base = read(src / f"17Mix-{n}.png")
        assert np.array_equal(base, v17[n])
        mask = cv.imread(str(root / "proof" / f"17Mix-{n}.png"), 0)
        assert mask is not None
        a = cv.resize(mask, (1920, 1080)).astype("f") / 255
        a = blur(ramp(a, 0.12, 0.87), 1.3)
        # Use the matched grade pair to estimate removed Y, including tram occlusion.
        orig = read(photo / f"15Mix-{n}.png")
        graded = read(photo / f"16A-{n}.png")
        dy = blur(gray(orig.astype("f")) - gray(graded.astype("f")), 2.2)
        guard_face = blur(cv.dilate(a, np.ones((7, 7), "uint8")), 1.5)
        dy = dy.clip(0, 17) * ramp(dy, 0.8, 3) * (1 - guard_face)
        A = bank18((base.astype("f") + dy[..., None])[..., ::-1], base[..., ::-1])[
            ..., ::-1
        ]
        B = ambient(base, v11[n], v17[192 if n == 36 else n], a)
        # Attenuation ratios in scene-linear space. Only the stone receiver
        # is undone in this local comparison. Keep iron untouched.
        front = blur(
            cv.remap(
                a,
                940 + (xx - 978) / 1.14,
                510 + (yy - 562) / 1.14,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            ),
            56,
        )
        reverse = blur(
            cv.remap(
                a, xx + 78, yy - 56, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            ),
            57,
        )
        y = yy - 5
        existing = 0.15 * ramp(y + 0.032 * xx, 982, 994) * reverse
        revised = receiver18(
            torch.from_numpy(xx),
            torch.from_numpy(y),
            torch.from_numpy(front),
            torch.from_numpy(reverse),
            0,
        ).numpy()
        free = linear(base) / (1 - existing[..., None])
        off = levels(base + (display(free) - base) * (1 - a[..., None]))
        C = levels(
            base
            + (display(free * (1 - revised[..., None])) - base) * (1 - a[..., None])
        )
        # Scale the existing quiet high-frequency residual. Do not add white noise.
        g = gray(base.astype("f"))
        sensor = 1.09 + 0.28 * (1 - ramp(g / 255, 0.18, 0.63))
        guard = blur(cv.dilate(a, np.ones((31, 31), "uint8")), 4)
        gain = dark_gain18(torch.from_numpy(sensor), torch.from_numpy(guard)).numpy()
        residual = (g - blur(g, 1.1)).clip(-4.8, 4.8)
        D = levels(base + ((gain - 1) * residual)[..., None])
        mix = A.copy()
        mix[880:] = C[880:]
        for key, im in {
            "17Mix": base,
            "18A": A,
            "18B": B,
            "18C": C,
            "18D": D,
            "18Mix": mix,
            "SeineF": seine[n],
            "Off": off,
        }.items():
            assert cv.imwrite(
                str(out / f"{key}-{n}.png"), im, [cv.IMWRITE_PNG_COMPRESSION, 2]
            )
        print(n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    preview(parser.parse_args().folder)
