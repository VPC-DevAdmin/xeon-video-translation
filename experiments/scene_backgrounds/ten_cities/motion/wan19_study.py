"""Still-only Budapest 19. Replace the far-field contribution on the approved plate."""

import importlib.util
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from treatment import digest

import wan11_city as original
from cities import H, W, blur, ramp
from korzo_camera import PLACEMENTS, sample
from wan10_city import ASSETS, SIGMA, correction

PARENT19 = "NearTram-B-wan18Mix"
SAMPLES = (96, 192, 300)
TRIALS = {
    "Control": (SIGMA, 0.0),
    "A": (2.35, 0.0),
    "B": (SIGMA, 0.15),
    "C": (2.20, 0.08),
}


def parent19(previous):
    root = Path("../cities-motion-" + PARENT19)
    ref = json.loads((root / "Budapest.scene.json").read_text())
    assert ref["treatment"]["name"] == PARENT19 and ref["profile"]["scale"] == 1
    assert ref["treatment"]["baseline"] == previous["treatment"]["name"]
    for k in (
        "profile",
        "analysis",
        "start",
        "windows",
        "restoration",
        "plate_sha256",
        "depth_sha256",
    ):
        assert ref[k] == previous[k], k
    for name, sha in ref["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in ("motion_near.py", "trial.txt", "wan18_study.py"):
            assert digest(name) == sha, name
    return ref


def compress(src, amount):
    """Attenuate one architectural band in log luminance. Keep chroma and emitter cores."""
    if not amount:
        return src
    r, g, b = cv.split(src)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    sky = ramp(b - r, 0.04, 0.11) * ramp(y, 0.20, 0.36)
    immune = np.maximum(sky, ramp(r - b, 0.05, 0.22) * ramp(r, 0.19, 0.48))
    weight = (1 - immune) * (1 - ramp(y, 0.35, 0.60))
    # Normalized filtering keeps the glow of bright bulbs out of neighboring stone.
    log = np.log(np.maximum(0.003, y))

    def mean(radius):
        return blur(weight * log, radius) / np.maximum(blur(weight, radius), 1e-5)

    # 2x native grid. Remove neither the broad facade grade nor the finest detail.
    band = mean(1.8) - mean(9.0)
    change = -amount * weight * band
    # Conserve local energy in the affected material.
    gain = np.exp(change)
    residual = blur(y * (gain - 1), 24) / np.maximum(blur(y * weight, 24), 1e-5)
    return src * (gain - weight * residual.clip(-0.05, 0.05))[..., None]


class City:
    def __init__(self, sigma, contrast):
        # Traffic.change reads a module constant. Keep the original hashed
        # module and control untouched, including during concurrent renders.
        spec = importlib.util.spec_from_file_location("traffic19", original.__file__)
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
        model.SIGMA = sigma

        def lens(raw):
            src = model.dusk(raw, "ABCD")
            focused = blur(compress(src, contrast), 2 * sigma)
            # The visibility mask and car illumination use the same source in all trials.
            self.traffic = model.Traffic(src, focused)
            return focused

        self.still = correction("C", lens)[:625].copy()


class Study19:
    assets = (
        "wan19_study.py",
        "render_wan19.sh",
        "wan10_city.py",
        "wan11_city.py",
        *ASSETS,
    )

    def __init__(self, key):
        self.key = key
        sigma, contrast = TRIALS[key]
        self.params = {"sigma_native": sigma, "contrast_reduction": contrast}
        self.last = -1
        if key == "Control":
            return
        self.base = City(SIGMA, 0)
        self.new = City(sigma, contrast)
        self.delta = self.new.still - self.base.still
        y, x = np.indices((H, W), dtype="f")
        op = original.LENSES["V11C"]
        self.maps = PLACEMENTS[op.close].maps(x, y)[2]
        self.trans = (
            1 - (original.foreground(op) + original.collar_correction(op))[..., 3:]
        )
        self.lane = np.zeros((H, W, 3), "f")

    def traffic_change(self, n):
        return self.new.traffic.change(n)

    def __call__(self, plate, n):
        if self.key == "Control":
            return plate
        if n != self.last:
            assert n == self.last + 1
            self.last = n
            self.lane[original.TOP : original.END, original.LEFT :] = (
                self.traffic_change(n) - self.base.traffic.change(n)
            )
            field = sample(self.lane, self.maps) * self.trans
            self.deck = cv.resize(field, (1920, 1080), interpolation=cv.INTER_CUBIC)[
                364:516, 920:
            ].copy()
        # Cancel only the old radiance contribution. The registered land
        # coverage, including iron occlusion, is already in correction().
        out = plate.copy()
        top = plate[:625].astype(np.int16) + self.delta
        top[364:516, 920:] += np.rint(self.deck).astype(np.int16)
        out[:625] = top.clip(0, 255).astype(np.uint8)
        return out

    def verify(self):
        if self.key != "Control":
            assert self.last == 359 and self.base.traffic.log == self.new.traffic.log
            assert self.base.traffic.n == self.new.traffic.n == 360
