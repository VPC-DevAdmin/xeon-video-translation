"""Budapest matched photographic study. All branches use the 16A plate and 15Mix face."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scene_render.finish import camera, linear
from seine_finish import edge_width, gaussian, smooth
from treatment import digest, position

from wan14_presenter import Integration14
from wan16_scene import ramp

PARENT17 = "NearTram-B-wan16A"
TRIALS17 = {
    "A": "body transition and bounded wrap",
    "B": "directional wool return and half sky tint on crown",
    "C": "tracked face and hand exposure",
    "D": "palace, bridge and quay emitters",
    "E": "fragmented bank return through open water",
    "F": "motion-limited crown and knit detail",
    "Mix": "combined A through F",
}


def parent17(key, previous):
    assert key in TRIALS17
    root = Path("../cities-motion-" + PARENT17)
    parent = json.loads((root / "Budapest.scene.json").read_text())
    assert parent["treatment"]["name"] == PARENT17
    assert parent["treatment"]["baseline"] == previous["treatment"]["name"]
    for field in (
        "analysis",
        "profile",
        "plate_sha256",
        "depth_sha256",
        "start",
        "plate_start",
        "detail",
        "restoration",
        "windows",
    ):
        assert parent[field] == previous[field], field
    for name, sha in parent["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in ("motion_near.py", "trial.txt"):
            assert digest(name) == sha, name
    return parent


class Plate17:
    def __init__(self, key):
        self.emit = key in ("D", "Mix")
        self.reflect = key in ("E", "Mix")
        if self.emit:
            y, x = np.ogrid[:540, :1920]

            def zone(x0, x1, y0, y1, w=25):
                return (
                    ramp(x, x0 - w, x0)
                    * (1 - ramp(x, x1, x1 + w))
                    * ramp(y, y0 - w, y0)
                    * (1 - ramp(y, y1, y1 + w))
                ).astype("f")

            palace = zone(-30, 540, 128, 244)
            quay = zone(-30, 1040, 435, 506, 22)
            tower = zone(1604, 1880, 146, 396)
            span = zone(1090, 1920, 265, 429)
            cap = tower * (1 - ramp(y, 172, 224))
            self.exposure = (
                0.51 * palace
                + 0.98 * quay
                + np.maximum(0.34 * span, 0.32 * tower)
                + 0.12 * cap
                + 0.25 * zone(1280, 1544, 275, 372, 30)
            ).astype("f")
            self.ambient = palace * 0.21 + tower * 0.05 + quay * 0.115
        if self.reflect:
            from wan13_water import Band, transmission

            self.open = transmission()
            self.y, self.x = np.indices(self.open.shape, dtype="f")
            scale = (1 + 2 * np.clip((self.y[:, :1] - 15) / 160, 0, 1)) / 3
            self.bands = [
                Band(self.x, self.y, scale, *p)
                for p in [(3.2, 0.55, 1301), (1.65, 0.255, 1302), (0.94, 0.145, 1303)]
            ]
            self.last = -1

    def lights(self, plate):
        src = plate[:540].astype("f")
        r, g, b = cv.split(src)
        # Separate the floodlit stone from dark mortar. Use a continuous
        # shoulder for emitters, preserving real highlights above the knee.
        warm = ramp(r - b, 4, 49) * ramp(g, 88, 153)
        field = cv.GaussianBlur(warm, (0, 0), 5)
        ev = self.exposure * (0.77 * warm + 0.23 * field) + self.ambient * ramp(
            g, 76, 122
        )
        added = src * np.expm1(ev[..., None] * (np.log(2) / 2.2))
        room = np.maximum(1, 255 - src)
        plate[:540] = (
            np.rint(src + added / (1 + (added / room) ** 3) ** (1 / 3))
            .clip(0, 255)
            .astype("uint8")
        )

    def river(self, plate, n):
        from wan13_water import BAND, blur, lookup, projections

        if n != self.last:
            assert n == self.last + 1
            self.last = n
            x, y = self.x, self.y
            # Use the current unobscured bank, including traffic. Long vertical
            # scatter carries quay lamps above their mirror point at grazing incidence.
            bank = plate[:554].astype("f")
            _, paths = projections(bank, x, y)
            r, g, b = cv.split(bank)
            yy = np.arange(len(bank), dtype="f")[:, None]
            sources = (
                ramp(r - b, 25, 73)
                * ramp(g, 116, 188)
                * ramp(yy, 383, 423)
                * (1 - ramp(yy, 509, 532))
            )
            line = blur(sources.sum(0, keepdims=True), 9, 1)
            tail = (1 - np.exp(-line / 4.6)) * (1 - 0.46 * ramp(x, 1030, 1290))
            a, b, c = [layer.at(n / 24) for layer in self.bands]
            slope = 0.62 * a + 0.68 * b + 0.39 * c
            offset = x + (6 + 7 * ramp(y, 9, 187)) * np.tanh(0.86 * b + 0.47 * c)
            energy = lookup(0.46 * paths + 0.89 * tail, offset, y + 6 * np.tanh(slope))
            facets = ramp(0.77 * b + 0.43 * c + 0.27 * a, -0.39, 1.43)
            # Distant quay light is vertically compressed. Compensate for
            # its smaller projected footprint, rolling off downriver paths
            # with depth. Under the span retain intermittent peaks, leaving
            # unlit water cool between them.
            near = ramp(y, 46, 115)
            bridge = ramp(x, 1030, 1290)
            spread = (1.45 - 0.83 * near) * (1 - bridge) + bridge * (0.92 + 0.08 * near)
            floor = 0.035 * (1 - bridge)
            response = facets ** (2 + 1.7 * bridge * (1 - near))
            light = blur(energy * spread * (floor + response), 2.9, 1.65)
            self.delta = (
                self.open[..., None] * light[..., None] * np.float32([164, 102, 29])
            )
        plate[BAND] = np.rint(plate[BAND] + self.delta).clip(0, 255).astype("uint8")

    def __call__(self, plate, n):
        if not (self.emit or self.reflect):
            return plate
        plate = plate.copy()
        if self.emit:
            self.lights(plate)
        if self.reflect:
            self.river(plate, n)
        return plate


class Study17:
    def enabled(self, key):
        return self.trial17 in (key, "Mix")

    def configure_room(self):
        super().configure_room()
        if self.enabled("C"):
            self.strengths = (0.38, 0.78, 0.82)

    def refine_alpha(self, source, alpha):
        if not self.enabled("A"):
            return super().refine_alpha(source, alpha)
        # Replace the optional 14D feather. Keep the underlying source matte,
        # moving fingers and independent hair treatment.
        a = super(Integration14, self).refine_alpha(source, alpha)
        hair = (1 - smooth(self.yy, 159, 244)) * (
            1 - smooth(source.mean(0, keepdim=True), 0.2, 0.45)
        )
        stable = 1 - self.history.motion
        body = a + 0.99 * stable * a * (1 - a) * (2 * a - 1)
        softened = torch.lerp(gaussian(body, 0.5), gaussian(a, 2), hair)
        a = torch.lerp(a, softened, 0.42 + 0.58 * stable).clamp(0, 1)
        self.final_width = edge_width(a)
        return a

    def optical_wrap(self, fg, a, bg, local, original):
        if not self.enabled("A"):
            return super().optical_wrap(fg, a, bg, local, original)
        spread = (gaussian(1 - a, 1.65) * 2).clamp(0, 1)
        gain = 0.06 + 0.012 * smooth(
            (local * self.weights).sum(0, keepdim=True), 0.05, 0.32
        )
        return fg + spread * gain * (local - fg).clamp_min(0)

    def light(self, rgb, a, bg, normals, spill, original, s):
        fg = super().light(rgb, a, bg, normals, spill, original, s)
        if self.trial17 in ("A", "D", "E"):
            return fg
        x, y = self.xx, self.yy
        out = camera(fg)
        luminance = (out * self.weights).sum(0, keepdim=True)
        low = gaussian(luminance, 6, 2)
        wool = (
            smooth(y, 396, 465)
            * (1 - smooth(low, 0.21, 0.35))
            * (1 - smooth(s.skin, 0.04, 0.27))
        )
        crown = (1 - smooth(y, 153, 203)) * s.hair
        if self.enabled("B"):
            # Trim the total diffuse return in broad planes, leaving the edge
            # response, deepest folds, lanyard and hardware out of the shoulder field.
            shoulder = smooth(abs(x - 927), 116, 198) * (1 - smooth(y, 554, 679))
            trim = 0.50 - 0.34 * smooth(x, 748, 1082)
            amount = (1.85 + shoulder * (19.5 * trim - 1.85)) * smooth(
                low, 24 / 255, 31 / 255
            )
            weight = (
                wool
                * smooth(a, 0.7, 0.98)
                * smooth(abs(x - 927), 86, 155)
                * (1 - smooth(y, 635, 724))
            )
            out = out - weight * amount / 255
            fg = linear(out.clamp(0, 1))
            fg = fg + crown * smooth(a, 0.48, 0.94) * fg.new_tensor(
                [-0.00095, 0.00115, 0.0055]
            )[:, None, None] * (1 - 0.24 * (self.shade if self.active else 0))
            out = camera(fg.clamp(0, 1))
        if self.enabled("C"):
            # Restrict the extra diffuse gain to the outer cheek below the eye
            # and to exposed hands. The primary key uses Face15's moving holdouts.
            cx, cy = position(self)
            cheek = 1 - smooth(
                ((x - cx - 280) / 44) ** 2 + ((y - cy - 266) / 33) ** 2, 0.08, 1
            )
            hands = (
                smooth(y, 735, 824)
                * smooth(low, 0.19, 0.37)
                * (1 - smooth(low, 0.59, 0.76))
            )
            fill = (
                (4.9 * cheek + 4.1 * hands)
                * smooth(s.skin, 0.05, 0.55)
                * smooth(a, 0.88, 0.99)
            )
            out = out + fill / 255
        if self.enabled("F"):
            inner = smooth(gaussian(a, 1.25), 0.965, 0.998)
            material = (crown + wool * smooth(s.cloth, 0.05, 0.42)).clamp(0, 1)
            conf = inner * material * (1 - 0.85 * self.history.motion)
            residual = luminance - gaussian(luminance, 1.05)
            gain = 0.40 * conf * smooth(residual.abs(), 0.002, 0.008)
            out = out + gain * residual.clamp(-0.047, 0.047)
        return linear(out.clamp(0, 1))
