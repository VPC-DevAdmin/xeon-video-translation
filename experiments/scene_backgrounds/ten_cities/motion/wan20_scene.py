"""Budapest 20. Far-bank changes behind the existing tram, optics and presenter."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from treatment import digest

from cities import blur, ramp
from wan11_city import END, LEFT, TOP, W, response, road, taxi
from wan19_study import TRIALS, Study19

PARENT20 = "NearTram-B-wan19A"
TESTS = {"Control": "", "A": "A", "B": "B", "C": "C", "Mix": "ABC"}

# Lit groups in the registered 1080p background before the final camera.
# Each has its own non-repeating exposure excursion, with staggered eases.
# x, y, falloff radii, start, onset, hold, recovery, linear gain change.
ROOMS = [
    (86, 216, 20, 17, 2.72, 0.71, 0.37, 1.18, -0.32),
    (644, 134, 18, 12, 3.52, 1.15, 1.33, 1.76, -0.39),
    (468, 216, 30, 24, 4.35, 0.84, 0.28, 0.93, -0.26),
    (1396, 350, 19, 14, 5.01, 1.07, 1.91, 1.24, -0.44),
    (236, 220, 22, 21, 6.07, 0.78, 0.39, 1.12, -0.32),
    (580, 217, 28, 19, 7.26, 0.94, 0.16, 1.51, -0.38),
    (687, 134, 17, 13, 8.35, 1.24, 3.4, 2.32, -0.42),
    (1433, 350, 18, 14, 9.46, 0.8, 0.31, 1.15, -0.38),
    (47, 215, 18, 18, 10.24, 1.38, 1.62, 2.4, -0.31),
    (330, 220, 28, 21, 11.3, 1.15, 0.40, 1.53, -0.29),
    (502, 221, 17, 18, 12.47, 0.8, 0.21, 1.05, -0.37),
    (1396, 350, 14, 12, 13.26, 1.17, 2.8, 1.09, -0.36),
]
# Additional passes halfway between the original vehicles, in ground time.
EXTRA = (
    (1, (-11.5, -4.7, 1.72, 7.25, 9.24, 14.25), -0.052),
    (0, (-16.2, -11.1, -5.38, 0.87, 6.83, 9.42, 14.6), 0.047),
)


def parent20(previous):
    root = Path("../cities-motion-" + PARENT20)
    ref = json.loads((root / "Budapest.scene.json").read_text())
    assert ref["treatment"]["name"] == PARENT20 and ref["profile"]["scale"] == 1
    assert ref["treatment"]["baseline"] == previous["treatment"]["name"]
    assert ref["treatment"]["wan19"] == {"sigma_native": 2.35, "contrast_reduction": 0}
    for field in (
        "analysis",
        "profile",
        "start",
        "windows",
        "restoration",
        "plate_sha256",
        "depth_sha256",
    ):
        assert ref[field] == previous[field], field
    for name, sha in ref["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in {"motion_near.py", "wan19_study.py", "trial.txt"}:
            assert digest(name) == sha, name
    return ref


def envelope(t, start, rise, hold, fall):
    end = start + rise + hold
    return ramp(t, start, start + rise) * (1 - ramp(t, end, end + fall))


def room_fields(bank):
    for cx, cy, rx, ry, *timing in ROOMS:
        x0 = max(0, cx - 4 * rx)
        roi = np.s_[cy - 4 * ry : cy + 4 * ry, x0 : cx + 4 * rx]
        src = bank[roi].astype("f")
        r, g, b = cv.split(src)
        y, x = np.ogrid[-4 * ry : 4 * ry, x0 - cx : 4 * rx]
        weight = np.exp(-0.5 * ((x / rx) ** 2 + (y / ry) ** 2)).astype("f")
        # Vary the luminous excess over the wall. A wider, weaker response
        # on the immediate facade follows that source, never the whole bank.
        warm = ramp(r - b, 12, 66) * ramp(g, 80, 150) * weight
        local = warm[..., None] * np.maximum(src - np.float32([85, 83, 82]), 0)
        bounce = blur(warm, 9)[..., None] * np.float32([31, 22, 12])
        yield roi, (local + bounce) * 0.53, timing


def haze_field(bank):
    # Smooth visibility changes in the rear hillside only. Preserve the sky,
    # hot windows and the foreground bridge. No changing focus or geometry.
    y, x = np.ogrid[:410, :1600]
    r, g, b = cv.split(bank[:410, :1600].astype("f"))
    luma = 0.213 * r + 0.715 * g + 0.072 * b
    behind = 1 - ramp(y, 202, 410)
    behind *= ramp(y, 0, 35)
    gate = behind * (1 - ramp(x, 1440, 1600))
    gate *= 1 - ramp(luma, 122, 156)
    gate *= 1 - ramp(r - b, 6, 43)
    gate *= 1 - ramp(x, 1030, 1110) * ramp(y, 215, 285)
    # Scattering tends toward cool airlight. Center the small excursions
    # around the already graded base transmission.
    depth = (np.float32([145, 159, 176]) - bank[:410, :1600]) * gate.astype("f")[
        ..., None
    ]
    return depth, np.linspace(0, 1599, 1600, dtype="f")


def extra_positions(n):
    for side, starts, speed in EXTRA:
        for i, t0 in enumerate(starts):
            u = (n / 24 - t0) * speed + side * 1.065
            if -0.02 < u < 1.06:
                cx = 841 + 861 * u / (1.69 - 0.69 * u)
                yield side, i, cx


class Study20(Study19):
    assets = (*Study19.assets, "wan20_scene.py", "render_wan20.sh")

    def __init__(self, key):
        super().__init__("A")
        self.flags = TESTS[key]
        self.rooms = []
        self.cars = []
        self.trace = []
        self.new_log_index = 0
        self.audit20 = {
            "trial": key,
            "city_sigma": TRIALS["A"][0],
            "windows": "A" in self.flags,
            "traffic": "B" in self.flags,
            "haze": "C" in self.flags,
        }

    def traffic_change(self, n):
        tr = self.new.traffic
        if "B" not in self.flags:
            return tr.change(n)
        # Obtain original subpixel positions from the locked 11Mix clock.
        # Draw both sets together, then evaluate one lens on their joint delta.
        tr.change(n)
        raw = tr.src.copy()
        for side, i, cx in extra_positions(n):
            self.cars.append((n, side, i, cx, road(cx)))
            a = max(0, int(2 * (cx - LEFT)) - 76)
            b = min(raw.shape[1], int(2 * (cx - LEFT)) + 77)
            if b <= a:
                continue
            part = raw[:, a:b]
            before = part.copy()
            taxi(raw, cx, side, i, tr.grid)
            # Less conspicuous cool/graphite vehicles between the yellow taxis.
            body = (
                (part[..., 0] > 0.15)
                & (part[..., 0] < 0.68)
                & (part[..., 0] > part[..., 2] * 1.9)
                & (part != before).any(2)
            )
            part[body] *= np.float32(
                [0.39, 0.56, 0.90] if i % 2 else [0.54, 0.72, 1.18]
            )
        for _, side, i, _, cx, _ in tr.log[self.new_log_index :]:
            taxi(raw, cx, side, i, tr.grid)
        self.new_log_index = len(tr.log)
        d = blur((raw - tr.src) * tr.mask, 2 * self.params["sigma_native"])
        return (
            response(
                cv.resize(
                    tr.focus + d, (W - LEFT, END - TOP), interpolation=cv.INTER_AREA
                )
            )
            - tr.fixed
        )

    def __call__(self, plate, n):
        fresh = n != self.last
        out = super().__call__(plate, n)
        if not self.flags:
            return out
        if fresh:
            if n == 0:
                if "A" in self.flags:
                    self.rooms = list(room_fields(out))
                if "C" in self.flags:
                    self.air, self.x = haze_field(out)
            t = n / 24
            vals = [envelope(t, *tm[:-1]) * tm[-1] for _, _, tm in self.rooms]
            shift = np.zeros(1600, dtype="f")
            if "C" in self.flags:
                # One broad veil crosses a partial hillside over the take.
                def fog(phase):
                    return np.exp(
                        -0.5 * ((self.x - (60 + phase * 64)) / 310) ** 2
                    ) - 0.58 * np.exp(-0.5 * ((self.x - (713 + phase * 64)) / 260) ** 2)

                shift = 0.044 * (fog(t) - fog(0))
            self.shift = shift
            self.values = vals
            self.trace.append(
                [n, min(vals, default=0), float(shift.min()), float(shift.max())]
            )
        if self.rooms or "C" in self.flags:
            bank = out[:410, :1600].astype("f")
            if "C" in self.flags:
                bank += self.air * self.shift[None, :, None]
            for (roi, field, _), amt in zip(self.rooms, self.values, strict=True):
                if amt:
                    bank[roi] += field * amt
            out[:410, :1600] = np.rint(bank).clip(0, 255).astype("uint8")
        return out

    def verify(self):
        super().verify()
        if self.flags:
            assert len(self.trace) == 360
            np.savetxt(
                "bank20.csv",
                self.trace,
                delimiter=",",
                header="n,min_room,air_min,air_max",
            )
        if "B" in self.flags:
            assert len(self.cars) > 360
            np.savetxt("cars20.csv", self.cars, delimiter=",", header="n,side,id,x,y")
