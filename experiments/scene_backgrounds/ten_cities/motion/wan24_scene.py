"""Budapest 24. Fixed differences between existing sources over 23A motion."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from treatment import digest

from cities import ramp
from wan23_scene import Study23, WINDOW

PARENT24 = "NearTram-B-wan23A"
FLAGS = {"A": "A", "B": "B", "C": "C", "Mix": "ABC"}
Y = np.float32([.2126, .7152, .0722])
# Color axis in display RGB. Positive moves toward neutral, negative toward amber.
AXIS = np.float32([-.147, 0, .263])
AXIS[1] = -np.dot(AXIS, Y)/Y[1]

# Registered x, y, half widths, temperature offset, exposure offset.
# Use separate values for neighboring openings. Keep the bridge strings
# and the gold architectural wash out of the interior color treatment.
OPENINGS = (
    (18,229,10,15, .61,-.17), (52,229,10,16,-.26,-.12),
    (80,175,10,11, .86,.05), (115,215,10,17, .38,-.14),
    (194,217,10,17, .25,-.10), (255,228,11,19, .62,-.08),
    (299,183,9,11,-.24,-.07), (318,183,9,11, .80,-.20),
    (334,183,8,11, .36,.04), (356,217,9,16, .34,.08),
    (379,217,11,17,-.18,-.16), (418,225,10,16, .74,-.09),
    (446,175,10,10, .22,-.11), (468,175,10,10, .66,-.13),
    (490,175,10,10,-.18,.09), (460,218,10,16, .31,-.17),
    (499,220,10,18, .56,.11), (554,217,10,16, .94,-.19),
    (574,217,9,15,-.24,-.07), (592,217,9,15, .11,.14),
    # Four rooms above the palace, then individual windows across the hill.
    (645,136,11,13, .17,-.22), (667,135,10,13, 1.28,.06),
    (686,135,10,13,-.31,-.12), (710,134,11,13, .82,-.29),
    (1102,132,13,15, .98,-.17), (1254,108,12,14, .29,-.12),
    (1407,353,10,13,-.24,-.08), (1427,353,9,13,1.10,-.24),
    (1451,353,10,13,.45,.12),
    (323,396,12,13, .70,-.15), (374,396,13,12,-.19,-.10),
    (456,396,14,12, .53,.05), (524,396,13,13, .87,-.16),
)
# Direct lamps on the quay and towers. Avoid the bridge roadway and moving cars.
LAMPS = (
    (347,464), (505,461), (530,461), (603,291), (618,306),
    (1158,264), (1373,406), (1458,395), (1594,373), (1745,375), (1896,370),
)
# Only vertical pools of reflected light on the palace, crown and bridge stone.
WASH = (
    (173,116,277,162,.08), (6,192,155,245,-.065),
    (279,198,346,250,.057), (396,191,615,248,-.082),
    (1128,298,1258,329,-.096), (1624,134,1887,185,-.137),
    (1616,200,1725,371,-.092), (1798,200,1908,370,-.101),
)


def parent24(previous):
    root = Path("../cities-motion-" + PARENT24)
    ref = json.loads((root / "Budapest.scene.json").read_text())
    t = ref["treatment"]
    assert t["name"] == PARENT24 and t["baseline"] == previous["treatment"]["name"]
    assert t["wan23"]["trial"] == "A" and t["wan23"]["strength"] == .265
    for field in ("analysis", "profile", "start", "windows", "restoration",
                  "plate_sha256", "depth_sha256"):
        assert ref[field] == previous[field], field
    for name, sha in ref["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in ("motion_near.py", "trial.txt"):
            assert digest(name) == sha, name
    return ref


def sources(frame, flags):
    """Freeze light support from the first unmodulated registered frame."""
    src = frame[:480].astype("f")
    r, g, b = cv.split(src)
    warm = ramp(r-b, 8, 48)*ramp(g, 95, 156)
    color, gain, wash, halo = np.zeros((4, *g.shape), "f")
    if "A" in flags or "B" in flags:
        for x, y, w, h, tint, level in OPENINGS:
            roi = np.s_[y-h:y+h+1, x-w:x+w+1]
            yy, xx = np.ogrid[-h:h+1, -w:w+1]
            stop = ramp(w-abs(xx), 0, 5)*ramp(h-abs(yy), 0, 6)
            intensity = warm[roi]*ramp(g[roi], 103, 150)
            light = cv.GaussianBlur((intensity*stop).astype("f"), (7,7), 1.4)
            support = stop*light/max(.52, light.max())
            if "A" in flags:
                color[roi] += tint*support
            if "B" in flags:
                # Stable partial occlusion for a few dimmer rooms.
                curtain = 1 + .19*np.tanh(xx/3) if level <= -.18 else 1.
                gain[roi] += level*support*curtain
    if "C" in flags:
        for x0,y0,x1,y1,level in WASH:
            roi = np.s_[y0:y1,x0:x1]
            yy,xx = np.ogrid[:y1-y0,:x1-x0]
            edge = ramp(np.minimum(xx,x1-x0-1-xx),0,12)*ramp(np.minimum(yy,y1-y0-1-yy),0,10)
            # Exclude dark recesses and fall off across the stone height.
            taper = .82 + .32*yy/(y1-y0)
            wash[roi] += level * edge * taper * warm[roi]
        for x,y in LAMPS:
            roi = np.s_[y-15:y+16, x-15:x+16]
            yy,xx = np.ogrid[-15:16,-15:16]
            core = ramp(g[roi],147,217)*ramp(r[roi]-b[roi],8,30)
            core *= ramp(11-np.hypot(xx,yy),0,5)
            # Transfer a little energy into a soft local halo. No refocus.
            halo[roi] += cv.GaussianBlur(core,(25,25),5.4)*ramp(15-np.hypot(xx,yy),0,5)
            wash[roi] *= 1-core
    # Retain only tiles with changes. Evaluate all variants in one pass.
    for y in range(0,480,48):
        for x in range(0,1920,96):
            roi = np.s_[y:y+48,x:x+96]
            fields = [a[roi].copy() for a in (color,gain,wash,halo)]
            if any(a.any() for a in fields):
                yield roi, fields


def apply_tile(rgb, fields):
    color, gain, wash, halo = fields
    # Preserve luma in A. Limit the shift as a vector to retain hue in
    # highlights rather than clipping channels separately.
    dy = rgb @ Y
    shift = (dy*color)[...,None]*AXIS
    limit = np.min((255-rgb)/np.maximum(shift, 1e-4), axis=2)
    tinted = rgb + shift*np.minimum(1, limit)[...,None]
    # Headroom limited before the shared finish. Do not clip individual channels.
    amount = np.minimum(1+gain+wash, 255/np.maximum(tinted.max(2),1))
    out = tinted*amount[...,None]
    out += halo[...,None]*np.float32([48,38,24])*(1-out/255)
    return np.rint(out).clip(0,255).astype("uint8")


class Study24(Study23):
    assets = (*Study23.assets, "wan24_scene.py", "render_wan24.sh")

    def __init__(self, key):
        super().__init__("A")
        self.parts = FLAGS[key]
        self.audit24 = dict(trial=key, parts=self.parts, openings=len(OPENINGS),
                            static=True, parent=PARENT24)
        self.tiles24 = None
        self.clock24 = []

    def windows(self, plate, n):
        if not WINDOW[0]*24 <= n < WINDOW[1]*24:
            return plate
        if self.tiles24 is None:
            self.tiles24 = list(sources(plate, self.parts))
            assert self.tiles24
        plate = super().windows(plate, n)
        for roi, fields in self.tiles24:
            plate[roi] = apply_tile(plate[roi].astype("f"), fields)
        self.clock24.append(n)
        return plate

    def verify(self):
        super().verify()
        assert len(self.clock24) == 125
        assert sorted(set(self.clock24)) == list(range(96, 216))
        np.savetxt("frames24.csv", self.clock24, fmt="%d")
