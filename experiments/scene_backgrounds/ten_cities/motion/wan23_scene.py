"""Wan 23. Staggered changes on real window cores, using 22's neutral gain."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from treatment import digest

from cities import ramp
from wan20_scene import envelope
from wan22_scene import Study22, WINDOW, modulate

PARENT23 = "NearTram-B-wan22Mix"
STRENGTH = {"A": .265, "B": .395}
# Registered single openings in the pre-camera plate. x,y, half-width,
# half-height, start time, rise, hold, recovery, signed relative strength.
# Keep many adjacent lights fixed so there is no shared lighting cue.
PANES = (
    (52,230,10,16, 5.88,1.12,.31,1.34,-.96),
    (80,175,10,11, 3.16,1.20,.17,1.44,-.90),
    (116,215,10,18, 6.24,1.27,.36,1.34,.69),
    (194,216,10,18, 4.51,1.17,.18,1.48,-.83),
    (212,147,10,14, 6.58,1.32,.24,1.41,-.89),
    (256,229,11,19, 3.92,1.03,.23,1.27,-1.0),
    (305,226,9,19, 6.04,1.42,.50,1.14,-.83),
    (318,183,9,11, 4.79,.97,.21,1.09,-.90),
    (379,217,11,17, 3.05,1.14,.33,1.24,-.74),
    (418,225,10,17, 6.91,1.13,.27,1.08,-.96),
    (468,176,11,11, 5.59,1.04,.31,1.13,-1.0),
    (460,218,10,17, 3.48,1.05,.43,1.28,-.88),
    (499,220,10,19, 4.27,1.27,.30,1.17,.72),
    (554,217,10,16, 7.46,1.07,.27,1.28,-.74),
    (592,217,10,15, 5.05,1.23,.29,1.31,.77),
    (667,135,11,13, 4.39,1.08,.39,1.15,-.98),
    (710,134,11,13, 7.24,1.28,.35,1.13,-.91),
)


def parent23(previous):
    root = Path("../cities-motion-" + PARENT23)
    ref = json.loads((root / "Budapest.scene.json").read_text())
    t = ref["treatment"]
    assert t["name"] == PARENT23 and t["baseline"] == previous["treatment"]["name"]
    assert t["wan22"]["trial"] == "Mix" and t["wan19"] == previous["treatment"]["wan19"]
    for field in ("analysis", "profile", "start", "windows", "restoration",
                  "plate_sha256", "depth_sha256"):
        assert ref[field] == previous[field], field
    for name, sha in ref["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in ("motion_near.py", "trial.txt"):
            assert digest(name) == sha, name
    return ref


def profiles(frame):
    for x, y, w, h, *clock in PANES:
        roi = np.s_[y-h:y+h+1, x-w:x+w+1]
        rgb = frame[roi].astype("f")
        r, g, b = cv.split(rgb)
        # Only a warm, resolved source can contribute. Normalize each source
        # once, since its full contrast was previously attenuated twice.
        yy, xx = np.ogrid[-h:h+1, -w:w+1]
        inside = ramp(w-abs(xx), 0, 5)*ramp(h-abs(yy), 0, 6)
        core = ramp(r-b, 9, 48)*ramp(g, 104, 166)
        floor = np.percentile(g[:, [0, 1, -2, -1]], 30)
        excess = np.maximum(g - max(94., floor-15), 0)
        raw = inside * core * np.sqrt(excess)
        _, labels = cv.connectedComponents((raw > .4).astype("uint8"))
        peak = labels.flat[raw.argmax()]
        raw *= (labels == peak) & (labels != 0)
        field = cv.GaussianBlur(raw.astype("f"), (7, 7), 1.3) * inside
        weight = (field / max(2.5, field.max())).astype("f")
        yield roi, weight, clock, (x, y)


class Study23(Study22):
    assets = (*Study22.assets, "wan23_scene.py", "render_wan23.sh")

    def __init__(self, key):
        super().__init__("Control")
        self.strength = STRENGTH[key]
        self.audit23 = dict(trial=key, strength=self.strength, anchors=[])

    def windows(self, plate, n):
        # Replace the 22 light schedule at its single hook. Same grade and
        # neutral gain operator, no cumulative treatment or second lens.
        if not WINDOW[0]*24 <= n < WINDOW[1]*24:
            return plate
        if not self.exposures:
            self.panes = list(profiles(plate))
            self.audit23["anchors"].extend(p[3] for p in self.panes)
            assert all(w.max() > .5 for _, w, _, _ in self.panes)
        if n != self.last_window:
            self.pane_values = [self.strength * tm[-1] * envelope(n/24, *tm[:-1])
                                for _, _, tm, _ in self.panes]
            self.exposures.append([n, *self.pane_values])
            self.last_window = n
        for (roi, weight, _, _), value in zip(self.panes, self.pane_values, strict=True):
            if value:
                plate[roi] = np.rint(modulate(plate[roi].astype("f"), weight, value))
        return plate

    def verify(self):
        super().verify()
        np.savetxt("windows23.csv", self.exposures, delimiter=",")
