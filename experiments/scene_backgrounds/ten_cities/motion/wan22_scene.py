"""Budapest 22. Separate visible window brightness from the masonry grade."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from treatment import digest

from cities import ramp
from wan20_scene import envelope
from wan21_scene import Study21, WINDOW

PARENT22 = "NearTram-B-wan21Mix"
# Approximate single existing window, vertical half height, event clock,
# signed fraction of luminous contrast. The peak is registered once, before
# the common camera. Adjacent windows never share an exposure controller.
WINDOWS = (
    (49, 228, 13, 5.60, 1.55, .23, 1.81, -.41),
    (76, 173, 10, 3.30, 1.68, .35, 1.93, -.34),
    (113, 214, 17, 6.65, 1.85, .42, 1.60, .48),
    (209, 145, 12, 6.23, 1.61, .28, 1.79, -.35),
    (254, 229, 15, 3.80, 1.42, .28, 1.94, -.40),
    (315, 181, 10, 5.03, 1.82, .34, 1.80, -.39),
    (376, 215, 14, 2.95, 1.30, .24, 1.71, -.32),
    (466, 173, 10, 6.82, 1.54, .21, 1.76, -.36),
    (498, 216, 17, 4.17, 1.91, .40, 1.96, .39),
    (591, 215, 14, 5.53, 1.63, .29, 1.64, .53),
    (666, 132, 12, 4.64, 1.44, .25, 1.82, -.39),
)


def parent22(previous):
    root = Path("../cities-motion-" + PARENT22)
    ref = json.loads((root / "Budapest.scene.json").read_text())
    t = ref["treatment"]
    assert t["name"] == PARENT22 and t["baseline"] == previous["treatment"]["name"]
    assert t["wan21"]["traffic"] == 1 and t["wan19"] == previous["treatment"]["wan19"]
    for field in ("analysis", "profile", "start", "windows", "restoration",
                  "plate_sha256", "depth_sha256"):
        assert ref[field] == previous[field], field
    for name, sha in ref["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in ("motion_near.py", "trial.txt"):
            assert digest(name) == sha, name
    return ref


def apertures(frame):
    # Detect the actual light profiles on the already focused and graded plate.
    # Seed positions restrict the search to a single pane, never a whole facade.
    green = cv.GaussianBlur(frame[:270, :720, 1].astype("f"), (0, 0), 1.25)
    for x, y, h, *clock in WINDOWS:
        patch = green[y-4:y+5, x-5:x+6]
        dy, dx = np.unravel_index(patch.argmax(), patch.shape)
        cx, cy = x + int(dx) - 5, y + int(dy) - 4
        roi = np.s_[cy-h:cy+h+1, cx-10:cx+11]
        rgb = frame[roi].astype("f")
        g = green[roi]
        # Estimate dark surround from the two reveals and reject unlit stone.
        floor = max(100., float(np.percentile(g[:, [0, 1, -2, -1]], 35)))
        excess = np.maximum(g-floor, 0) * ramp(rgb[..., 0]-rgb[..., 2], 6, 38)
        yy, xx = np.ogrid[-h:h+1, -10:11]
        support = ramp(10-abs(xx), 0, 5) * ramp(h-abs(yy), 0, 6)
        excess *= support
        # Reject disconnected spill. Keep the profile fixed for the entire take.
        _, labels = cv.connectedComponents((excess > 1.5).astype("uint8"))
        peak = np.unravel_index(excess.argmax(), excess.shape)
        excess *= (labels == labels[peak]) & (labels != 0)
        weight = cv.GaussianBlur(excess, (7, 7), 1.25) / np.maximum(g, 1)
        weight *= support
        yield roi, weight, clock, (cx, cy)


def modulate(rgb, weight, value):
    # A single per-pixel gain preserves R:G:B. Limit the gain by the brightest
    # channel to avoid hue changes from independent channel clipping.
    peak = np.maximum(rgb.max(axis=2), 1)
    gain = np.minimum(1 + weight * value, 255. / peak)
    return rgb * gain[..., None]


class Study22(Study21):
    assets = (*Study21.assets, "wan22_scene.py", "render_wan22.sh")

    def __init__(self, key):
        assert key in ("Control", "Mix")
        super().__init__("Mix")
        self.flags = "BC"
        self.audit20.update(windows=False)
        self.light = 0.
        self.audit21.update(light=0.)
        self.audit22 = dict(trial=key, stage="after 17, before tram", anchors=[])
        self.enabled = key == "Mix"
        self.exposures = []
        self.last_window = None

    def windows(self, plate, n):
        if not WINDOW[0]*24 <= n < WINDOW[1]*24:
            return plate
        if not self.exposures:
            self.panes = list(apertures(plate))
            self.audit22["anchors"].extend(p[3] for p in self.panes)
        if n != self.last_window:
            self.pane_values = [tm[-1] * envelope(n/24, *tm[:-1]) if self.enabled else 0.
                           for _, _, tm, _ in self.panes]
            self.exposures.append([n, *self.pane_values])
            self.last_window = n
        for (roi, weight, _, _), value in zip(self.panes, self.pane_values, strict=True):
            if value:
                plate[roi] = np.rint(modulate(plate[roi].astype("f"), weight, value))
        return plate

    def verify(self):
        super().verify()
        assert len(self.exposures) == 120 and np.max(np.abs(np.array(self.levels)[:, 1:])) == 0
        np.savetxt("windows22.csv", self.exposures, delimiter=",")
