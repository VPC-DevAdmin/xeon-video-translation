"""Budapest 25. Relight the blurred contribution of each opening once."""
import json
from pathlib import Path

import numpy as np
from treatment import digest

from wan20_scene import Study20, envelope
from wan21_scene import ROAD, W, traffic
from wan23_scene import PANES, WINDOW
from wan24_scene import OPENINGS, Study24, Y, apply_tile, sources

PARENT25 = "NearTram-B-wan24Mix"
# Linear RGB, luma-preserving shift. Scale the tint with the emitted light.
TINT = np.float32([-.29, 0., .51])
TINT[1] = -(TINT @ Y) / Y[1]


def parent25(previous):
    root = Path("../cities-motion-" + PARENT25)
    ref = json.loads((root / "Budapest.scene.json").read_text())
    t = ref["treatment"]
    assert t["name"] == PARENT25 and t["baseline"] == previous["treatment"]["name"]
    assert t["wan24"]["trial"] == "Mix"
    for field in ("analysis", "profile", "start", "windows", "restoration",
                  "plate_sha256", "depth_sha256"):
        assert ref[field] == previous[field], field
    for name, sha in ref["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in ("motion_near.py", "trial.txt"):
            assert digest(name) == sha, name
    return ref


def rooms():
    # Associate each exposure clock with a single light, including clocks
    # with no per-room static override. Never apply two gains to a pixel.
    unused = set(range(len(PANES)))
    for x, y, w, h, tint, level in OPENINGS:
        hits = [i for i in unused if np.hypot(PANES[i][0]-x, PANES[i][1]-y) <= 3]
        if hits:
            i, = hits
            unused.remove(i)
        else:
            i = None
        yield x, y, w, h, tint, level, i
    for i in sorted(unused):
        yield *PANES[i][:4], 0., 0., i


def measure(plate):
    # Measure once in locked plate coordinates. Let adjacent soft tails
    # share a pixel proportionally and keep the core and halo together.
    norm = np.zeros((480, 1920), "f")
    results = []
    for x, y, w, h, tint, level, i in rooms():
        x0, x1 = max(0, x-w-7), x+w+8
        roi = np.s_[y-h-7:y+h+8, x0:x1]
        yy, xx = np.ogrid[-h-7:h+8, x0-x:x1-x]
        side = (abs(abs(xx)-w) <= 1) & (abs(yy) <= h)
        samples = (plate[roi][side].astype("f")/255)**2.2
        # Retain the surrounding stone as the ambient floor even at the
        # darkest point in the cycle. Ignore bright neighboring sources.
        wall = np.median(samples[samples @ Y <= np.median(samples @ Y)], axis=0)
        d = np.maximum(abs(xx)-w+3, abs(yy)-h+3)
        u = np.clip(1-d.astype("f")/10, 0, 1)
        weight = u*u*(3-2*u)
        norm[roi] += weight
        results.append((roi, weight, wall, tint, level, i))
    for roi, weight, wall, tint, level, i in results:
        yield roi, (weight/np.maximum(norm[roi], 1))[..., None], wall, tint, level, i


def relight(plate, profiles, events):
    # Read all source pixels before writing any. Change excess radiance
    # relative to the local stone, never the exposure of the wall itself.
    changes = []
    for roi, weight, wall, tint, level, i in profiles:
        v = events[i] if i is not None else 0.
        gain = max(.36, (1+level)**1.35 * (1+v)**2.4)
        lin = (plate[roi].astype("f")/255)**2.2
        light = lin-wall
        excess = np.maximum(light @ Y, 0)[..., None]
        # Roll off at the noise floor without keying on hue or a hard contour.
        support = weight * np.minimum(excess/.025, 1)
        delta = (gain-1)*light + gain*tint*excess*TINT
        changes.append((roi, support*delta))
    total = np.zeros((480, 1920, 3), "f")
    for roi, delta in changes:
        total[roi] += delta
    mask = np.any(total != 0, axis=2)
    original = (plate[:480][mask].astype("f")/255)**2.2
    delta = total[mask]
    # Limit the entire change vector, preserving channel relationships.
    headroom = np.where(delta > 0, 1-original, original)
    scale = np.minimum(1, (headroom/np.maximum(abs(delta), 1e-8)).min(1))
    out = original + scale[:, None]*delta
    plate[:480][mask] = np.rint(255*np.clip(out, 0, 1)**(1/2.2)).astype("uint8")


class Study25(Study24):
    interval = WINDOW
    assets = (*Study24.assets, "wan25_scene.py", "render_wan25.sh")

    def __init__(self, key):
        assert key == "Mix"
        super().__init__("C")
        self.audit25 = dict(trial=key, parent=PARENT25, source="local excess radiance",
                            static_rooms=len(OPENINGS), clocks=len(PANES))

    def events(self, n):
        return [self.strength*p[-1]*envelope(n/24, *p[4:-1]) for p in PANES]

    def windows(self, plate, n):
        if not self.interval[0]*24 <= n < self.interval[1]*24:
            return plate
        if self.tiles24 is None:
            self.tiles24 = list(sources(plate, "C"))
            self.profiles25 = list(measure(plate))
            self.audit23["anchors"].extend(p[:2] for p in PANES)
        if n != self.last_window:
            self.pane_values = self.events(n)
            self.exposures.append([n, *self.pane_values])
            self.last_window = n
        relight(plate, self.profiles25, self.pane_values)
        for roi, fields in self.tiles24:
            plate[roi] = apply_tile(plate[roi].astype("f"), fields)
        self.clock24.append(n)
        return plate


# Continue existing openings independently after the short test. No event
# overlaps an earlier event on its own pane or restarts the five-second cut.
LATE = {
    (116,215): (9.36, 1.36, .32, 1.19, -.91),
    (468,176): (9.47, 1.12, .26, 1.51, .70),
    (256,229): (10.18, 1.28, .42, 1.32, -.97),
    (667,135): (10.76, 1.11, .26, 1.40, -.88),
    (379,217): (11.35, 1.34, .21, 1.36, -.85),
    (80,175):  (11.93, 1.20, .34, 1.33, -.91),
    (499,220): (12.58, 1.19, .30, 1.35, .69),
    (212,147): (13.12, 1.29, .24, 1.17, -.85),
    (554,217): (13.64, 1.31, .29, 1.28, -.81),
}


class Full25(Study25):
    interval = (0, 15)

    def __init__(self):
        super().__init__("Mix")
        self.audit21.update(seconds=self.interval)
        self.audit25.update(seconds=self.interval,
                            continuation=[[*xy,*clock] for xy,clock in LATE.items()])

    def events(self, n):
        values = super().events(n)
        for i, pane in enumerate(PANES):
            clock = LATE.get(pane[:2])
            if clock and n/24 >= clock[0]:
                assert values[i] == 0
                values[i] = self.strength*clock[-1]*envelope(n/24, *clock[:-1])
        return values

    def __call__(self, plate, n):
        # Use 21's road model at absolute time, without its short-cut gate
        # or the obsolete facade multiplier. The tram occludes it downstream.
        fresh = n != self.last
        out = Study20.__call__(self, plate, n)
        if fresh:
            delta, points = traffic(n/24, self.grid, out[ROAD].astype("f"),
                                    self.quay, self.params["sigma_native"]*1920/W)
            self.change = delta*self.guard
            self.route.extend((n, *p) for p in points)
        out[ROAD] = np.rint(out[ROAD]+self.change).clip(0, 255).astype("uint8")
        return out

    def verify(self):
        Study20.verify(self)
        assert self.light == 0 and not self.levels
        assert [r[0] for r in self.exposures] == list(range(360))
        assert {r[0] for r in self.route} == set(range(360))
        assert self.clock24 == [int((i+.5)*24/25) for i in range(375)]
        np.savetxt("quay21.csv", self.route, delimiter=",", header="n,id,x,y")
        np.savetxt("windows23.csv", self.exposures, delimiter=",")
        np.savetxt("frames24.csv", self.clock24, fmt="%d")
