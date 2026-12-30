"""Composite the selected Wan Line 2 footage on B's unmodified river and track.

Resample the 24 Hz takes on the measured displacement curve. All coordinates in the take manifest refer to the
832x480 generation, before lens, foreground, presenter or camera movement.
"""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from cities import ramp
from inspect_line2 import decode
from pest_tram import SIDE, D, along, foreground, overhead

H, W = 480, 832


def smooth_time(field, sigma):
    # Filter across time, never across distinct receivers.
    return cv.GaussianBlur(
        field, (1, 2 * int(sigma * 3) + 1), sigma, borderType=cv.BORDER_REPLICATE
    )


def emitters(frame, alpha):
    # Integrate the real ceiling lights and windows. Reject shore lamps,
    # tail lamps, ballast, the yellow enamel and shadowed door panels.
    b, g, r = cv.split(frame[126:228].astype("f"))
    hot = ramp(r, 128, 235) * ramp(g, 99, 191) * ramp(r - b, 6, 34)
    energy = np.sum(hot * alpha[126:228], axis=0)
    return np.minimum(energy / 5.3, 1)


def receivers(lamps, cover):
    # Map observed windows to metres in scene space. B's absolute exposure
    # gives our reference gain. Integrate wide, directional lobes on Parth
    # and a tighter lobe on the closer metal. Suppress abrupt light flicker.
    u = along((np.arange(W, dtype="f") + 0.5) * 1920 / W, SIDE)
    step = np.gradient(u)

    def response(at, width, side=0):
        d = (u[:, None] - np.atleast_1d(at)[None, :]) / width
        weights = (
            np.exp(-0.5 * d * d)
            * (1 + side * 0.78 * np.tanh(d))
            * step[:, None]
            / width
        )
        return lamps @ weights

    x = np.linspace(-3, 3, 256, dtype="f")
    iron = response(x, 0.82)
    subject = np.column_stack([response(-0.25, 3.1, -1), response(0.25, 3.1, 1), cover])
    subject[:, :2] *= 0.29 / max(0.12, np.max(subject[:, :2]))
    iron *= 0.455 / max(0.12, np.max(iron))
    iron = smooth_time(iron, 2.5)
    subject = smooth_time(subject, 3.7)
    coords = along(np.arange(1920, dtype="f"), 3.32 - D)
    return subject, np.float32([np.interp(coords, x, p) for p in iron])


def match_travel(spec, frames):
    # Resample time by distance instead of crossfading misregistered frames.
    # Both neighbours contribute live generated material in the cab's frame.
    # Remapping is confined to the tram, never the river or camera.
    pos = np.asarray(spec["positions"])
    assert len(frames) == len(pos) and np.all(np.diff(pos) > 0)
    out = []
    grid = np.arange(W, dtype="f")[None, :]
    for x in spec["path"]:
        i = np.searchsorted(pos, x).clip(1, len(pos) - 1)
        fraction = np.clip((x - pos[i - 1]) / (pos[i] - pos[i - 1]), 0, 1)
        acc = np.zeros((H, W, 3), "f")
        weight = np.zeros((1, W), "f")
        for j, w in ((i - 1, 1 - fraction), (i, fraction)):
            shift = float(x - pos[j])
            im = cv.warpAffine(
                frames[j],
                np.float32([[1, 0, shift], [0, 1, 0]]),
                (W, H),
                flags=cv.INTER_CUBIC,
                borderMode=cv.BORDER_REPLICATE,
            )
            valid = np.minimum(grid - shift, W - 1 - grid + shift)
            a = w * (0.001 + 0.999 * ramp(valid, -0.5, 4))
            acc += im * a[..., None]
            weight += a
        # Exposure time around one third of a frame. The exit footage
        # already has appreciable shutter blur.
        im = np.uint8(np.rint(acc / weight[..., None]).clip(0, 255))
        kernel = int(np.interp(x, [-645, 440, 555], [9, 7, 1])) | 1
        if spec["ranges"][-1][0] == "exitD" and x >= 491:
            kernel = 7
        if spec["ranges"][-1][0] == "exitD" and 485 <= x <= 798:
            # Hold the glass marker's hue where Wan shifts the rear lamp
            # toward amber. Keep the model's shape, brightness falloff and
            # occlusions. The coupler, yellow panel and glass stay untouched.
            cx = x + 45 + 0.04 * (x - 491)
            region = im[277:302, max(0, int(cx) - 16) : int(cx) + 17]
            if region.size:
                _b, g, r = cv.split(region.astype("f"))
                y, u = np.ogrid[277:302, int(cx) - 16 : int(cx) - 16 + region.shape[1]]
                support = np.exp(-0.5 * (((u - cx) / 7) ** 2 + ((y - 289) / 6) ** 2))
                w = ramp(r, 157, 215) * support
                region[:, :, 1] = np.rint(g + w * (np.minimum(g, r * 0.43) - g)).astype(
                    "uint8"
                )
        out.append(cv.blur(im, (kernel, 1)))
    return out


def take_frames(spec):
    # Each segment includes its first frame and excludes its stop frame.
    chunks = []
    for name, start, stop in spec["ranges"]:
        clip = decode(name)
        assert clip.shape[1:] == (H, W, 3) and 0 <= start < stop <= len(clip)
        chunks.extend(clip[start:stop])
    assert 0 < len(chunks) <= 120
    return match_travel(spec, chunks)


def boundary(spec, n):
    # Time-varying polygon, including sloped end glass and coupler.
    # Linear interpolation in time for surveyed edges. No flow applied to the tram.
    pts = np.asarray(spec["contour"], dtype="f")
    return np.array([np.interp(n, pts[:, 0], p) for p in pts[:, 1:].T], dtype="f")


def coverage(spec, n):
    values = boundary(spec, n)
    edge = np.interp(np.arange(H), spec["heights"], values).astype("f")[:, None]
    y, x = np.ogrid[:H, :W]
    x = x.astype("f")
    y = y.astype("f")
    top = np.interp(np.arange(W), [0, W - 1], spec["roof"])[None, :]
    bottom = np.interp(np.arange(W), [0, W - 1], spec["rail"])[None, :]
    band = ramp(y - top, -4.0, 2.0) * (1 - ramp(y - bottom, -2.0, 4.0))
    alpha = band * ramp(x - edge, -3, 2)
    # The generated collector extends above the roof for the opening
    # frames only. Follow its two arms, leaving the overhead line fixed.
    if n < len(spec["collector"]):
        joint = spec["collector"][n]
        arm = joint + np.where(y < 20, (20 - y) * 1.17, (y - 20) * 0.91)
        dist = np.minimum(abs(x - arm), abs(x - arm - 32))
        strut = (1 - ramp(dist, 1.3, 7.8)) * (1 - ramp(y, 106, 110))
        hinge = (
            (1 - ramp(abs(y - 24 + (x - arm) * 0.25), 1, 4))
            * ramp(x - arm + 3, 0, 5)
            * (1 - ramp(x - arm - 31, 0, 5))
        )
        alpha = np.maximum(alpha, np.maximum(strut, hinge))
    return np.float32(alpha)


class GeneratedTram:
    def __init__(self):
        self.spec = json.loads(Path("line2.json").read_text())
        self.assets = [
            "line2.json",
            "line2_plate.py",
            "inspect_line2.py",
            "render_line2.sh",
            "prepare_line2.py",
            "generate_line2.sh",
            "wan_runner.py",
            "02-broadside.png",
            "03-rear.png",
            "empty-guide.png",
        ]
        for k, _, _ in self.spec["ranges"]:
            self.assets.extend((k + ".json", k + "-a.mp4"))
        self.fg = foreground()
        self.wire = overhead()
        self.frames = take_frames(self.spec)
        self.masks = []
        lamp = np.zeros((375, W), "f")
        cover = np.zeros(375, "f")
        for n, frame in enumerate(self.frames):
            alpha = coverage(self.spec, n)
            self.masks.append(alpha)
            lamp[n] = emitters(frame, alpha)
            cover[n] = alpha[158:236].mean()
        self.field, self.metal = receivers(lamp, cover)
        # Preserve the previous window exposure and reflected-light trace.
        if "enamel_reduction" in self.spec:
            from line2_mechanics import finish

            self.assets.append("line2_mechanics.py")
            finish(self.frames, self.masks, self.spec)
        np.savetxt("lamps.csv", lamp[:120, ::8], delimiter=",", fmt="%.3f")

    def sample(self, n):
        return self.field[n], self.metal[n]

    def plate(self, plate, n):
        src = plate.copy()
        sky = src[:128]
        sky[:] = np.rint(sky + self.wire * (np.float32([36, 39, 44]) - sky)).astype(
            "uint8"
        )
        if n >= len(self.frames):
            return src
        rgb = self.frames[n][:, :, ::-1].astype("f")
        alpha = self.masks[n][..., None]
        rgba = np.dstack((rgb * alpha, alpha))
        layer = cv.resize(rgba, (1920, 1080), interpolation=cv.INTER_CUBIC)
        layer = cv.GaussianBlur(layer, (0, 0), self.spec["sigma"])
        a = layer[..., 3:].clip(0, 1)
        # Premultiplied iron is always in front of the moving vehicle.
        out = (
            src * (1 - a)
            + self.fg[..., :3] * a
            + layer[..., :3] * (1 - self.fg[..., 3:])
        )
        return np.uint8(np.rint(out).clip(0, 255))
