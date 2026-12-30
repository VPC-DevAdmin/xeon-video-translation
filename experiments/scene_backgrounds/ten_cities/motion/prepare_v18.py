"""Build four overlapping Wan actions in registered river coordinates."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from cities import clean, ramp
from wan_ferry import LENGTH, PX_PER_FRAME, STARTS

JOB = "cities-motion-18-river"
SEEDS = (18213, 18237, 18249, 18269)
TOP = 388
SPEED = PX_PER_FRAME
TARGET = Path("/work2/scenes") / JOB


def prepare():
    raw = cv.imread("C03b.png")[:, :, ::-1].astype("f")
    bank, boat, (left, top) = clean("Budapest", raw)
    # Continue open water across the original ironwork at the same depth.
    # The finished promenade and live presenter never enter the I2V crop.
    for col in (94, 437, 765):
        water = bank[517:580, col - 42 : col + 42]
        w = (1 - ramp(np.abs(np.arange(-42, 42, dtype="f")), 24, 42))[None, :] * ramp(
            np.arange(63, dtype="f")[:, None], 0, 8
        )
        water += w[..., None] * (bank[517:580, col + 64 : col + 148] - water)
    bank[573:580] = bank[564:571]
    for i, start in enumerate(STARTS):
        x0 = round(left + SPEED * start) - 112
        x, y = np.meshgrid(np.arange(640, dtype="f"), np.arange(192, dtype="f"))
        plate = cv.remap(
            bank, x + x0, y + TOP, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101
        )
        for end in (0, LENGTH - 1):
            n = start + end
            u = x + x0 - left - SPEED * n
            v = y + TOP - top
            hull = cv.remap(boat, u, v, cv.INTER_LINEAR)
            # Expose the full waterline and give both bookends a running start.
            # Broad, broken features in the guide images have to survive the
            # encoding to latent space and the downstream lens. All motion
            # between these two guide frames belongs to Wan.
            rng = np.random.default_rng(2000 + n)

            def field(w, h, rng=rng, shape=x.shape):
                noise = rng.standard_normal(shape).astype("f")
                band = cv.GaussianBlur(noise, (0, 0), w, sigmaY=h)
                return band / band.std()

            fine = field(2.8, 0.58)
            swell = field(7, 1.3)
            rough = np.tanh(0.65 * fine + 0.55 * swell)
            aft = 19 - u
            depth = v - 63
            age = np.maximum(aft, 0)
            trail = ramp(aft, -11, 11) * (1 - ramp(age, 54, 172))
            width = 2.5 + 0.076 * age
            wake_y = depth - 1.5 - age * 0.07 - rough * width * 0.5
            wash = trail * np.exp(-0.5 * (wake_y / width) ** 2)
            dist = 334 - u
            fore = np.maximum(0, dist)
            bow = ramp(dist, -11, 4) * (1 - ramp(dist, 16, 115))
            pos = depth - 1.6 - fore * 0.22 - rough * (1 + fore * 0.035)
            crest = bow * np.exp(-0.5 * (pos / (2.5 + fore * 0.027)) ** 2)
            trough = bow * np.exp(-0.5 * ((pos - 7) / (3 + fore * 0.035)) ** 2)
            side = ramp(u, 11, 48) * (1 - ramp(u, 290, 333)) * ramp(depth, 0, 4)
            water = side * np.exp(-np.maximum(depth, 0) / 22)
            light = cv.GaussianBlur(
                np.maximum(0, boat[38:50, :, 0] - boat[38:50, :, 2]).max(
                    0, keepdims=True
                ),
                (0, 1),
                5,
            ).max(0)
            warm = np.interp(u + rough * 15, np.arange(len(light)), light).astype("f")
            glow = water * (0.9 + 0.75 * rough) * np.clip(warm, 0, 100)
            anchor = (
                plate
                + (
                    wash * (85 + 34 * rough)
                    + crest * (100 + 26 * rough)
                    - trough * 37
                    + water * (9 + 25 * rough)
                )[..., None]
            )
            anchor += glow[..., None] * np.float32([1.05, 0.39, -0.42])
            anchor = anchor * (1 - hull[..., 3:]) + hull[..., :3]
            name = f"pass{i}-{'end' if end else 'start'}.png"
            assert cv.imwrite(
                name, anchor[:, :, ::-1].clip(0, 255).round().astype("uint8")
            )
        spec = {
            "image": str(TARGET / f"pass{i}-start.png"),
            "end_image": str(TARGET / f"pass{i}-end.png"),
            "native_xyxy": [x0, TOP, x0 + 640, TOP + 192],
            "start": start,
            "width": 960,
            "height": 288,
            "frames": LENGTH,
            "fps": 24,
            "steps": 40,
            "cfg": 3.5,
            "shift": 5.0,
            "seed": SEEDS[i],
            "prompt": "Locked tripod, real time telephoto documentary footage of one long white two-deck river ferry already underway, moving steadily to screen right across the Danube at dusk. Same vessel broadside throughout, constant modest cruising speed. The bow on the right pushes water outward into a low curling white wave. A turbulent widening wake lingers and dissipates behind the stern on the left. Dark ripples lap along the hull. The white hull and warm cabin lights reflect in moving broken vertical bands in the blue water. Visible frothy churning white wake spreading to the left behind the vessel throughout, waves with changing shape, dancing reflections under the windows. Gentle leftward river current. Heavy stable boat, motionless quay, steady exposure.",
            "neg": "camera pan, tracking shot, zoom, cut, speed ramp, time lapse, static photograph, reverse travel, bouncing, violent rocking, large waves, storm, speedboat, spray plume, new boats, extra decks, changing windows, bending structure, people, foreground obstacles, text, flicker, CGI",
        }
        Path(f"pass{i}.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    prepare()
