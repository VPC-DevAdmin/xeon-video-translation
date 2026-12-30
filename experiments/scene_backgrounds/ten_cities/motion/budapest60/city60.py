"""Bake an uninterrupted minute of 26B world space, without subject or camera."""

import sys
from pathlib import Path
import cv2 as cv
import numpy as np
import wan20_scene as bridge
import wan21_scene as road
from wan13_water import BAND, River13, lerp, ramp
from wan16_scene import Hillside
from wan17_study import Plate17
from wan18_study import bank18
from wan23_scene import PANES
from wan26_scene import Study26
from scene_render.media import reader


class Minute(Study26):
    interval = (0, 60)

    def __init__(self):
        super().__init__("B")
        # Subtract the exact traffic baked into the one fixed source frame.
        fixed = self.base.traffic.change(0)
        self.base.traffic.change = lambda n: fixed
        rng = np.random.default_rng(2601)
        self.schedules = []
        for p in PANES:
            events = []
            t = rng.uniform(17, 22)
            while t < 60:
                events.append((t, *p[5:8], p[8] * rng.uniform(0.71, 1)))
                t += rng.uniform(7, 14)
            self.schedules.append(events)

    def events(self, n):
        values = super().events(n)
        for i, times in enumerate(self.schedules):
            for timing in times:
                values[i] += (
                    self.strength * timing[-1] * bridge.envelope(n / 24, *timing[:-1])
                )
        return values


def extend():
    # Keep lane directions, the original clearance and the route masks.
    rng = np.random.default_rng(2602)
    cars = list(road.CARS)
    for sign in (-1, 1):
        start = 8.8 if sign < 0 else 10.5
        while start < 60:
            start += rng.uniform(2.9, 5.2)
            v = sign * rng.uniform(49, 64)
            _, _, length, paint = road.CARS[rng.integers(6)]
            cars.append(
                ((856 if sign < 0 else -56) - v * (start - 4), v, length, paint)
            )
    road.CARS = tuple(cars)
    bridge.EXTRA = tuple(
        (side, starts + tuple(starts[-1] + np.cumsum(rng.uniform(2.6, 4.9, 17))), speed)
        for side, starts, speed in bridge.EXTRA
    )


def main(start, end):
    cv.setNumThreads(2)
    extend()
    optics, grade, light = Minute(), Hillside(), Plate17("Mix")
    river = River13(
        "Mix", Path("../cities-motion-NearTram-B-wan11Mix/Budapest/plate.mp4"), False
    )
    river.reader.release()
    with reader(Path("Budapest/plate.mp4")) as get:
        source = get()

    # Run every worker through the same initialisation frame for stationary panes.
    def draw(i):
        n = round(i * 24 / 25 * 1024) / 1024
        plate = source.copy()
        surface = river.water(i / 25)
        water = lerp(river.under, river.front + river.trans * surface, river.shore)
        roi = plate[BAND]
        roi[:] = np.rint(lerp(roi, water, ramp(river.alpha[..., None], 0, 0.045))).clip(
            0, 255
        )
        # Original modules use a 24 Hz clock. Sample their continuous functions
        # at 25 Hz without duplicating frames or resetting wave packet seeds.
        optics.last = light.last = n - 1
        a = optics(plate, n)
        return optics.windows(light(bank18(a, grade(a)), n), n)

    if start:
        draw(0)
    out = np.memmap(
        Path(__file__).with_name("city.rgb"),
        dtype="uint8",
        mode="r+",
        shape=(1500, 1080, 1920, 3),
    )
    for i in range(start, end):
        out[i] = draw(i)
        if i % 40 == 0:
            print(i)
    out.flush()
    print("done", start, end)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
