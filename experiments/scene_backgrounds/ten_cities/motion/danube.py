"""Budapest D6. Far-water optics and boat interaction at native plate scale."""

import math
import sys

import cv2 as cv
import numpy as np

from cities import blur, build, mix, ramp
from sixth import Budapest


class Danube(Budapest):
    # Inherit the exact Wan sources, packet timing, velocity map and rail from D5.
    recipe = "D5"
    hull_sigma = 3.7

    def danube(self):
        super().danube()
        x, y = self.x, self.y
        # Resolve the static plate behind the iron. The right pier previously
        # retained a sharp bit of the post and its contact line in this layer.
        pier = ramp(x, 1295, 1340) * ramp(y, 491, 519) * (1 - ramp(y, 539, 560))
        bank = ramp(y, 496, 515) * (1 - ramp(y, 533, 625))
        soft = cv.GaussianBlur(self.strip, (0, 0), 8, sigmaY=3.6)
        clean = mix(self.strip, soft, bank)
        clean = mix(clean, blur(self.strip, 6.3), pier)
        self.base[388:806] += (clean - self.strip) * self.visibility[..., None]
        self.strip = clean
        # Pick warm maxima along the quay, before projecting onto water.
        rgb = clean[100:116]
        power = (
            ramp(rgb[..., 0], 140, 218) * ramp(rgb[..., 0] - rgb[..., 2], 26, 65)
        ).max(0)
        peaks = cv.dilate(power[None, :], np.ones((1, 31), "uint8"))[0]
        self.lamps = np.zeros_like(x)
        for i in np.flatnonzero((power == peaks) & (power > 0.11)):
            d = np.maximum(y[:, :1] - 495, 0)
            radius = 5.2 + 0.081 * d
            self.lamps += power[i] * np.exp(-0.5 * ((x - i) / radius) ** 2)
        self.lamps = np.minimum(self.lamps, 1) * np.exp(-np.maximum(y - 499, 0) / 63)
        # Use the isolated lower cabin. Exclude deck paint and shore lights.
        cabin = self.sprite[37:51]
        warm = ramp(cabin[..., 0] - cabin[..., 2], 24, 95) * ramp(
            cabin[..., 0], 95, 205
        )
        self.windows = cv.GaussianBlur(warm.max(0, keepdims=True), (0, 1), 3.4)
        self.windows = np.sqrt(self.windows)
        self.windows /= max(float(self.windows.max()), 1e-5)

    def wave_scale(self, z, detail):
        # Compress vertical structure before the shared lens. Leave D5 intact
        # in the near field. Do not normalize the lost contrast back in.
        original = super().wave_scale(z, detail)
        y = np.arange(len(z), dtype="f")[:, None] + 380
        far = cv.GaussianBlur(original, (0, 0), 15, sigmaY=0.65)
        mid = cv.GaussianBlur(original, (0, 0), 8, sigmaY=0.65)
        shaped = far + (mid - far) * ramp(y, 530, 643)
        return shaped + (original - shaped) * ramp(y, 605, 733)

    @staticmethod
    def heave(t):
        return 0.12 * t + 1.28 * np.sin(2.1 * t) + 0.42 * np.cos(3.7 * t)

    def river(self, frame, n, t, wan_frame):
        wave = self.current_ripples(t, wan_frame)
        # Source positions are stationary. Long crests break the reflected
        # light into horizontal segments. No separate frame noise or glints.
        crests = np.tanh(wave / 5.5)
        sheen = self.castle * (0.55 + 0.29 * crests)
        light = sheen[..., None] * np.float32([42, 12, -18])
        light += (self.lamps * (0.69 + 0.64 * crests))[..., None] * np.float32(
            [78, 39, -9]
        )
        change = self.boat_water(light, wave, t)
        frame[388:806] += self.surface(light + wave[..., None], 2.28)
        self.draw_hull(frame, *change)
        self.deck(frame, t)
        self.light.apply(frame, t)

    def boat_water(self, light, wave, t):
        # Only the strip around the route needs the moving reflection.
        area = np.s_[:218, :810]
        x, y = self.x[area], self.y[area]
        left, top = self.pos
        left += 25.7 * t
        top += float(self.heave(t))
        angle = 0.24 * math.sin(2.1 * t - 0.87) + 0.10 * math.sin(3.7 * t + 0.8)
        s = x - left
        crest = np.tanh(wave[area] / 5)
        level = top + 62 - math.radians(angle) * (s - 174)
        z = y - level - 1.55 * crest
        below = np.maximum(z, 0)
        hull = ramp(s, 9, 22) * (1 - ramp(s, 318, 338))
        # Screen out the bank behind the vessel. Contact shadow, hull and
        # window streaks share the same moving waterline and lens.
        field = light[area]
        field *= (1 - hull * (1 - ramp(z, 13, 58)))[..., None]
        under = hull * ramp(z, -5, 0) * np.exp(-below / 18)
        field -= (under * (45 - 7 * crest))[..., None]
        sx = s + crest * (1 + 0.18 * below)
        windows = cv.remap(self.windows, sx, np.zeros_like(sx), cv.INTER_LINEAR)
        band = windows * under * ramp(z, 0, 6) * (1.12 + 0.78 * crest)
        field += band[..., None] * np.float32([112, 55, 1])
        # Wake age is distance astern divided by speed relative to the
        # current. Its origin follows the earlier heave, not the present one.
        aft = 16 - s
        age = np.maximum(aft, 0) / (25.7 + self.speed[:218])
        trail = ramp(aft, -15, 8) * (1 - ramp(age, 0.5, 6.3))
        dz = y - (self.pos[1] + 64 + self.heave(t - age) + 2.8 * age + 2.3 * crest)
        # The trailing prop wash breaks into two diverging shoulders.
        # Sample longer wavelets farther downstream at the same current speed.
        breakup = np.tanh(
            (wave[area] - cv.GaussianBlur(wave[area], (0, 0), 18, sigmaY=4)) / 3.5
        )
        width = 1.95 + 0.48 * age
        foam = np.exp(-0.5 * (dz / width) ** 2) * (32 + 23 * breakup)
        foam += np.exp(-0.5 * ((dz + 3.7 * age - 1.4 * crest) / width) ** 2) * (
            12 - 10 * breakup
        )
        trough = np.exp(-0.5 * ((dz - 2.1 * width) / width) ** 2) * 18
        bow = np.exp(-0.5 * ((s - 325) / 10) ** 2 - 0.5 * ((z - 2) / 2.1) ** 2)
        field += (trail * (foam - trough) + bow * (32 + 10 * crest))[..., None]
        return left, top, angle, z

    def draw_hull(self, frame, left, top, angle, z):
        h, w = self.sprite.shape[:2]
        x, y = int(left) - 16, int(top) - 16
        matrix = cv.getRotationMatrix2D((174, 62), angle, 1)
        matrix[:, 2] += [left - x, top - y]
        boat = cv.warpAffine(self.sprite, matrix, (w + 32, h + 32))
        contact = z[y - 388 : y - 388 + h + 32, x : x + w + 32]
        boat *= (1 - ramp(contact, -1.5, 1.2))[..., None]
        boat = blur(boat, self.hull_sigma)
        dst = frame[y : y + h + 32, x : x + w + 32]
        dst[:] = dst * (1 - boat[..., 3:]) + boat[..., :3]


if __name__ == "__main__":
    build("Budapest", "--proof" in sys.argv, factory=Danube)
