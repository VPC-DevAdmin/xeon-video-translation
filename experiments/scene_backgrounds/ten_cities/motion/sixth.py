"""Budapest lens trials and a fixed-crest Prague treatment."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from cities import W, blur, build, mix, ramp
from fifth import Fifth
from fourth import Fourth, sample, texture


class Prague(Fifth):
    def __init__(self, name, dry=False):
        super().__init__(name, dry)
        # Rectify the diagonal spill before cancelling coherent changes.
        # A horizontal filter in screen space would cross the crest.
        rows, cols = np.mgrid[-18:39, 0:W].astype("f")
        self.rectify = (cols, rows + self.weir[:1] - 388)
        self.unroll = (self.x, self.d + 18)
        self.lock = ramp(self.d, -12, -4) * (1 - ramp(self.d, 22, 33))

    def river(self, frame, n, t, wan_frame):
        x, y = self.x, self.y
        phase = self.travel - t
        u = sample(self.current, x + 45 + 0.049 * self.d, 295 + 5 * phase)
        v = sample(self.fine, x + 92 + 0.049 * self.d, 332 + 6.1 * phase)
        wave = 0.73 * u + 0.3 * v
        # The submerged ledge stays fixed. Only open water is refracted.
        warp = wave * 1.35 * (1 - self.lock)
        moved = sample(self.anchor, x - 0.46 * warp, y - 388 + warp)
        ripples = (u * 3.35 + v * 1.7) * (1 + 0.67 * self.open)
        if wan_frame is not None:
            rect = sample(sample(wan_frame, self.tx, self.ty), *self.rectify)
            coherent = cv.GaussianBlur(rect, (121, 1), 20)
            fine = rect - coherent
            ripples += (self.spill * 0.78) * sample(fine, *self.unroll)
        self.navigation(frame, t, moved - self.anchor, ripples, wave, u, v)


class Budapest(Fourth):
    recipe = None

    def danube(self):
        super().danube()
        # A and B use the identical plate, action and grade. The sole
        # difference is the optical footprint of the iron and stone layer.
        self.variant = self.recipe or Path("trial.txt").read_text().strip()
        width = {
            "A": 6.5,
            "B": 20.0,
            "C": 6.5,
            "D": 12.7,
            "D2": 12.7,
            "D3": 12.7,
            "D4": 12.7,
            "D5": 12.7,
        }[self.variant]
        sigma = (max(0, (width / 2.563 * W / 1920) ** 2 - 0.91**2)) ** 0.5
        coverage = np.ones(self.base[388:].shape[:2], "f")
        coverage[:418] = 1 - self.visibility
        raw = cv.imread("Budapest-static.png")[388:, :, ::-1].astype("f")
        near = blur(raw, 0.98) * np.float32([0.954, 0.994, 1.035])
        # Extend the scene below the kerb to support a defocused edge.
        strip = self.strip.copy()
        strip[407:] = strip[396:407][::-1]
        behind = cv.copyMakeBorder(
            strip, 0, len(coverage) - 418, 0, 0, cv.BORDER_REFLECT
        )
        # Keep the tower gradient and soften the finest far-bank features.
        self.base[:388] = blur(self.base[:398], 1.55)[:388]
        behind = mix(
            behind,
            blur(behind, 1.55),
            1 - ramp(np.arange(len(behind), dtype="f")[:, None], 104, 161),
        )
        self.visibility = (1 - blur(coverage, sigma))[:418]
        rng = np.random.default_rng(7740)
        self.broad = texture(rng, 610, 2760, 6.9, 2.45)
        self.detail = texture(rng, 620, 2850, 3.9, 1.64)
        x, y = self.x, self.y
        # Reducing fixed wavelet texture makes the moving surface legible
        # without doubling the intensity of every specular reflection.
        water = behind[:418]
        self.energy = ramp(y, 495, 533) * (1 - ramp(y, 790, 805))
        self.energy *= 1 - ramp(x, 1334, 1346) * (1 - ramp(y, 532, 553))
        water[:] = mix(water, blur(water, 8), self.energy * 0.65)
        if self.variant == "D5":
            self.reflect_castle(water)
        self.strip = water.copy()
        self.base[388:] = (
            blur(near * coverage[..., None], sigma)
            + behind * (1 - blur(coverage, sigma))[..., None]
        )
        if self.variant in ("C", "D", "D2", "D3", "D4", "D5"):
            self.patches = self.open_water(rng)
            if self.variant in ("D", "D2", "D3", "D4", "D5"):
                self.current_setup(rng)
        else:
            self.tx = x * (896 / 768)
            self.ty = 115 + 11 * np.sin(0.054 * y + 0.004 * x)

    def reflect_castle(self, water):
        # The D4 pre-composite has a broad warm stain on the central bay,
        # including gaps between the bridge lamps. Keep actual lamp peaks.
        x, y = self.x, self.y
        middle = ramp(x, 555, 686) * (1 - ramp(x, 1020, 1170))
        warm = ramp(water[..., 0] - water[..., 2], -30, -5)
        strength = middle * warm * self.energy
        water += strength[..., None] * np.float32([-10, -2, 6])
        # Make the near surface darker before the foreground is applied.
        self.water_depth = ramp(y, 548, 768)
        water -= (14 * self.water_depth * ramp(y, 505, 516))[..., None]
        # Project the horizontal distribution of illuminated windows on the
        # unobstructed castle. Narrow peaks broaden on the near ripples.
        facade = self.base[85:244]
        emission = ramp(facade[..., 0] - facade[..., 2], 18, 48) * ramp(
            facade[..., 0], 110, 195
        )
        profile = emission.mean(0, keepdims=True) * (1 - ramp(x[:1], 479, 575))
        far = cv.GaussianBlur(profile, (0, 1), 8)
        near = cv.GaussianBlur(profile, (0, 1), 21)
        self.castle = np.clip((far + (near - far) * self.water_depth) / 0.42, 0, 1)
        self.castle *= ramp(y, 500, 548) * (1 - 0.38 * self.water_depth)

    def wave_scale(self, z, detail):
        # Vary correlation length on the water plane, ahead of the common
        # 2.28 px lens and the rail matte. Never scale the displacement map.
        row = np.arange(len(z), dtype="f")[:, None] + 380
        layers = []
        for scale, extra_y in [(2.6, 0.0), (6.2, 0.9), (12.8, 1.6)]:
            sy = (1.8**2 + extra_y**2) ** 0.5
            surface = cv.GaussianBlur(z, (0, 0), scale, sigmaY=sy)
            surface /= surface.std()
            if detail is not None:
                w = cv.GaussianBlur(detail, (0, 0), scale * 0.74, sigmaY=sy * 0.7)
                surface += 0.42 * w / (w.std() + 1e-6)
            layers.append(surface)
        lo, mid, hi = layers
        field = lo + (mid - lo) * ramp(row, 550, 652) + (hi - mid) * ramp(row, 652, 758)
        # Fixed depth normalization keeps brightness independent of scale.
        std = blur(field, 2.28).std(axis=1, keepdims=True)
        return field * (8.7 / np.maximum(cv.GaussianBlur(std, (1, 0), 12), 0.1))

    def open_water(self, rng):
        """Map only open Danube pixels in the two 896x224 Wan takes.

        Each patch advances monotonically in both axes at close to native
        scale. Stagger and overlap the crops in world space, independently
        of the bars. Use fixed weights so no seam can swim with the waves.
        """
        patches = []
        norm = np.zeros_like(self.x)
        h, w = norm.shape
        for j, top in enumerate(range(52, h, 46)):
            for i, left in enumerate(range(-int(rng.integers(0, 210)), w, 210)):
                ys = slice(top, min(h, top + 66))
                xs = slice(max(left, 0), min(w, left + 264))
                yy, xx = np.mgrid[ys, xs].astype("f")
                yy -= top
                xx -= left
                weight = (
                    ramp(xx, 0, 54)
                    * ramp(xx, 263, 209)
                    * ramp(yy, 0, 20)
                    * ramp(yy, 65, 45)
                )
                # Skip both post caps, the lower horizontal bar, the far
                # embankment and the dark underside of the bridge.
                sx = (27 if (i + j) % 2 else 411) + rng.uniform(0, 22)
                sy = rng.uniform(107, 112)
                tx = sx + xx * rng.uniform(0.89, 1.03)
                ty = sy + yy * rng.uniform(0.94, 1.04)
                patches.append((ys, xs, tx, ty, weight))
                norm[ys, xs] += weight**2
        assert norm[103:].min() > 0
        for ys, xs, _, _, weight in patches:
            weight /= np.sqrt(np.maximum(norm[ys, xs], 1e-6))
        return patches

    def water_detail(self, wan_frame):
        if self.variant not in ("C", "D", "D2", "D3", "D4", "D5"):
            return sample(wan_frame, self.tx, self.ty)
        detail = np.zeros_like(self.x)
        for ys, xs, tx, ty, weight in self.patches:
            detail[ys, xs] += weight * sample(wan_frame, tx, ty)
        return detail

    def current_setup(self, rng):
        # Requested velocities at 1080p. Interpolate in projected depth, then
        # convert once to native pixels/second. Both openings see one river.
        knots = [490, 540, 644, 752, 805]
        if self.variant in ("D2", "D3", "D4", "D5"):
            knots = [490, 556, 648, 748, 805]
        self.speed = np.interp(self.y[:, :1], knots, [5, 6, 12, 25, 26]).astype("f") * (
            W / 1920
        )
        # Overlap long-lived packets in the moving coordinate system. Each
        # packet has a local time origin, avoiding 15 seconds of accumulated
        # shear. Boundaries are unrelated to either rail or the presenter.
        self.packets = []
        for j in range(6):
            z = texture(rng, 434, W + 224, 5.5, 1.88)
            tile = None
            if self.takes is not None:
                # Give the persistent ripples the shapes of real wavelets
                # from the unobstructed Wan patches. Remove broad highlights.
                tile = self.water_detail(self.takes[j % 2][11 + 8 * j])
                tile = tile - blur(tile, 7)
                tile = cv.copyMakeBorder(tile, 8, 8, 112, 112, cv.BORDER_REFLECT_101)
                z += 0.063 * tile
            if self.variant == "D5":
                self.packets.append(
                    self.wave_scale(rng.standard_normal(z.shape).astype("f"), tile)
                )
                continue
            self.packets.append(z * (8.7 / blur(z, 2.28)[150:390, 150:1600].std()))
        if self.variant in ("D4", "D5"):
            self.setup_wavelets(rng)
            self.takes = None
            return
        if self.variant == "D3":
            # D2 amplified high-frequency changes to meet a frame-difference
            # target. Keep only the Wan texture travelling with the current.
            # Discard the temporal samples before View.draw calls phase().
            self.takes = None
            return
        if self.takes is None:
            return
        # The original clips contain opposing travel. Take just the short
        # glints, with an exposure matched independently on each take. Keep
        # endpoints continuous in the existing forward-time overlap windows.
        for take in self.takes:
            padded = np.pad(take, ((2, 2), (0, 0), (0, 0)), mode="edge")
            take -= 0.5 * (padded[4:] + padded[:-4])
            flat = np.stack([blur(f, 2.28)[110:178, 32:314] for f in take])
            if self.variant == "D2":
                # Winsorise changes in glint energy across the source, not
                # brightness in the finished river. Preserve local lighting.
                step = np.diff(flat, axis=0).std(axis=(1, 2))
                rms = np.sqrt(
                    0.5 * (np.r_[step[0], step] ** 2 + np.r_[step, step[-1]] ** 2)
                )
                scale = np.clip(np.median(rms) / np.maximum(rms, 1.0e-5), 0.50, 1.40)
                take *= scale[:, None, None]
                flat *= scale[:, None, None]
            take *= 3.65 / np.diff(flat[3:-3], axis=0).std()

    def setup_wavelets(self, rng):
        # One new layer every 0.6 seconds. Include the overlapping layers
        # from before frame zero and after the end of this 15-second shot.
        self.interval = 0.48 if self.variant == "D5" else 0.6
        self.wavelets = []
        for j in range(int(np.ceil(15 / self.interval)) + 2):
            z = texture(rng, 434, W + 80, 6.4, 2.0)
            tile = None
            if self.takes is not None:
                src = self.water_detail(self.takes[j % 2][(13 * j + 5) % 81])
                detail = blur(src, 1.15) - blur(src, 7)
                tile = cv.copyMakeBorder(detail, 8, 8, 40, 40, cv.BORDER_REFLECT_101)
                z += 0.078 * tile
            if self.variant == "D5":
                self.wavelets.append(
                    self.wave_scale(rng.standard_normal(z.shape).astype("f"), tile)
                )
                continue
            # Set amplitude once per layer, never from the current frame.
            self.wavelets.append(z * (8.7 / blur(z, 2.28)[150:390, 100:1600].std()))
        # Weight the water that reaches the camera through the fixed lens
        # and ironwork. Keep the mean ripple contribution at zero, leaving
        # the plate, reflection colour, wake and lighting at their D2 values.
        weight = self.m * blur(self.visibility, 2.28)
        self.water_weight = weight / weight.sum()

    def evolve(self, t, current):
        # Three raised cosines at 120 degree spacing. Their squared sum is
        # 9/8 throughout the shot, with zero slope at birth and retirement.
        slot = int(t / self.interval)
        waves = np.zeros_like(current)
        for j in range(slot, slot + 3):
            age = t - (j - 0.5) * self.interval
            window = 0.5 + 0.5 * np.cos(2 * np.pi * age / (3 * self.interval))
            # Vary each crest's width and curvature a little as it ages.
            # The D2 displacement sets travel, with no vertical translation.
            bend = np.float32(0.085 * age) * current
            wave = sample(
                self.wavelets[j], 40 + self.x + self.speed * age + bend, self.y - 380
            )
            waves += np.float32(window * np.sqrt(8 / 9)) * wave
        # Retain D2's travelling structure underneath the shorter wavelets.
        # Compress extremes softly before the unchanged optical treatment.
        signal = 0.79 * current + 0.70 * waves
        if self.variant == "D5":
            signal = 0.74 * current + 0.78 * waves
        signal *= (1 + 0.07 * (1 - ramp(self.y[:, :1], 565, 626))) * (
            1 + 0.12 * self.tone
        )
        signal = 27 * np.tanh(signal / 27)
        signal -= np.sum(signal * self.water_weight, dtype=np.float64).astype("f")
        return signal

    def current_ripples(self, t, wan_frame):
        i = int(t / 3.2)
        phase = t / 3.2 - i

        def packet(j):
            # Positive source offset translates features to image left.
            return sample(
                self.packets[j], 112 + self.x + self.speed * (t - 3.2 * j), self.y - 380
            )

        angle = phase * np.pi / 2
        ripple = packet(i) * np.float32(np.cos(angle)) + packet(i + 1) * np.float32(
            np.sin(angle)
        )
        if self.variant in ("D4", "D5"):
            return self.evolve(t, ripple)
        if self.variant == "D3":
            # Preserve the D2 far-bank weighting. No rail-dependent falloff:
            # one continuous water surface is occluded once in surface().
            ripple *= 1 + 0.07 * (1 - ramp(self.y[:, :1], 565, 626))
        elif wan_frame is not None:
            if self.variant == "D2":
                # A second independent forward-time sample breaks up the
                # simultaneous flashes of the original short take. Reuse the
                # continuous overlap windows, never wrap the frame counter.
                from cities import phase

                n = round(t * 24)
                early = phase(self.takes, max(0, n - 17))
                late = phase(self.takes, min(359, n + 17))
                angle = np.pi * 0.5 * float(ramp(n, 40, 321))
                echo = cv.addWeighted(late, np.cos(angle), early, np.sin(angle), 0)
                glints = cv.addWeighted(wan_frame, 0.707107, echo, 0.707107, 0)
                # Reverse only the glint residual's horizontal coordinates.
                # The long-lived wavelets and the reflection field remain
                # registered to their own positions.
                # Broader, less specular wavelets at the far bank.
                distance = 1 - ramp(self.y[:, :1], 565, 626)
                ripple *= 1 + 0.07 * distance
                ripple += self.water_detail(glints)[:, ::-1] * (1 - 0.18 * distance)
            else:
                ripple += self.water_detail(wan_frame)
        return ripple * (1 + 0.12 * self.tone)

    def river(self, frame, n, t, wan_frame):
        x, y = self.x, self.y
        depth = ramp(y, 490, 805)
        # Wind-driven surface ripples travel screen right. Divergent speeds
        # at two spatial scales prevent a single sheet of sliding texture.
        u = sample(self.broad, 1010 + x - (41 + 12 * depth) * t, y - 356 + 3.1 * t)
        v = sample(self.detail, 1140 + x - (54 + 14 * depth) * t, y - 336 + 4.2 * t)
        wave = 1.55 * u + 0.72 * v
        if self.variant in ("D", "D2", "D3", "D4", "D5"):
            # Only the wake and boat reflections use the original V6C fields.
            # Do not warp the filled background, support piers or rail.
            ripple = self.current_ripples(t, wan_frame)
            light = 0.0
            if self.variant == "D5":
                # The reflection is tied to the castle in x, and broken by
                # the same travelling crests. No separate temporal noise.
                glint = self.castle * (0.16 + 1.12 * ramp(ripple, -6, 14))
                light = glint[..., None] * np.float32([43, 12, -18])
            self.navigation(frame, t, light, ripple, wave, u, v)
            return
        # The strong displacement in A can also refract residual structure
        # from the filled plate. C leaves the broad reflection field anchored.
        offset = 0.25 if self.variant == "C" else 1.0
        moved = sample(
            self.strip, x + wave * 1.72 * offset, y - 388 + wave * 0.60 * offset
        )
        ripple = (u * 7.0 + v * 5.5) * (0.77 + 0.45 * self.tone)
        if wan_frame is not None:
            f = self.water_detail(wan_frame)
            ripple += f * (1.28 + 0.23 * self.tone)
        self.navigation(frame, t, moved - self.strip, ripple, wave, u, v)

    def surface(self, delta, sigma):
        return blur(delta * self.m[..., None], sigma) * self.visibility[..., None]


if __name__ == "__main__":
    for city in sys.argv[1:]:
        if city in ("Budapest", "Prague"):
            build(
                city,
                "--proof" in sys.argv,
                factory=Budapest if city == "Budapest" else Prague,
            )
