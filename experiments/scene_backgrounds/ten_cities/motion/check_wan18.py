"""CPU checks for the Wan 18 still-only worker and its optical controls."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from wan18_study import (
    SAMPLES,
    Study18,
    bank18,
    dark_gain18,
    receiver18,
    shutter_writer,
)


class Reference:
    def light(self, rgb, alpha, bg):
        self.cast = alpha
        self.near = alpha
        self.occlusion = alpha * 0
        return rgb

    def focus_background(self, bg):
        return bg * (1 - 0.15 * self.cast)

    def finish_noise(self, noise, layer_alpha, x, y):
        return noise * self.sensor


class Trial(Study18, Reference):
    pass


class Check18(unittest.TestCase):
    def test_recovery(self):
        g = np.full((1080, 1920, 3), [78, 80, 82], dtype=np.uint8)
        before = g.copy()
        before[:490, :1590] += 10
        a = bank18(before, g)
        np.testing.assert_array_equal(a[490:], g[490:])
        np.testing.assert_array_equal(a[:, 1590:], g[:, 1590:])
        np.testing.assert_array_equal(g, bank18(g, g))
        self.assertLess(a[45, 500, 1], a[262, 500, 1])
        self.assertEqual(a[262, 500, 1], 90)
        self.assertAlmostEqual(a[300, 500, 0] / a[300, 500, 2], 78 / 82, delta=0.008)

    def test_light_and_receiver(self):
        yy = torch.tensor([620.0, 1010.0, 1010.0])
        out = receiver18(torch.zeros(3), yy, 1, 1, torch.tensor([0.0, 0.0, 1.0]))
        torch.testing.assert_close(out, torch.tensor([0.0, 0.127, 0.0]))
        f = Trial()
        f.xx = torch.zeros(1, 1, 64)
        f.yy = torch.full((1, 64, 1), 1010.0)
        f.rail = 0
        f.grid = torch.zeros(1, 64, 64, 2)
        a = torch.ones(1, 64, 64)
        for key, gain in [
            ("Control", 0.85),
            ("Off", 1.0),
            ("C", 0.873),
            ("Mix", 0.873),
        ]:
            f.trial18 = key
            torch.testing.assert_close(f.light(a, a, a), a)
            torch.testing.assert_close(f.focus_background(a), a * gain)

    def test_noise(self):
        torch.testing.assert_close(
            dark_gain18(torch.tensor([1.0, 1.36, 1.36]), torch.tensor([0.0, 1.0, 0.0])),
            torch.tensor([1.0, 1.0, 1.15]),
        )
        f = Trial()
        f.sensor = 1.36 * torch.ones(1, 96, 128)
        f.trial18 = "D"
        noise = f.finish_noise(torch.ones_like(f.sensor), torch.ones(1, 48, 32), 48, 24)
        self.assertAlmostEqual(noise[0, 48, 64].item(), 1.36, places=5)
        self.assertAlmostEqual(noise[0, 10, 10].item(), 1.36 * 1.15, places=5)

    def test_shutter(self):
        frame = np.zeros((1080, 1920, 3), dtype="uint8")
        hits = {}

        def write(path, bgr):
            hits[path] = tuple(bgr[0, 0])
            return True

        with (
            patch.dict(sys.modules, {"treatment": SimpleNamespace(COUNT=375)}),
            patch("cv2.imwrite", write),
            shutter_writer(None, (1080, 1920), None, fine=True) as w,
        ):
            for j in range(375):
                frame[0, 0] = (j % 256, j // 256, 9)
                w(memoryview(frame))
        self.assertEqual(
            hits,
            {
                f"study-{n}.png": (9, j // 256, j % 256)
                for n, j in zip(SAMPLES, (38, 200, 313), strict=True)
            },
        )


if __name__ == "__main__":
    unittest.main()
