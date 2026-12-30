"""Check timing, occlusion and the 5 second export without the GPU source job."""
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import wan21_scene as scene


class TestQuay(unittest.TestCase):
    def test_output_range(self):
        sent = []

        @contextmanager
        def direct(*args, **kwargs):
            yield sent.append

        with patch.object(scene, "direct", direct):
            with scene.window_writer(None, None) as write:
                for i in range(375):
                    write(i)
        self.assertEqual(sent, list(range(100, 225)))
        self.assertEqual([int((i+.5)*24/25) for i in sent][::124], [96, 215])

    def test_lighting(self):
        frame = np.full((1080, 1920, 3), [166, 135, 93], dtype="uint8")
        changes = []
        for _, field, timing in scene.facades(frame):
            strength = np.array([scene.envelope(n/24, *timing[:-1]) * timing[-1]
                                 for n in range(96, 216)])
            delta = strength * field[..., 1].max() * max(g[1] for g in scene.GAINS.values())
            self.assertLess(np.abs(np.diff(delta)).max(), 2.2)
            self.assertGreater(np.min(delta), -55)
            changes.append(delta)
        self.assertGreater(np.max(changes), 25)
        self.assertLess(np.min(changes), -25)
        frame[:] = (155, 175, 194)
        for _, field, _ in scene.facades(frame):
            self.assertFalse(field.any())

    def test_route(self):
        grid = scene.occlusion()
        img = np.full((*grid[0].shape, 3), 85, dtype="f")
        traces = {}
        for n in range(96, 216):
            d, cars = scene.traffic(n/24, grid, img, 1, 2.35*1920/1672)
            self.assertLess(np.abs(d[[0, -1]]).max(), .1)
            self.assertGreaterEqual(sum(0 < x < 620 for _, x, _ in cars), 3)
            for i, x, y in cars:
                self.assertTrue(499 < y < 516)
                traces.setdefault(i, []).append(x)
        for i, xs in traces.items():
            np.testing.assert_allclose(np.diff(xs)*24, scene.CARS[i][1], atol=1e-6)
        blocked = (*grid[:2], np.zeros_like(grid[2]))
        self.assertFalse(scene.traffic(6, blocked, img, 1, 2.7)[0].any())


if __name__ == "__main__":
    unittest.main()
