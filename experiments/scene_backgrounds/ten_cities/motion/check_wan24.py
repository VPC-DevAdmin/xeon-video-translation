"""Budapest 24 static light controls and compositing order checks."""
import unittest

import numpy as np

from wan24_scene import FLAGS, OPENINGS, Study24, Y, apply_tile, sources


class TestArchitecturalLight(unittest.TestCase):
    def setUp(self):
        self.src = np.full((490, 1920, 3), [79, 83, 97], np.uint8)
        for x, y, *_ in OPENINGS:
            self.src[y-6:y+7, x-4:x+5] = [217, 167, 105]
        self.src[145:175, 1630:1870] = [244, 222, 182]
        self.src[450:469, 495:511] = [238, 208, 142]

    def paint(self, flags):
        img = self.src.copy()
        for roi, fields in sources(self.src, flags):
            img[roi] = apply_tile(img[roi].astype("f"), fields)
        np.testing.assert_array_equal(img[480:], self.src[480:])
        return img

    def test_color_only(self):
        delta = self.paint("A").astype("f") - self.src
        self.assertGreater(abs(delta).max(), 30)
        self.assertLess(abs(delta @ Y).max(), .51)

    def test_intensity_only(self):
        a = self.paint("B")
        self.assertGreater(abs(a.astype("f")-self.src).max(), 30)
        old = self.src.astype("f")
        # The three channel intervals must contain the same gain after rounding.
        lo = ((a - .5) / old).max(axis=2)
        hi = ((a + .5) / old).min(axis=2)
        self.assertTrue((lo <= hi+1e-6).all())

    def test_static_layers(self):
        a, b, c, mix = [self.paint(flags) for flags in FLAGS.values()]
        for img in [a,b]:
            np.testing.assert_array_equal(img[:, 1500:], self.src[:, 1500:])
        self.assertLess(c[155, 1720, 1], self.src[155, 1720, 1])
        self.assertGreater(c[460, 514, 1], self.src[460, 514, 1])
        np.testing.assert_array_equal(mix[:, 1500:], c[:, 1500:])
        np.testing.assert_array_equal(self.paint("ABC"), mix)
        self.src[:] = [137, 152, 189]
        np.testing.assert_array_equal(self.paint("ABC"), self.src)

    def test_frame_clock(self):
        from unittest.mock import patch
        trial = object.__new__(Study24)
        trial.parts = "ABC"
        trial.tiles24 = None
        trial.clock24 = []
        with patch("wan24_scene.Study23.windows", side_effect=lambda f,n: f) as parent:
            frames = [trial.windows(self.src.copy(), n) for n in (95,96,96,109,215,216)]
            self.assertEqual(parent.call_count, 4)
        self.assertEqual(trial.clock24, [96,96,109,215])
        for i in (0,5):
            np.testing.assert_array_equal(frames[i], self.src)
        for i in (2,3,4):
            np.testing.assert_array_equal(frames[1], frames[i])


if __name__ == "__main__":
    unittest.main()
