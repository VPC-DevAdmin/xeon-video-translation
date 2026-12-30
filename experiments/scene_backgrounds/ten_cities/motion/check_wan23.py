"""Scope, timing and color checks for the two stronger palace variants."""
import unittest

import numpy as np

from wan23_scene import PANES, STRENGTH, Study23, envelope, profiles


class TestPalace(unittest.TestCase):
    def test_continuous_and_staggered(self):
        starts = set()
        for _, _, _, _, *clock, peak in PANES:
            starts.add(clock[0])
            values = np.array([envelope(n/24, *clock)*peak for n in range(96, 216)])
            self.assertGreaterEqual(1 + STRENGTH["B"] * values.min(), .605)
            self.assertLess(np.abs(np.diff(values)).max() * STRENGTH["B"], .027)
        self.assertEqual(len(starts), len(PANES))

    def test_no_change_on_neutral_or_dark(self):
        for color in ([130, 130, 130], [113, 93, 58], [165, 189, 202]):
            a = np.full((270, 730, 3), color, np.uint8)
            for _, weight, _, _ in profiles(a):
                self.assertFalse(weight.any())

    def test_registered_windows(self):
        original = np.full((270, 730, 3), [95, 87, 77], np.uint8)
        for x, y, *_ in PANES:
            original[y-7:y+8, x-4:x+5] = [180, 145, 86]
        coverage = np.zeros(original.shape[:2], "i")
        for roi, w, _, _ in profiles(original):
            coverage[roi] += w > 0
        self.assertEqual(coverage.max(), 1)
        for level in STRENGTH.values():
            study = object.__new__(Study23)
            study.strength = level
            study.exposures = []
            study.audit23 = {"anchors": []}
            study.last_window = None
            for n in (96, 125, 125, 149, 175, 215):
                a = study.windows(original.copy(), n)
                diff = (a != original).any(axis=2)
                self.assertFalse(diff[coverage == 0].any())
                self.assertTrue(diff.any())
                r, g, b = a[diff].astype("f").T
                old = original[diff].astype("f")
                np.testing.assert_allclose(b / r, old[:, 2] / old[:, 0], atol=.011)
            self.assertEqual(len(study.exposures), 5)


if __name__ == "__main__":
    unittest.main()
