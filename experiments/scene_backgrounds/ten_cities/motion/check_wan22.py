"""CPU checks for the 22Mix per-window pass."""
import unittest

import cv2 as cv
import numpy as np

from wan22_scene import WINDOWS, Study22, apertures, envelope, modulate


class TestWindows(unittest.TestCase):
    def test_tint_and_clipping(self):
        rgb = np.float32([[[254, 194, 104], [176, 130, 99], [0, 0, 0]]])
        w = np.ones((1, 3), "f")
        for amt in (-.4, .55):
            out = modulate(rgb, w, amt)
            self.assertLessEqual(out.max(), 255.001)
            self.assertGreaterEqual(out.min(), 0)
            np.testing.assert_allclose(out[..., 0]*rgb[..., 2], out[..., 2]*rgb[..., 0],
                                       rtol=1e-6)

    def test_no_stone_change(self):
        frame = np.full((270, 720, 3), [119, 102, 88], np.uint8)
        for _, support, _, _ in apertures(frame):
            self.assertFalse(support.any())
        frame[:] = [208, 211, 227]
        for _, support, _, _ in apertures(frame):
            self.assertFalse(support.any())

    def test_single_pane(self):
        frame = np.full((270, 720, 3), [93, 93, 93], np.uint8)
        source = np.zeros(frame.shape[:2], bool)
        for x, y, *_ in WINDOWS:
            source[y-8:y+9, x-4:x+5] = True
        frame[source] = [217, 186, 101]
        # The 7-tap optical filter has a 3 px support outside the opening.
        footprint = cv.dilate(source.astype("uint8"), np.ones((7, 7), "uint8")) > 0
        for enabled in (False, True):
            trial = object.__new__(Study22)
            trial.enabled = enabled
            trial.exposures = []
            trial.audit22 = {"anchors": []}
            trial.last_window = None
            trial.values = []
            for n in (0, 108, 108, 147, 180, 216):
                a = trial.windows(frame.copy(), n)
                self.assertEqual(trial.values, [])
                np.testing.assert_array_equal(a[~footprint], frame[~footprint])
                d = np.abs(a.astype("f") - frame)
                self.assertLessEqual(d[~source].max(), 0.20*d.max() + 1)
                self.assertEqual(bool((frame != a).any()), enabled and n not in (0, 216))
            self.assertEqual(len(trial.exposures), 3)
            self.assertEqual(len(trial.audit22["anchors"]), len(WINDOWS))

    def test_continuity(self):
        for _, _, _, *clock, peak in WINDOWS:
            values = [envelope(n/24, *clock)*peak for n in range(96, 216)]
            self.assertLess(max(abs(np.diff(values))), .025)


if __name__ == "__main__":
    unittest.main()
