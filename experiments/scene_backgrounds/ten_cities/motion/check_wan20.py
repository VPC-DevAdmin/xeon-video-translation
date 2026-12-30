"""CPU checks for independent Budapest far-bank controls."""
import unittest

import numpy as np

from wan20_scene import (
    EXTRA,
    ROOMS,
    TESTS,
    envelope,
    extra_positions,
    haze_field,
    road,
    room_fields,
)


class TestFarBank(unittest.TestCase):
    def test_envelopes(self):
        self.assertEqual(TESTS["Mix"], TESTS["A"] + TESTS["B"] + TESTS["C"])
        bank = np.full((625, 1920, 3), 110, np.uint8)
        for _, field, timing in room_fields(bank):
            self.assertEqual(float(field.max()), 0)
            e = np.array([envelope(n / 24, *timing[:-1]) * timing[-1] for n in range(360)])
            self.assertEqual(float(e[0]), 0)
            self.assertLess(float(np.max(abs(np.diff(e)))), 0.038)
            self.assertLess(float(np.min(e)), -0.20)
        self.assertEqual(len(list(room_fields(bank))), len(ROOMS))

    def test_haze(self):
        a = np.full((625, 1920, 3), 80, np.uint8)
        a[:50] = 180
        f, x = haze_field(a)
        self.assertEqual(len(x), 1600)
        self.assertFalse(f[:50].any())
        self.assertFalse(f[300:, 1200:].any())
        self.assertTrue(f[185, 650].any())

    def test_paths(self):
        old = (
            (1, (-15.2, -7.3, -1.3, 4.6, 11.1), -0.052),
            (0, (-19.7, -13.4, -8.6, -2.4, 4.2, 11.6), 0.047),
        )
        for (side, original, speed), (other, additional, v) in zip(old, EXTRA, strict=True):
            self.assertEqual((side, speed), (other, v))
            self.assertGreater(min(np.diff(sorted(original + additional))), 1.8)
        loc = {}
        for n in range(360):
            for side, i, x in extra_positions(n):
                self.assertTrue(360 < road(x) < 440)
                loc.setdefault((side, i), []).append(x)
        for (side, _), xs in loc.items():
            self.assertTrue(np.all(np.diff(xs) * (1 - 2 * side) > 0))
            self.assertLess(np.max(np.abs(np.diff(xs))), 4)


if __name__ == "__main__":
    unittest.main()
