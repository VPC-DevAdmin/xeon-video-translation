"""Regression checks for the upstream short-window loudness crash."""
import unittest
import numpy as np
from short_audio import _normalise_loudness as fixed
from tavr.preprocess.audio import _normalise_loudness as upstream

class ShortAudioTests(unittest.TestCase):
    def test_standard_windows_unchanged(self):
        x=np.random.default_rng(42).normal(0,.1,195200)
        np.testing.assert_array_equal(fixed(x),upstream(x))
    def test_short_silent_tail_preserved(self):
        x=np.zeros(163200)
        with self.assertRaises(ValueError):upstream(x)
        np.testing.assert_array_equal(fixed(x),x)
    def test_short_speech_tail_remains_finite_and_same_length(self):
        x=np.random.default_rng(8).normal(0,.1,163200)
        result=fixed(x)
        self.assertEqual(len(x),len(result))
        self.assertTrue(np.isfinite(result).all())
if __name__=='__main__':unittest.main()
