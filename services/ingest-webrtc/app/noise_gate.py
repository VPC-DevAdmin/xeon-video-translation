"""Adaptive admission gate; does not alter audio samples or the neural VAD."""
from collections import deque
import math


class NoiseGate:
    def __init__(self, window=5.0, calibration=0.6, onset=0.18, snr_db=8.0,
                 minimum_rms=150.0):
        self.window, self.calibration, self.onset = window, calibration, onset
        self.gain = 10 ** (snr_db / 20)
        self.minimum_rms = minimum_rms
        self.time = 0.0
        self.calibrated_seconds = 0.0
        self.history = deque()
        self.floor = 50.0
        self.candidate = 0.0
        self.rejected = 0

    def speech(self, level, duration, vad, active=False, playback=False):
        self.time += duration
        while self.history and self.history[0][0] < self.time - self.window:
            self.history.popleft()
        # Calibrate before admitting a turn. Never learn the assistant's playback
        # or the user's accepted utterance as the background noise floor.
        calibrating = self.calibrated_seconds < self.calibration
        if not playback and not active and (calibrating or not vad):
            self.history.append((self.time, level * level, duration))
            self.calibrated_seconds += duration
            # Trim the loudest fifth to prevent isolated knocks biasing the window.
            ordered = sorted(self.history, key=lambda x: x[1])
            keep = ordered[:max(1, math.ceil(len(ordered) * 0.8))]
            self.floor = max(25.0, math.sqrt(sum(x[1] * x[2] for x in keep) / sum(x[2] for x in keep)))
        threshold = max(self.minimum_rms, self.floor * (1.4 if active else self.gain))
        qualified = bool(vad and level >= threshold and not calibrating)
        if active:
            self.candidate = 0.0
            return qualified
        self.candidate = self.candidate + duration if qualified else 0.0
        if vad and not qualified:
            self.rejected += 1
        return self.candidate + 1e-9 >= self.onset

    def status(self):
        return {"floor_rms": round(self.floor, 1), "threshold_rms": round(max(self.minimum_rms, self.floor * self.gain), 1),
                "rejected_blocks": self.rejected, "calibrated": self.calibrated_seconds >= self.calibration}
