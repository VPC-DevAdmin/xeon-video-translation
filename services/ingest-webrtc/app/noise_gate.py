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

    def speech(self, level, duration, vad, active=False, playback=False,
               pending=False, onset_required=True):
        self.time += duration
        while self.history and self.history[0][0] < self.time - self.window:
            self.history.popleft()
        # Calibrate before admitting a turn. Never learn the assistant's playback
        # or the user's accepted utterance as the background noise floor.
        calibrating = self.calibrated_seconds < self.calibration
        if not playback and not active and not pending and (calibrating or not vad):
            self.history.append((self.time, level * level, duration))
            self.calibrated_seconds += duration
            # Trim the loudest fifth to prevent isolated knocks biasing the window.
            ordered = sorted(self.history, key=lambda x: x[1])
            keep = ordered[:max(1, math.ceil(len(ordered) * 0.8))]
            self.floor = max(25.0, math.sqrt(sum(x[1] * x[2] for x in keep) / sum(x[2] for x in keep)))
        threshold = max(self.minimum_rms, self.floor * (1.4 if active else self.gain))
        qualified = bool(vad and level >= threshold and not calibrating)
        if active or not onset_required:
            # BargeInGate already requires sustained speech; do not delay its
            # input with a second onset gate or weaken its SNR while pending.
            self.candidate = 0.0
            return qualified
        self.candidate = self.candidate + duration if qualified else 0.0
        if vad and not qualified:
            self.rejected += 1
        return self.candidate + 1e-9 >= self.onset

    def status(self):
        return {"floor_rms": round(self.floor, 1), "threshold_rms": round(max(self.minimum_rms, self.floor * self.gain), 1),
                "rejected_blocks": self.rejected, "calibrated": self.calibrated_seconds >= self.calibration}


def update_echo_floor(previous, level, raw_voiced):
    """Learn ambient/echo level only when the neural detector says non-speech.

    A separate onset gate may still reject real speech while it accumulates
    enough duration; using that rejection would learn the user's voice as echo.
    """
    return previous if raw_voiced else 0.9 * previous + 0.1 * level


class BargeInGate:
    """Require actual speech within a bounded phrase, allowing natural word gaps."""
    def __init__(self, required=0.6, max_gap=0.5, window=1.5):
        self.required, self.max_gap, self.window = required, max_gap, window
        self.reset()

    def reset(self):
        self.voiced_seconds = self.quiet_seconds = self.age = 0.0

    @property
    def pending(self):
        return self.voiced_seconds > 0

    def speech(self, qualified, duration):
        if self.pending:
            self.age += duration
            if self.age > self.window + 1e-9:
                self.reset()
        if qualified:
            self.voiced_seconds += duration
            self.quiet_seconds = 0.0
        else:
            self.quiet_seconds += duration
            if self.quiet_seconds > self.max_gap + 1e-9:
                self.reset()
        return self.voiced_seconds + 1e-9 >= self.required
