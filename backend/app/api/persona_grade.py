"""Grades for persona uploads: how well a portrait or a voice sample will work, before
anything is built.

The pass/fail checks in personas.py stop inputs that cannot work at all; a grade tells
the user how good an input that passes is, which factor holds it back, and what to fix.
Each factor scores 0-1 against what the renderer (FlashHead regenerates a 512 px face)
and the voice cloner (XTTS conditions on ~25 s of clean speech at 24 kHz) need. The
overall grade is their weighted mean, capped by the weakest factor: one bad factor
(heavy room noise, a phone-bandwidth recording, a blurry face) spoils the result
however good the rest is."""
from __future__ import annotations

import numpy as np

LABELS = ((0.85, "Excellent"), (0.7, "Good"), (0.5, "Fair"), (0.0, "Poor"))
VERDICT = {"Excellent": "will work very well", "Good": "will work well",
           "Fair": "will work, but the result will be noticeably weaker",
           "Poor": "is unlikely to give a convincing result"}


def _ramp(value: float, points: list[tuple[float, float]]) -> float:
    """Piecewise-linear score through (value, score) points, clamped at both ends."""
    xs, ys = zip(*points)
    return float(np.interp(value, xs, ys))


def _factor(key: str, label: str, score: float, weight: float, value: str, tip: str) -> dict:
    return {"key": key, "label": label, "score": round(score, 2), "weight": weight, "value": value,
            "tip": tip if score < 0.7 else ""}


def overall(kind: str, factors: list[dict]) -> dict:
    total = sum(f["weight"] for f in factors)
    score = sum(f["score"] * f["weight"] for f in factors) / total if total else 0.0
    worst = min((f["score"] for f in factors), default=0.0)
    if worst < 0.25:
        score = min(score, 0.45)          # one failing factor makes it Poor
    elif worst < 0.5:
        score = min(score, 0.65)          # one weak factor caps it at Fair
    elif worst < 0.7:
        score = min(score, 0.84)          # and one mediocre factor at Good
    label = next(name for threshold, name in LABELS if score >= threshold)
    tips = [f["tip"] for f in sorted(factors, key=lambda f: f["score"]) if f["tip"]][:3]
    return {"score": round(100 * score), "label": label, "summary": f"This {kind} {VERDICT[label]}.",
            "tips": tips, "factors": factors}


# ------------------------------------------------------------------- voice
def _blocks_db(samples: np.ndarray, rate: int, seconds: float = 0.05) -> np.ndarray:
    block = max(1, int(rate * seconds))
    n = len(samples) // block
    if n == 0:
        return np.array([-120.0])
    rms = np.sqrt(np.mean(samples[: n * block].astype(np.float64).reshape(n, block) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-6))


def bandwidth_hz(samples: np.ndarray, rate: int, active: np.ndarray | None = None) -> float:
    """Highest frequency the recording carries speech energy at: the top of the long-term
    spectrum of its loud frames within 60 dB of the peak. Phone calls stop near 3.4 kHz,
    low-bitrate MP3s near 8-11 kHz; a good microphone reaches past 11 kHz at 24 kHz."""
    size = 1024
    n = len(samples) // size
    if n == 0:
        return 0.0
    frames = samples[: n * size].astype(np.float64).reshape(n, size)
    level = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    loud = frames[level >= np.percentile(level, 60)] if active is None else frames[active[:n]]
    if not len(loud):
        return 0.0
    spectrum = np.mean(np.abs(np.fft.rfft(loud * np.hanning(size), axis=1)) ** 2, axis=0)
    db = 10 * np.log10(spectrum + 1e-20)
    db = np.convolve(db, np.ones(5) / 5, mode="same")             # smooth single-bin spikes
    freqs = np.fft.rfftfreq(size, 1 / rate)
    peak = db[(freqs >= 100) & (freqs <= 4000)].max()
    carried = np.nonzero(db >= peak - 60)[0]
    return float(freqs[carried[-1]]) if len(carried) else 0.0


def voice_measures(samples: np.ndarray, rate: int) -> dict:
    """Signal measures for grading: speech and noise levels, clipping, bandwidth."""
    db = _blocks_db(samples, rate)
    speech = float(np.percentile(db, 90))
    noise = float(np.percentile(db, 10))
    clipped = float(np.mean(np.abs(samples) >= 0.985)) if len(samples) else 0.0
    return {"speech_dbfs": round(speech, 1), "noise_dbfs": round(noise, 1), "snr_db": round(speech - noise, 1),
            "clipped_fraction": round(clipped, 4), "bandwidth_hz": round(bandwidth_hz(samples, rate))}


def grade_voice(measures: dict, speech_seconds: float, words: int, script_match: float | None = None) -> dict:
    """`speech_seconds`: time from the first to the last word heard; `words`: words heard."""
    rate_wps = words / speech_seconds if speech_seconds > 0 else 0.0
    factors = [
        _factor("length", "Amount of speech", _ramp(speech_seconds, [(5, 0), (10, 0.35), (15, 0.6), (25, 1)]), 2,
                f"{speech_seconds:.0f} s",
                "Use at least 25 seconds of continuous speech; the clone learns from the best 25 seconds."),
        _factor("noise", "Background noise", _ramp(measures["snr_db"], [(15, 0), (25, 0.4), (35, 0.75), (45, 1)]), 3,
                f"{measures['snr_db']:.0f} dB above the noise",
                "Record in a quiet room without music, fans or traffic; the clone copies background noise too."),
        _factor("fidelity", "Audio fidelity", _ramp(measures["bandwidth_hz"], [(4000, 0), (6000, 0.3), (8000, 0.5), (10500, 1)]), 2,
                f"carries sound up to {measures['bandwidth_hz'] / 1000:.1f} kHz",
                "Use an original recording (voice memo, WAV or high-quality M4A); phone calls, video-call "
                "recordings and low-bitrate MP3s cut the high frequencies that make a voice sound like you."),
        _factor("level", "Recording level", _ramp(measures["speech_dbfs"], [(-45, 0), (-35, 0.5), (-28, 1)]) *
                _ramp(measures["speech_dbfs"], [(-8, 1), (-3, 0.4)]), 1,
                f"{measures['speech_dbfs']:.0f} dBFS speech",
                "Record closer to the microphone, or lower the input level if it is very loud."),
        _factor("clipping", "Distortion", _ramp(measures["clipped_fraction"], [(0.0005, 1), (0.005, 0.4), (0.02, 0)]), 2,
                f"{100 * measures['clipped_fraction']:.2f}% clipped",
                "Lower the microphone gain; clipped (distorted) peaks are copied into every reply."),
        _factor("speech", "Clear speech", _ramp(rate_wps, [(0.8, 0), (1.5, 0.6), (2.0, 1)]), 2,
                f"{rate_wps:.1f} words per second heard",
                "Use a sample of one person talking steadily; long pauses, music or other voices weaken the clone."),
    ]
    if script_match is not None:
        factors.append(_factor("script", "Script read", _ramp(script_match, [(0.6, 0.3), (0.85, 1)]), 1,
                               f"{round(100 * script_match)}% of the words",
                               "Read the script as shown, without skipping lines."))
    return overall("voice sample", factors)


# ---------------------------------------------------------------- portrait
def face_balance(gray: np.ndarray, box: list[int]) -> float:
    """Relative brightness difference between the face's left and right halves: high
    under harsh side light, which the renderer bakes into every frame."""
    x, y, w, h = box
    face = gray[y + h // 6: y + h - h // 6, x + w // 8: x + w - w // 8].astype(np.float64)
    if face.size == 0:
        return 0.0
    half = face.shape[1] // 2
    left, right = face[:, :half].mean(), face[:, half:].mean()
    return float(abs(left - right) / max(1.0, (left + right) / 2))


def grade_portrait(checks: dict) -> dict:
    """Grade from portrait_checks() measures (face size, sharpness, light)."""
    if not checks.get("face_box"):
        return overall("portrait", [_factor("face", "Face found", 0, 1, "no face",
                                            "Use a photo of one face looking at the camera.")])
    face_px = checks["face_box"][3]
    brightness = checks.get("brightness", 0)
    surround = checks.get("surround_brightness", brightness)
    crop = (checks.get("render_crop") or {}).get("face_height_ratio", checks.get("face_height_ratio", 0.4))
    factors = [
        _factor("detail", "Face detail", _ramp(face_px, [(100, 0), (180, 0.45), (260, 0.75), (380, 1)]), 3,
                f"face is {face_px} px tall",
                "Use a larger or higher-resolution photo where the face fills more of the frame."),
        _factor("sharpness", "Sharpness", _ramp(checks.get("sharpness", 0), [(20, 0), (40, 0.4), (90, 0.75), (160, 1)]), 3,
                f"{checks.get('sharpness', 0):.0f}",
                "Use a sharper photo: hold still, focus on the eyes, avoid heavy compression or filters."),
        _factor("exposure", "Exposure", _ramp(brightness, [(45, 0), (75, 0.6), (95, 1)]) * _ramp(brightness, [(185, 1), (225, 0.2)]), 2,
                f"face brightness {brightness:.0f}/255",
                "Light the face evenly; it should be neither in shadow nor washed out."),
        _factor("backlight", "Backlight", _ramp(surround - brightness, [(20, 1), (45, 0.5), (80, 0)]), 1,
                "background brighter than face" if surround > brightness + 20 else "face is well lit against the background",
                "Face the light source; a window or lamp behind you darkens the face."),
        _factor("even", "Even light", _ramp(checks.get("light_balance", 0), [(0.12, 1), (0.25, 0.6), (0.45, 0.1)]), 1,
                f"{100 * checks.get('light_balance', 0):.0f}% left/right difference",
                "Avoid strong light from one side; it leaves half the face in shadow in every frame."),
        _factor("framing", "Framing", _ramp(crop, [(0.5, 1), (0.62, 0.5), (0.75, 0.1)]), 1,
                f"face is {round(100 * crop)}% of the frame height",
                "Leave room around the head: include the hair and the top of the shoulders."),
    ]
    if checks.get("faces", 1) > 1:
        factors.append(_factor("single", "One person", 0.2, 2, f"{checks['faces']} faces", "Use a photo with only one face."))
    return overall("portrait", factors)
