"""Create a frame-synchronous comparison and audit temporal changes after delivery."""

import json
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from publish import BASE, ENC, FF, verify
from reference import FILES, LABELS, PHOTO, grid

# Presenter detail crops at 1:1. All videos use the same coordinates.
X, Y, W, H = 1056, 216, 552, 584
# Interior patches. No moving mouth or eyes. Head translation from V18 only.
PATCHES = {
    "forehead": (222, 95, 300, 130),
    "cheek": (314, 184, 340, 207),
    "knit": (110, 410, 175, 492),
    "center": (262, 439, 322, 522),
}


def reader(stack, path):
    verify(path)
    cmd = FF + [
        "-threads",
        "2",
        "-i",
        path,
        "-vf",
        f"crop={W}:{H}:{X}:{Y},scale=in_color_matrix=bt709:out_range=full",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "-",
    ]
    return stack.enter_context(sp.Popen(cmd, stdout=sp.PIPE))


def measure(samples):
    # Use identical low-motion pairs in all cuts. Score both mean pumping
    # and fine residual changes, including codec grain.
    levels = np.array(samples, dtype="f")
    diff = np.diff(levels, axis=0)
    energy = np.sqrt(np.mean(diff**2, axis=(2, 3)))
    quiet = energy[:, 0] <= np.median(energy[:, 0])
    drift = abs(diff.mean(axis=(2, 3)))
    # Remove the brightness and texture-amplitude differences before
    # comparing repeating detail. This still includes actual cloth motion.
    high = np.stack(
        [
            np.stack([f - cv.GaussianBlur(f, (0, 0), 1.15) for f in row])
            for row in levels
        ]
    )
    rms = high.std(axis=(2, 3))
    norm = high / np.maximum(rms[:, :, None, None], 0.1)
    correlation = (norm[1:] * norm[:-1]).mean(axis=(2, 3))
    return {
        label: {
            "quiet_pairs": int(quiet.sum()),
            "mean_texture_correlation": round(float(correlation[quiet, k].mean()), 4),
            "median_texture": round(float(np.median(rms[:, k])), 3),
            "temporal_rms": round(float(np.mean(energy[quiet, k])), 3),
            "p95_brightness_step": round(float(np.percentile(drift[quiet, k], 95)), 3),
            "max_step_vs_control": round(
                float(np.max(np.abs((diff[:, k] - diff[:, 0]).mean(axis=(1, 2))))), 3
            ),
        }
        for k, label in enumerate(LABELS[:-1])
    }


def review():
    samples = {k: [] for k in PATCHES}
    ref = cv.resize(cv.imread(str(PHOTO)), (1920, 1080), interpolation=cv.INTER_CUBIC)[
        Y : Y + H, X : X + W
    ]
    command = FF + [
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-s",
        f"{W * 3}x{(H + 42) * 2}",
        "-r",
        "24",
        "-i",
        "-",
        "-i",
        BASE,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-vf",
        "scale=out_color_matrix=bt709",
        *ENC,
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        "motion.mp4",
    ]
    with ExitStack() as stack:
        streams = [reader(stack, f) for f in FILES]
        writer = stack.enter_context(sp.Popen(command, stdin=sp.PIPE))
        for i in range(360):
            views = [
                np.frombuffer(s.stdout.read(W * H * 3), np.uint8).reshape(H, W, 3)
                for s in streams
            ]
            full = grid([*views, ref])
            writer.stdin.write(full.tobytes())
            if i in [25, 115, 190, 238, 303, 348]:
                cv.imwrite(f"pose-{i}.png", full)
            grey = np.stack([cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in views])
            if i == 0:
                target = grey[0, 123:179, 198:333].copy()
            score = cv.matchTemplate(
                grey[0, 83:219, 138:393], target, cv.TM_CCOEFF_NORMED
            )
            dx, dy = cv.minMaxLoc(score)[3]
            for k, (x1, y1, x2, y2) in PATCHES.items():
                a, b = (dx - 60, dy - 40) if k in ("forehead", "cheek") else (0, 0)
                samples[k].append(grey[:, y1 + b : y2 + b, x1 + a : x2 + a].copy())
        writer.stdin.close()
        assert writer.wait() == 0
        for s in streams:
            assert not s.stdout.read(1) and s.wait() == 0
    results = {k: measure(arr) for k, arr in samples.items()}
    Path("stability.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    review()
