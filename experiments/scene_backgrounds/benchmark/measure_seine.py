"""Read-only diagnostics for the approved 1080p Seine take. Regions are shot-specific."""

import json
import math
import subprocess
import sys

import cv2
import numpy as np

# x0, y0, x1, y1 in display pixels. The river is clear of the passing hull after 7 s.
STATIC = {
    "sky": (560, 19, 660, 50),
    "stone": (18, 592, 390, 606),
    "lamp": (245, 186, 276, 257),
}
MOVING = {
    "traffic": (55, 274, 440, 302),
    "water": (30, 436, 455, 541),
    "through_rail": (216, 657, 255, 709),
    "moored": (1547, 422, 1704, 528),
}


def crop(frame, bounds):
    x, y, right, bottom = bounds
    return frame[y:bottom, x:right]


def opening(y):
    wool = crop(y, (695, 583, 785, 703))
    return {
        "forehead_median": float(np.median(crop(y, (874, 168, 962, 206)))),
        "right_cheek_median": float(np.median(crop(y, (962, 272, 1002, 312)))),
        "sleeve_p05": float(np.percentile(crop(y, (568, 717, 690, 790)), 5)),
        "knit_sigma1_residual_sd": float(
            (wool - cv2.GaussianBlur(wool, (0, 0), 1)).std()
        ),
        "unobstructed_water_median": float(np.median(crop(y, (325, 470, 505, 524)))),
        "sky_median": float(np.median(crop(y, STATIC["sky"]))),
        "lamp_band_pixels_over_220": int(np.count_nonzero(y[180:278, :760] > 220)),
    }


def aligned(frame, n):
    # Invert the approved shot's integration.camera move at the selected 25 Hz tick.
    t = int((n + 0.5) * 25 / 24) / 25
    p = t / 15
    z = 1.005 + 0.006 * p * p * (3 - 2 * p)
    mat = cv2.getRotationMatrix2D((959.5, 539.5), 0, z)
    mat[:, 2] += [
        1.62 * math.sin(0.55 * t) + 0.32 * math.sin(1.24 * t + 0.31),
        1.23 * math.sin(0.72 * t + 0.19) + 0.22 * math.sin(1.37 * t),
    ]
    return cv2.warpAffine(
        frame, mat, (1920, 1080), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    )


def measure(path):
    regions = {**STATIC, **MOVING}
    motion = {k: [] for k in regions}
    result = {}
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-nostdin",
        "-i",
        path,
        "-an",
        "-vf",
        "scale=in_color_matrix=bt709:out_range=full",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as pipe:
        for n in range(360):
            rgb = np.frombuffer(pipe.stdout.read(1920 * 1080 * 3), np.uint8).reshape(
                1080, 1920, 3
            )
            if n == 0 or n >= 168:
                y = rgb @ np.array([0.2126, 0.7152, 0.0722], "f")
                if n == 0:
                    result["opening"] = opening(y)
                    continue
                stable = aligned(y, n)
                for key, region in regions.items():
                    motion[key].append(crop(stable, region).copy())
        if pipe.stdout.read(1) or pipe.wait():
            raise ValueError("Expected exactly 360 decoded frames")
    result["seconds_7_to_15"] = {}
    for key, frames in motion.items():
        stack = np.stack(frames)
        result["seconds_7_to_15"][key] = {
            "mean_pixel_temporal_sd": float(stack.std(axis=0).mean()),
            "largest_mean_step": float(
                np.max(np.abs(np.diff(stack.mean(axis=(1, 2)))))
            ),
        }
    return result


if __name__ == "__main__":
    cv2.setNumThreads(2)
    print(json.dumps(measure(sys.argv[1]), indent=2))
