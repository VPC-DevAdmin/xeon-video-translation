"""Calibrated E5 shot only. Build a shared set of 25 Hz treatment layers."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from crop import (
    COUNT,
    FIRST,
    LENGTH,
    RATE,
    SECONDS,
    SIDE,
    SOURCE,
    START,
    baseline,
    center_index,
    digest,
    reader,
)

WEIGHTS = {"V20A": 0.2, "V20B": 0.4, "V20C": 0.6, "V20D": "adaptive", "V20E": "face"}
if SECONDS == 15:
    WEIGHTS = {"V20C": 0.6, "V21": "combined"}
V21 = {"skin": 0.60, "chin": 0.35, "protect_below": 0.90, "full_protection": 0.45}
MODEL = "seedvr2_ema_3b_fp16.safetensors"
VAE = "ema_vae_fp16.safetensors"


def smooth(x, sigma):
    return cv.GaussianBlur(x, (0, 0), sigma)


def masks():
    # Registered 416x416 track. No hair, silhouette, ears, eyes or mouth in A-D.
    yy, xx = np.indices((SIDE, SIDE), dtype=np.float32)

    def oval(x, y, a, b, feather=0.18):
        r = np.hypot((xx - x) / a, (yy - y) / b)
        v = np.clip((1 - r) / feather, 0, 1)
        return v * v * (3 - 2 * v)

    face = oval(207, 231, 106, 154, 0.16)
    forehead = oval(201, 144, 79, 34, 0.32)
    cheeks = oval(139, 264, 33, 33, 0.36) + oval(264, 259, 40, 33, 0.36)
    chin = oval(204, 355, 58, 23, 0.36)
    skin = np.minimum(face, forehead + cheeks + chin)
    # Leave generous space at maximum mouth opening and beneath both eyelids.
    skin[175:232] = 0
    skin[286:343, 145:267] = 0
    skin = np.minimum(skin, smooth(skin, 2))
    return face, skin, np.clip(0.85 * forehead + 0.68 * cheeks + 0.42 * chin, 0, 1)


def texture(original, restored):
    # Isolate changed luma at fine scales, suppress strong contours and cap outliers.
    diff = (restored.astype("f") - original) @ np.array([0.2126, 0.7152, 0.0722], "f")
    return np.clip(diff - smooth(diff, 1.65), -12, 12)


def motion_evidence(gray, detail, neighbors):
    yy, xx = np.indices(gray.shape, dtype="f")
    support = np.ones_like(xx)
    aligned = []
    for other, delta in neighbors:
        flow = cv.calcOpticalFlowFarneback(gray, other, None, 0.5, 3, 17, 3, 5, 1.1, 0)
        u, v = xx + flow[:, :, 0], yy + flow[:, :, 1]
        prev = cv.remap(delta, u, v, cv.INTER_LINEAR)
        aligned.append(prev)
        mismatch = abs(cv.remap(other, u, v, cv.INTER_LINEAR).astype("f") - gray)
        error = smooth(abs(prev - detail), 2.5)
        motion = np.hypot(flow[:, :, 0], flow[:, :, 1])
        support = np.minimum(
            support,
            1
            / (
                1
                + (motion / 2.5) ** 2
                + (error / 3) ** 2
                + (smooth(mismatch, 2) / 9) ** 2
            ),
        )
    return support, 0.6 * detail + 0.2 * aligned[0] + 0.2 * aligned[1]


def adaptive(gray, detail, neighbors, spatial):
    support, filtered = motion_evidence(gray, detail, neighbors)
    return spatial * support * filtered


def combined(detail, support, filtered, skin):
    """Keep C on consistent detail, transition to D's motion protection elsewhere."""
    span = V21["protect_below"] - V21["full_protection"]
    t = np.clip((V21["protect_below"] - support) / span, 0, 1)
    t = t * t * (3 - 2 * t)
    # Row 330 lies in the gap between registered cheek and chin masks.
    gain = np.full_like(detail, V21["skin"])
    gain[330:] = V21["chin"]
    return skin * gain * ((1 - t) * detail + t * support * filtered)


def prepare():
    meta = baseline()
    track = json.loads(Path("track.json").read_text())
    if (
        track["source"] != meta["analysis"]["source"]
        or track["first"] != FIRST
        or track["sha256"] != digest("track.mkv")
    ):
        raise ValueError("Stale track")
    files = sorted(Path("restored").rglob("*.png"))
    if len(files) != LENGTH or len(track["track"]) != LENGTH:
        raise ValueError((len(files), len(track["track"])))
    cv.setNumThreads(2)
    folder = Path("cache")
    folder.mkdir(exist_ok=True)
    face, skin, spatial = masks()
    restored_hash = hashlib.sha256()
    frames = []
    reference = cv.VideoCapture("track.mkv")
    for j, file in enumerate(files):
        ok, bgr = reference.read()
        if not ok:
            raise ValueError("Short input")
        original = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        output = cv.imread(str(file))
        if output.shape != (SIDE * 2, SIDE * 2, 3):
            raise ValueError(output.shape)
        restored_hash.update(output)
        rgb = cv.cvtColor(
            cv.resize(output, (SIDE, SIDE), interpolation=cv.INTER_AREA),
            cv.COLOR_BGR2RGB,
        )
        frames.append(
            (
                original,
                rgb,
                cv.cvtColor(original, cv.COLOR_RGB2GRAY),
                texture(original, rgb),
            )
        )
    reference.release()
    errors = []
    with reader(SOURCE, START, source=True) as read:
        for i in range(START, START + COUNT):
            j = center_index(i, RATE) - FIRST
            x, y, _confidence = track["track"][j]
            original, rgb, gray, detail = frames[j]
            current = read()[y : y + SIDE, x : x + SIDE]
            if not np.array_equal(current, original):
                raise ValueError(
                    (
                        "Native source mismatch",
                        i,
                        j,
                        float(abs(current.astype("f") - original).mean()),
                    )
                )
            neighbors = [frames[j - 1][2:], frames[j + 1][2:]]
            if SECONDS == 15:
                support, filtered = motion_evidence(gray, detail, neighbors)
                layers = {"combined": combined(detail, support, filtered, skin)}
            else:
                layers = {
                    "rgb": rgb,
                    "adaptive": adaptive(gray, detail, neighbors, spatial) * skin,
                }
            error = abs(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype("f") - gray)
            errors.append(float(np.mean(error[face > 0.95])))
            np.savez(
                folder / f"{i}.npz",
                xy=[x, y],
                delta=detail * skin,
                **layers,
            )
            if i - START in (0, 46, 120, 180, 245, 300, 374):
                overlay = original.copy()
                overlay[:, :, 1] = np.clip(overlay[:, :, 1] + skin * 95, 0, 255)
                cv.imwrite(
                    f"check{i}.png", np.hstack([original, rgb, overlay])[:, :, ::-1]
                )
    audit = {
        "model": MODEL,
        "model_sha256": digest(Path("models") / MODEL),
        "vae_sha256": digest(Path("models") / VAE),
        "source": track["source"],
        "track": track["sha256"],
        "restored_sha256": restored_hash.hexdigest(),
        "source_matches": COUNT,
        "mean_error": float(np.mean(errors)),
        "max_error": max(errors),
        "cache": [digest(folder / f"{i}.npz") for i in range(START, START + COUNT)],
    }
    if SECONDS == 15:
        audit["combined_settings"] = V21
    print(audit["mean_error"], audit["max_error"])
    (folder / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    prepare()
