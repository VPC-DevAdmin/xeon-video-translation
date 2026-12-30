"""Publish and compare the 15s V20C / V21 runs from the v21 review folder."""

import json
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver import BASE, ENC, FF, audio
from reference import PHOTO, frame, stats
from review import PATCHES, H, W, X, Y, panel

NAMES = ("V20C", "V21")
VIDEOS = [Path(n + "-English.mp4") for n in NAMES]
TITLES = ("V20C   /   60%", "V21   /   protected", "AI photo   /   still")
ROIS = {**PATCHES, "chin": (154, 288, 201, 302)}
FRAMES = 360
SAMPLES = (0, 44, 63, 115, 148, 190, 238, 278, 303, 342, 348, 359)


def verify(path, shape):
    v, a = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]
        )
    )["streams"]
    assert (v["width"], v["height"]) == shape
    assert (
        int(v["nb_frames"]),
        v["avg_frame_rate"],
        float(v["duration"]),
        float(a["duration"]),
    ) == (FRAMES, "24/1", 15, 15)
    assert audio(path) == audio(BASE)


def deliver():
    base = json.loads(BASE.with_name("V19Mix.scene.json").read_text())
    assert base["profile"]["scale"] == 0.85 and base["windows"] == [
        {"start": 437, "end": 812, "edit_sha256": []}
    ]
    shared = None
    for name, path, weight in zip(NAMES, VIDEOS, (0.6, "combined")):
        audit = json.loads(Path(name + ".scene.json").read_text())
        layers = audit.pop("restoration")
        assert audit == dict(base, scene=name)
        assert layers.pop("weight") == weight and layers["source_matches"] == 375
        assert layers["source"] == base["analysis"]["source"]
        assert (
            layers["combined_settings"]["chin"] == 0.35
            and layers["combined_settings"]["skin"] == 0.60
        )
        shared = shared or layers
        assert shared == layers
        sp.run(
            FF
            + [
                "-i",
                name + ".mp4",
                "-i",
                BASE,
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-vf",
                "fps=24",
                *ENC,
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                "-metadata",
                f"comment={name} original English, AI facial detail and generated London background",
                path,
            ],
            check=True,
        )
        verify(path, (1920, 1080))
        print(path, flush=True)


def stream(stack, path):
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


def gray(img):
    return (img @ np.array([0.0722, 0.7152, 0.2126], dtype="f")).astype("f")


def high(y):
    return y - cv.GaussianBlur(y, (0, 0), 1.15)


def summarize(rows):
    result = {}
    for key, values in rows.items():
        speed, texture, rms, corr, step = map(np.asarray, zip(*values))
        moving = speed >= np.quantile(speed, 0.75)
        result[key] = {}
        for k, name in enumerate([*NAMES, "V19Mix"]):
            result[key][name] = {
                "median_texture": float(np.median(texture[:, k])),
                "mean_residual": float(rms[:, k].mean()),
                "moving_residual": float(rms[moving, k].mean()),
                "moving_correlation": float(corr[moving, k].mean()),
                "p95_residual": float(np.percentile(rms[:, k], 95)),
                "max_brightness_step_vs_original": float(
                    abs(step[:, k] - step[:, 2]).max()
                ),
                "peak_residual_frame": int(np.argmax(rms[:, k])) + 1,
            }
    return result


def analyze():
    # Estimate flow only on the unenhanced delivery to keep alignment identical.
    yy, xx = np.indices((H, W), dtype="f")
    rows = {key: [] for key in ROIS}
    still = cv.resize(
        cv.imread(str(PHOTO)), (1920, 1080), interpolation=cv.INTER_CUBIC
    )[Y : Y + H, X : X + W]
    out = "V21-comparison.mp4"
    cmd = FF + [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{W * 3}x{H + 38}",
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
        out,
    ]
    with ExitStack() as stack:
        streams = [stream(stack, path) for path in [*VIDEOS, BASE]]
        writer = stack.enter_context(sp.Popen(cmd, stdin=sp.PIPE))
        prev_ref = prev_lum = prev_hi = None
        for i in range(FRAMES):
            images = [
                np.frombuffer(s.stdout.read(H * W * 3), np.uint8).reshape(H, W, 3)
                for s in streams
            ]
            row = np.hstack(
                [panel(im, label) for im, label in zip([*images[:2], still], TITLES)]
            )
            writer.stdin.write(row.tobytes())
            if i in SAMPLES:
                cv.imwrite(f"pose-{i}.png", row)
            lum = np.stack([gray(im) for im in images], axis=-1)
            ref = lum[:, :, 2].astype("uint8")
            hi = high(lum)
            if i == 0:
                template = ref[140:198, 110:235].copy()
            else:
                _, score, _, (x, y) = cv.minMaxLoc(
                    cv.matchTemplate(ref, template, cv.TM_CCOEFF_NORMED)
                )
                if score < 0.65:
                    raise ValueError(("Tracking", i, score))
                flow = cv.calcOpticalFlowFarneback(
                    ref, prev_ref, None, 0.5, 3, 17, 3, 5, 1.1, 0
                )
                u, v = xx + flow[:, :, 0], yy + flow[:, :, 1]
                aligned = cv.remap(prev_hi, u, v, cv.INTER_LINEAR)
                step = lum - cv.remap(prev_lum, u, v, cv.INTER_LINEAR)
                for key, (a, b, c, d) in ROIS.items():
                    roi = np.s_[b + y - 140 : d + y - 140, a + x - 110 : c + x - 110]
                    now, old = hi[roi], aligned[roi]
                    speed = np.linalg.norm(flow[roi], axis=-1).mean()
                    rms = np.sqrt(((now - old) ** 2).mean(axis=(0, 1)))
                    texture = now.std(axis=(0, 1))
                    cov = ((now - now.mean((0, 1))) * (old - old.mean((0, 1)))).mean(
                        (0, 1)
                    )
                    corr = cov / np.maximum(texture * old.std(axis=(0, 1)), 0.01)
                    rows[key].append(
                        (speed, texture, rms, corr, step[roi].mean((0, 1)))
                    )
            prev_ref, prev_lum, prev_hi = ref, lum, hi
        writer.stdin.close()
        assert writer.wait() == 0
        for s in streams:
            assert not s.stdout.read(1) and s.wait() == 0
    verify(out, (3 * W, H + 38))
    results = summarize(rows)
    Path("stability.json").write_text(json.dumps(results, indent=2))
    shots = [frame(p) for p in VIDEOS] + [cv.imread(str(PHOTO))]
    reference = {k: stats(f) for k, f in zip([*NAMES, "AI photo"], shots)}
    Path("reference.json").write_text(json.dumps(reference, indent=2))
    tiles = []
    for shot, name in zip(shots, TITLES):
        wide = cv.resize(shot, (604, 340), interpolation=cv.INTER_AREA)
        face = cv.resize(
            shot[180:482, 997:1299], (604, 604), interpolation=cv.INTER_CUBIC
        )
        tiles.append(panel(np.vstack([wide, face]), name))
    cv.imwrite("V21-comparison.png", np.hstack(tiles))
    for key, v in results.items():
        print(key, [[round(j, 3) for j in w.values()] for w in v.values()])
    for k, v in reference.items():
        print(k, [v[n] for n in ("forehead", "left", "right", "chin")])


if __name__ == "__main__":
    cv.setNumThreads(2)
    deliver()
    analyze()
