"""Local background-only render from the approved 100% B take.

Reproject B and C through the shared lens. Apply their difference to the
existing YUV samples. Keep a conservative protected envelope for Parth.
"""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from river import Scene, smooth
from seine_c import Evening, lamp_energy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "london_lounge"))
from integration import camera
from review_seine import FF, packet, verify

W, H = 1920, 1080
LUMA = np.array([0.2126, 0.7152, 0.0722], "f")
SOURCE = "SeineB-English.mp4"
OUT = "SeineC-English.mp4"


def blur(rgb, k):
    return cv.blur(rgb, (k, k), borderType=cv.BORDER_REPLICATE)


def curve(rgb):
    y = (rgb @ LUMA).clip(0, 1)
    rgb *= (1 + 0.08 * (y - 0.18) / (y + 0.18) * (1 - y))[:, :, None]
    y = (rgb @ LUMA).clip(0, 1)
    ev = (
        0.175 * (y - 0.155) / (y + 0.155) * (1 - y)
        - 0.11 * ((y - 0.49) / 0.51).clip(0, 1) ** 2
    )
    rgb *= np.exp2(0.33 * ev)[:, :, None]
    y = (rgb @ LUMA).clip(0, 1)
    rgb += 0.061 * 0.78 * (blur(rgb, 3) - rgb)
    rgb *= (1 - 0.048 * 0.78 * np.maximum((y - 0.55) / 0.45, 0) ** 2)[:, :, None]
    return rgb


def view(rgb, depth, energy):
    z = rgb.astype("f") / 255
    z = np.where(z < 0.081, z / 4.5, ((z + 0.099) / 1.099) ** (1 / 0.45))
    if energy is not None:
        z[160:320] += energy
    near = blur(blur(z, 5), 5)
    mid = blur(blur(near, 7), 7)
    far = blur(blur(mid, 9), 7)
    result = near + (mid - near) * (depth * 2).clip(0, 1)
    result += (far - result) * (depth * 2 - 1).clip(0, 1)
    return curve(result)


def project(linear, mat):
    frame = cv.warpAffine(
        linear, mat, (W, H), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
    ).clip(0, 1)
    return np.where(frame < 0.018, 4.5 * frame, 1.099 * frame**0.45 - 0.099)


def envelope():
    # Taper the pass to zero outside the safe background. No keying of
    # hair or clothing. In particular the lamp next to the head is protected.
    y, x = np.indices((H, W), dtype="f")
    left = np.interp(
        y[:, 0], [0, 300, 374, 439, 545, 655, 1080], [744, 744, 715, 584, 486, 414, 414]
    ).astype("f")
    right = np.interp(
        y[:, 0],
        [0, 310, 370, 432, 557, 660, 1080],
        [1096, 1096, 1138, 1288, 1374, 1445, 1445],
    ).astype("f")
    return smooth(np.maximum(left[:, None] - x, x - right[:, None]) / 42)


class Delta:
    def __init__(self):
        self.b = Scene()
        self.c = Evening()
        self.mask = envelope()
        self.energy = lamp_energy()
        self.depth = (
            cv.resize((self.b.depth * 255).astype("uint8"), (W, H))[:, :, None].astype(
                "f"
            )
            / 255
        )

    def frame(self, index):
        t = int((index + 0.5) * 25 / 24) / 25
        zoom, dx, dy = camera(t)
        mat = cv.getRotationMatrix2D((959.5, 539.5), 0, zoom)
        mat[:, 2] += [dx, dy]

        def sample(scene, energy):
            rgb = cv.resize(scene.draw(t), (W, H), interpolation=cv.INTER_LANCZOS4)
            return project(view(rgb, self.depth, energy), mat)

        change = sample(self.c, self.energy) - sample(self.b, None)
        return self.mask[:, :, None] * change


def apply_delta(yuv, delta):
    # Rec.709 limited range. Avoid another RGB round trip on the presenter.
    n = W * H
    y = delta @ LUMA

    def add(start, stop, d):
        src = yuv[start:stop]
        src[:] = (src + d.ravel().round()).clip(0, 255).astype("uint8")

    add(0, n, y * 219)
    for i, channel in enumerate([2, 0]):
        d = cv.resize(
            (delta[:, :, channel] - y) * (112 / (1 - LUMA[channel])),
            (W // 2, H // 2),
            interpolation=cv.INTER_AREA,
        )
        add(n + i * n // 4, n + (i + 1) * n // 4, d)


def run(limit):
    size = W * H * 3 // 2
    scene = Delta()
    out = OUT if limit == 360 else "C-preview.mp4"
    read = FF + [
        "-i",
        SOURCE,
        "-frames:v",
        str(limit),
        "-pix_fmt",
        "yuv420p",
        "-f",
        "rawvideo",
        "-",
    ]
    write = FF + [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "24",
        "-s",
        "1920x1080",
        "-i",
        "-",
        "-i",
        SOURCE,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:a",
        "copy",
        "-c:v",
        "libx264",
        "-crf",
        "10",
        "-tune",
        "grain",
        "-preset",
        "fast",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-movflags",
        "+faststart",
        "-metadata",
        "comment=Seine C, original English presenter from B with generated scenery and layered motion",
        out,
    ]
    with sp.Popen(read, stdout=sp.PIPE) as src, sp.Popen(write, stdin=sp.PIPE) as dst:
        for i in range(limit):
            raw = src.stdout.read(size)
            assert len(raw) == size
            frame = np.frombuffer(raw, "uint8").copy()
            apply_delta(frame, scene.frame(i))
            dst.stdin.write(frame.tobytes())
            if i % 48 == 0:
                print(i, flush=True)
        dst.stdin.close()
        assert dst.wait() == 0 and src.wait() == 0
    if limit == 360:
        verify(out)
        assert packet(out, "a") == packet(SOURCE, "a")
        Path("SeineC.local.json").write_text(
            json.dumps(
                {
                    "base": SOURCE,
                    "base_video": packet(SOURCE, "v"),
                    "scale": 1.0,
                    "method": "local B/C background difference",
                    "camera": "SeineB",
                    "fps": 24,
                    "frames": 360,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    cv.setNumThreads(3)
    run(1 if "--preview" in sys.argv else 360)
