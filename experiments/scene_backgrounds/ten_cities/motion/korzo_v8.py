"""Budapest V8E. Change only the near iron, before river compositing."""

import numpy as np

from cities import H, W, blur, mix, ramp
from track_camera import PerspectiveKorzo, project_foreground


def near_iron():
    # Define the support in Korzo.png coordinates. Include the lower rail
    # connections but stop at the kerb. Project it with the original camera.
    y, x = np.indices((H, W), dtype="f")
    post = np.minimum.reduce([abs(x - i) for i in (202, 840, 1474)])
    support = ((post < 60) & (y > 458)) | ((post < 95) & (y > 757))
    support |= (abs(y - 597) < 28) | (abs(y - 719) < 29)
    for i in (526, 1164):
        support |= (abs(x - i) < 33) & (y > 649) & (y < 799)
    mask = blur(support.astype("f"), 5) * (1 - ramp(y, 836, 859))
    return project_foreground(mask[..., None])


class SofterKorzo(PerspectiveKorzo):
    def __init__(self):
        super().__init__()
        # The perspective transform already stretches the left post. Add less
        # there. Keep RGB premultiplied and filter coverage with the same PSF.
        x = np.arange(W, dtype="f")[None, :]
        softened = mix(blur(self.fg, 1.65), blur(self.fg, 2.65), ramp(x, 130, 1460))
        self.fg = mix(self.fg, softened, near_iron())


def prepare(plate, output):
    """Apply only the V8E difference to the locked, lossless V7 background."""
    import cv2 as cv

    from korzo import FRAMES, foreground, source_offset

    cv.setNumThreads(3)
    scene = SofterKorzo()
    original = project_foreground(foreground(True))
    softer = scene.fg
    stream = cv.VideoCapture(str(plate))
    for n in FRAMES:
        end = source_offset(n)
        for j in range(max(0, end - 3), end + 1):
            tick = int((j + 0.5) * 24 / 25)
            stream.set(cv.CAP_PROP_POS_FRAMES, j)
            ok, decoded = stream.read()
            if not ok:
                raise ValueError(f"Missing plate frame {j}")
            reference = decoded[:, :, ::-1]
            scene.fg = original
            check = scene.draw(tick).astype("int16")
            error = abs(check - reference)
            if error.mean() > 0.1 or error.max() > 4:
                raise ValueError("C03b reconstruction differs from locked plate")
            scene.fg = softer
            delta = scene.draw(tick) - check
            assert not np.any(delta[:500])
            rgb = (reference + delta).clip(0, 255).astype("uint8")
            if not cv.imwrite(str(output / f"iron-{j}.png"), rgb[:, :, ::-1]):
                raise OSError(output)
    stream.release()


if __name__ == "__main__":
    import sys
    from pathlib import Path

    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
