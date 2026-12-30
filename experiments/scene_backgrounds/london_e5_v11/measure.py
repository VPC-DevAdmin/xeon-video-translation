"""Descriptive single-frame comparison. Run from any directory with local E5 media."""
from pathlib import Path
import cv2 as cv
import numpy as np

SCENE = (Path(__file__).resolve().parents[3] / "artifacts/review/scene-dec10"
         / "london-wan-stills/london-e5-05")
# Half-open rectangles in the V9E 1920x1080 frame, inset to avoid the silhouette.
REGIONS = {
    "river-side knit": (1080, 649, 1197, 765),
    "wall-side knit": (1485, 636, 1570, 752),
    "brick": (870, 285, 951, 505),
    "paving": (760, 852, 940, 912),
    "bridge": (545, 210, 702, 490),
    "window": (1005, 222, 1154, 411),
    "forehead": (1301, 313, 1383, 352),
    "collar and mic": (1254, 550, 1418, 660),
}


def load(path):
    image = cv.imread(str(SCENE / path))
    if image is None:
        raise FileNotFoundError(SCENE / path)
    return image


def frame(path):
    video = cv.VideoCapture(str(SCENE / path))
    try:
        for _ in range(120):
            if not video.grab():
                raise ValueError(path)
        ok, image = video.read()
        if not ok or image.shape[:2] != (1080, 1920):
            raise ValueError(path)
        return image
    finally:
        video.release()


def stats(image, size, names):
    # Byte-range Rec.709 luma proxy, without a transfer-function conversion.
    y = cv.resize(image, size, interpolation=cv.INTER_AREA).astype(np.float32)
    y = y @ np.array([.0722, .7152, .2126], dtype=np.float32)
    band = cv.GaussianBlur(y, (0, 0), 1) - cv.GaussianBlur(y, (0, 0), 4)
    for name in names:
        rect = REGIONS[name]
        x, t, r, b = np.rint(np.array(rect)*np.tile(size, 2)/[1920, 1080, 1920, 1080]).astype(int)
        print(f"{name:20} {y[t:b,x:r].mean():6.1f} {band[t:b,x:r].std():6.2f}")


if __name__ == "__main__":
    target = load("reference/London-E5-target.png")
    size = target.shape[1::-1]
    print("Comparison size", size, "columns are mean Y and band standard deviation")
    plate = ["brick", "paving", "bridge", "window"]
    presenter = [name for name in REGIONS if name not in plate]
    for label, image, names in [
        ("V9E export", load("reference/V9E-4.8s.png"), REGIONS),
        ("V9E before encoding", load("v9/stills/V9E-120.png"), REGIONS),
        ("Generated reference", target, REGIONS),
        ("Source presenter, subject regions only", cv.copyMakeBorder(
            frame("v8/new85.mp4")[:, :-36], 0, 0, 36, 0, cv.BORDER_REPLICATE), presenter),
        ("Source plate, background regions only", frame("v8/V8B.mp4"), plate),
    ]:
        print(label)
        stats(image, size, names)
