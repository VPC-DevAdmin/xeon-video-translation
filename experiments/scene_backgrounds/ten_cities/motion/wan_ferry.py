"""Read and register each Wan take against its real first-frame cabin."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

TAKES = 4
LENGTH = 101
STARTS = (0, 87, 174, 261)
PX_PER_FRAME = 25.7 / 24
ASSETS = tuple(
    f"pass{i}{suffix}"
    for i in range(TAKES)
    for suffix in (".json", "-start.png", "-end.png", "-a.mp4")
)


def peak(v, k):
    if k == 0 or k == len(v) - 1:
        return 0.0
    a, b, c = v[k - 1 : k + 2]
    return float(np.clip((a - c) / min(2 * (a + c - 2 * b), -1e-8), -0.5, 0.5))


def locate(template, image):
    response = cv.matchTemplate(image, template, cv.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv.minMaxLoc(response)
    return u + peak(response[v], u), v + peak(response[:, u], v), score


class Passage:
    def __init__(self, i):
        self.name = f"pass{i}"
        spec = json.loads(Path(self.name + ".json").read_text())
        self.start = spec["start"]
        assert self.start == STARTS[i] and spec["frames"] == LENGTH
        x0, y0, x1, y1 = spec["native_xyxy"]
        assert y0 == 388 and (x1 - x0, y1 - y0) == (640, 192)
        self.x0 = x0
        self.anchor = cv.imread(self.name + "-start.png")
        cap = cv.VideoCapture(self.name + "-a.mp4")
        assert cap.isOpened() and cap.get(cv.CAP_PROP_FPS) == 24
        self.frames = []
        self.raw = []
        # Wide enough to avoid a one-window shift on the repeated mullions.
        ref = cv.cvtColor(self.anchor, cv.COLOR_BGR2GRAY)
        patch = ref[66:108, 151:412]
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (288, 960, 3)
            rgb = cv.resize(frame, (640, 192), interpolation=cv.INTER_AREA)
            gray = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
            dx, dy, score = locate(patch, gray[48:126])
            self.raw.append([dx - 151, dy + 48 - 66, score])
            self.frames.append(rgb[:, :, ::-1].copy())
        cap.release()
        assert len(self.frames) == LENGTH
        self.raw = np.array(self.raw)

    def describe(self):
        xy = self.raw[:, :2]
        motion = np.diff(xy, axis=0)
        expected = PX_PER_FRAME * np.arange(LENGTH)
        return {
            "minimum_match": self.raw[:, 2].min(),
            "displacement": xy[-1] - xy[0],
            "max_path_error": np.max(np.abs(xy[:, 0] - expected)),
            "vertical_range": np.ptp(xy[:, 1]),
            "frame_steps": np.percentile(motion[:, 0], [0, 5, 50, 95, 100]),
            "path": xy[::10, 0],
        }


if __name__ == "__main__":
    cv.setNumThreads(2)
    np.set_printoptions(precision=2)
    sheets = []
    for i in range(TAKES):
        take = Passage(i)
        print(take.name, take.describe(), flush=True)
        np.savetxt(take.name + "-path.csv", take.raw, delimiter=",")
        sheets.append(
            np.vstack([take.frames[k][36:176, :, ::-1] for k in [0, 25, 50, 75, 100]])
        )
    cv.imwrite("actions.png", np.vstack([np.hstack(sheets[:2]), np.hstack(sheets[2:])]))
