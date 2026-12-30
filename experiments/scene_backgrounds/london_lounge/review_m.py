"""Compare the decoded L and M renders on the same moving strip of walnut."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver_lounge import header, lum, packet, publish
from integration import M_SHADOW_GAIN
from review_d import comparison
from review_f import close_up

NAMES = ["LoungeL-English.mp4", "LoungeM-English.mp4"]
LABELS = ("L   /   Original shadow", "M   /   25% more light blocked")


def review():
    base, edit = [json.loads(Path(f"Lounge{k}.scene.json").read_text()) for k in "LM"]
    assert base["profile"]["scale"] == 0.85 and base["scene"] == "LoungeL"
    assert edit == dict(
        base, integration=dict(base["integration"], shadow_gain=M_SHADOW_GAIN)
    )
    publish("LoungeM")
    assert packet(NAMES[0], "a") == packet(NAMES[1], "a")
    samples = []

    def observe(i, frames):
        # Register the right ear on L, then sample both videos outside it.
        red = frames[0][396:419, 1390:1480, 2].mean(0)
        ear = 1390 + int(np.flatnonzero(red > 125)[-1])
        regions = [
            np.s_[396:419, ear + 7 : ear + 17],
            np.s_[168:230, 980:1110],
            np.s_[314:331, 1300:1342],
        ]
        samples.append([[lum(f[p]).mean() for f in frames] for p in regions])
        if i == 101:
            pair = np.hstack(
                [
                    np.vstack([header(560, label), f[172:748, 1070:1630]])
                    for f, label in zip(frames, LABELS)
                ]
            )
            cv.imwrite("LM-shadow.png", pair)

    comparison(NAMES, "LM", LABELS, observe)
    data = np.array(samples)
    delta = data[:, :, 0] - data[:, :, 1]
    report = {
        "median_luma_L_M": dict(
            zip(("shadow", "wall", "forehead"), np.median(data, axis=0).tolist())
        ),
        "median_shadow_drop": float(np.median(delta[:, 0])),
        "darker_frames": int((delta[:, 0] > 0).sum()),
        "max_control_delta": float(np.abs(delta[:, 1:]).max()),
    }
    print(report, flush=True)
    Path("lounge-m.json").write_text(json.dumps(report, indent=2))
    close_up("LM", NAMES)


if __name__ == "__main__":
    cv.setNumThreads(1)
    review()
