"""Deliver the V23All traffic and interaction pair plus a synchronized inspection reel."""

import json
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from bridge import CARS, deck
from review import FF, deliver, header, packet, reader, verify


def scale(img, w, h):
    return cv.resize(
        img, (w, h), interpolation=cv.INTER_AREA if img.shape[1] > w else cv.INTER_CUBIC
    )


def pane(frame, title):
    return np.vstack(
        [
            header(768, title),
            scale(frame, 768, 432),
            scale(frame[715:970, 852:1236], 768, 510),
        ]
    )


def build():
    h, i = [deliver(name) for name in ["V23H", "V23I"]]
    orig = Path("V23All-English.mp4")
    compare = Path("V23HI-comparison.mp4")
    assert packet(h, "a") == packet(i, "a") == packet(orig, "a")
    cmd = FF + [
        "-f",
        "rawvideo",
        "-s",
        "1536x984",
        "-pix_fmt",
        "bgr24",
        "-r",
        "24",
        "-i",
        "-",
        "-i",
        h,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-vf",
        "scale=out_color_matrix=bt709",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "14",
        "-threads",
        "5",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        compare,
    ]
    bridge = Path("V23H-arches.mp4")
    zoom = [*cmd]
    zoom[zoom.index("1536x984")] = "1440x816"
    zoom[-1] = bridge
    samples = []
    activity = []
    reports = []
    with ExitStack() as stack:
        players = [reader(stack, p) for p in [orig, h, i]]
        out = stack.enter_context(sp.Popen(cmd, stdin=sp.PIPE))
        crop = stack.enter_context(sp.Popen(zoom, stdin=sp.PIPE))
        for n in range(360):
            a, b, c = [
                np.frombuffer(p.stdout.read(1080 * 1920 * 3), np.uint8).reshape(
                    1080, 1920, 3
                )
                for p in players
            ]
            pair = np.hstack(
                [
                    pane(b, "V23H    /    Traffic"),
                    pane(c, "V23I    /    Traffic + leaves"),
                ]
            )
            out.stdin.write(memoryview(pair))
            strip = np.vstack(
                [
                    header(
                        1440,
                        f"V23H    /    Tower Bridge                                          {n / 24:05.2f} s",
                    ),
                    scale(b[238:624, 120:1080], 1440, 579),
                    scale(b[496:561, 280:760], 1440, 195),
                ]
            )
            crop.stdin.write(memoryview(strip))
            if n == 288:
                cv.imwrite("V23I-elbow.png", pair)
            if n in (283, 286, 288, 290, 293, 295):
                samples.append(c[705:975, 864:1134])
            if n in (36, 58, 126, 144, 185, 239, 288):
                cv.imwrite(f"V23I-{n}.jpg", c, [1, 98])
            delta = np.abs(
                c[745:943, 957:1100].astype("f") - b[745:943, 957:1100]
            ).mean(2)
            sleeve = b[745:943, 957:1100].mean(2) < 67
            activity.append(int(((delta > 18) & sleeve).sum()))
            # Compare delivered tower and roadway pixels to All during passage.
            diff = np.abs(a[525:556].astype("f") - b[525:556]).mean(2)
            for k, car in enumerate(CARS):
                x = round(car.position(n / 24))
                if 298 <= x < 758:
                    y = round(deck(x)) - 525
                    reports.append(
                        (n, k, x, float(diff[y - 5 : y, x - 6 : x + 6].mean()))
                    )
        for p in [out, crop]:
            p.stdin.close()
            assert p.wait() == 0
        for p in players:
            assert not p.stdout.read(1) and p.wait() == 0
    verify(compare, (1536, 984))
    verify(bridge, (1440, 816))
    cv.imwrite(
        "V23I-sequence.png", np.vstack([np.hstack(samples[:3]), np.hstack(samples[3:])])
    )
    np.savetxt(
        "V23H-route.csv",
        reports,
        delimiter=",",
        fmt=["%d", "%d", "%d", "%.3f"],
        header="tick,car,x,mean_absolute_difference_from_All",
    )
    ticks = np.flatnonzero(np.array(activity) > 50)
    print("Sleeve exposure ticks", ticks, flush=True)
    assert len(ticks) and min(ticks) > 276 and max(ticks) < 302
    Path("V23I-coverage.json").write_text(
        json.dumps({"changed_sleeve_pixels": activity})
    )


if __name__ == "__main__":
    build()
