"""Build the isolated D, G and joint DG plates in the calibrated E5 workspace."""

import subprocess as sp
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "london_e5_v18"))
sys.path.insert(0, str(ROOT / "london_e5_v22"))
from cut import MARKS, action
from plates import Empty, Flock, Weather, blur, weather_v17


def skyline(clean):
    # Trace the actual gaps between the six roofs. Coordinates taken from
    # a 2x view of the strip starting at x=190. Preserve railing apertures.
    shape = clean[:520, 192:758].shape
    a = clean[:520, 192:758].astype("f")
    m = np.ones(shape[:2], "f")

    def cover(points):
        cv.fillPoly(m, [np.rint(np.array(points) / 2 - [2, 0]).astype("int32")], 0.0)

    cover(
        [
            (74, 1040),
            (74, 575),
            (93, 503),
            (114, 575),
            (133, 535),
            (149, 548),
            (189, 451),
            (229, 455),
            (273, 551),
            (298, 590),
            (320, 518),
            (342, 592),
            (333, 1040),
        ]
    )
    cover(
        [
            (754, 1040),
            (747, 514),
            (770, 431),
            (795, 514),
            (824, 466),
            (832, 472),
            (872, 373),
            (911, 382),
            (945, 470),
            (950, 467),
            (980, 530),
            (1004, 442),
            (1028, 529),
            (1022, 1040),
        ]
    )
    cover([(330, 642), (747, 606), (748, 692), (335, 727)])
    # Color key protects fine finials, crests, cross bars, stone and cables.
    key = np.clip((a.min(2) - 182) / 30, 0, 1)
    key[:144, 6:543] = 1
    mask = blur(key * m, 1.06)
    mask *= np.clip((514 - np.arange(520)[:, None]) / 9, 0, 1)
    return mask


def grounded(q, program):
    # Each native 24 Hz take shares an endpoint. Never hold or dissolve frames.
    for n, name in enumerate(program):
        duration = 64 if name.startswith("walk") else 48
        if q < duration:
            return name, q, any(s.startswith("walk") for s in program[n:])
        q -= duration
    raise ValueError("Pigeon action shorter than the shot")


class Sheltered(Flock):
    def cues(self, q):
        # One uninterrupted takeoff at the English pause. The other two keep feeding.
        take = action(0, q + 42)
        if take:
            yield 0, (*MARKS[0][:4], 185), take
        yield (
            3,
            (1856, 877, 76, 1, 999),
            grounded(
                q,
                [
                    "look0",
                    "feed2",
                    "look1",
                    "walk1",
                    "feed3",
                    "look0",
                    "feed0",
                    "feed1",
                ],
            ),
        )
        yield (
            1,
            (805, 1022, 99, -1, 999),
            grounded(
                q,
                [
                    "feed3",
                    "walk0",
                    "look1",
                    "feed1",
                    "feed2",
                    "look0",
                    "feed0",
                    "look1",
                ],
            ),
        )


def joints(im):
    # Use the registered paving. Keep its irregular joints and damp edges.
    stone = im[758:, 570:].astype("f")
    l = stone.mean(2)
    low = blur(l, 3.6)
    seam = np.maximum(
        cv.morphologyEx(low, cv.MORPH_BLACKHAT, np.ones((17, 3), "uint8")),
        cv.morphologyEx(low, cv.MORPH_BLACKHAT, np.ones((3, 17), "uint8")),
    )
    weight = np.clip(seam / 4, 0, 1) * np.clip((low - 55) / 35, 0, 1)
    weight *= np.clip((np.arange(l.shape[0])[:, None] - 14) / 18, 0, 1)
    weight *= np.clip(
        (np.arange(l.shape[1])[None, :] + np.arange(l.shape[0])[:, None] - 270) / 35,
        0,
        1,
    )
    delta = (0.55 * (low - blur(low, 10)) - 0.48 * seam) * weight
    return np.rint(np.clip(delta, -10, 6)).astype(np.int16)[:, :, None]


def build(road=None):
    cv.setNumThreads(2)
    seq = weather_v17.generate(Empty())
    first = next(seq)
    import wind as w

    env = Weather(w.e)
    original = env.sky_mask.copy()
    improved = skyline(env.clean)
    if road is None:
        cv.imwrite("v23/sky-mask.png", np.uint8(255 * improved))
    change = joints(first)
    normal = Flock()
    quiet = Sheltered()
    quiet.takes = normal.takes
    areas = []
    with ExitStack() as stack:
        dest = {}
        for code in ["D", "G", "DG"] if road is None else ["H"]:
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "1920x1080",
                "-r",
                "25",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                "12",
                "-threads",
                "4",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
            ]
            dest[code] = stack.enter_context(
                sp.Popen(cmd + [f"v23/V23{code}-plate.mp4"], stdin=sp.PIPE)
            )
        for n in range(375):
            t = n / 25
            d = first if not n else next(seq)
            env.sky_mask = improved
            env.update(d, t, w.phase[n], w.wind(t))
            # Use the unobstructed deck through the entire shot. No sprites or arch edits.
            d[522:560, 350:574] = w.e.base[522:560, 350:574]
            d[758:, 570:] = cv.add(
                d[758:, 570:], np.repeat(change, 3, axis=2), dtype=cv.CV_8U
            )
            # Keep V22's moving floor leaves, omitting the old flock's timed downwash.
            g = w.e.base.copy()
            w.road(g, t)
            leaves = w.e.leaves
            try:
                w.e.leaves = leaves + w.extra
                w.scatter(g, t, False)
            finally:
                w.e.leaves = leaves
            env.sky_mask = original
            phase = np.arccos(0.33 * np.cos(w.phase[n]))
            areas.append(env.update(g, t, phase, w.wind(t)))
            both = g.copy()
            # Replace sky using the same limited branch excursion and corrected mask.
            env.sky_mask = improved
            env.update(both, t, phase, w.wind(t))
            both[522:560, 350:574] = d[522:560, 350:574]
            both[758:, 570:] = cv.add(
                both[758:, 570:], np.repeat(change, 3, axis=2), dtype=cv.CV_8U
            )
            if road is None:
                if n < 280:
                    normal.draw(d, n)
                quiet.draw(g, n)
                log_count = len(quiet.log)
                quiet.draw(both, n)
                del quiet.log[log_count:]
                for key, frame in [("D", d), ("G", g), ("DG", both)]:
                    dest[key].stdin.write(memoryview(frame))
            else:
                road.draw(both, t)
                quiet.draw(both, n)
                dest["H"].stdin.write(memoryview(both))
            if n % 75 == 0:
                print(n, flush=True)
        for p in dest.values():
            p.stdin.close()
            assert p.wait() == 0
    if road is not None:
        assert np.array_equal(np.load("v23/sheltered.npy"), np.stack(areas))
        return
    np.save("v23/sheltered.npy", np.stack(areas))
    np.savetxt("v23/cues.csv", np.array(quiet.log, dtype=str), fmt="%s", delimiter=",")


if __name__ == "__main__":
    if sys.argv[1:] == ["--traffic"]:
        from bridge import Road

        build(Road())
    elif not sys.argv[1:]:
        build()
    else:
        raise SystemExit("Expected --traffic or no arguments")
