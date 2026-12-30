"""Lock a complete Line 2 crossing to absolute frame 310 on the 25 fps plate."""

import json
from pathlib import Path
import cv2 as cv
import numpy as np
from cities import ramp
from korzo_v11 import geometry
from inspect_line2 import decode
from line2_plate import GeneratedTram, emitters, receivers
from line2_mechanics import enamel, rail
from wan05_tram import Interaction05

START = 310
Y, X = np.indices((480, 832), dtype="f")
ROOF = 97 + 11 * X / 831
LIMIT = rail(X)


def slide(frame, dx):
    return cv.remap(
        frame, X - float(dx), Y, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
    )


def front_matte(nose, collector=None):
    # nose refers to the enamel tangent directly below the cab window.
    edge = nose + np.interp(
        Y,
        [
            0,
            98,
            104,
            120,
            139,
            145,
            170,
            183,
            263,
            277,
            311,
            334,
            344,
            352,
            382,
            390,
            415,
        ],
        [-97, -97, -66, -39, -25, -31, -26, -15, 5, 6, 8, 11, 10, 20, 20, -62, -79],
    )
    body = ramp(Y - ROOF, -3, 2) * (1 - ramp(Y - LIMIT, -2, 1))
    a = body * (1 - ramp(X - edge, -3, 3))
    if collector is not None:
        arm = collector + np.where(Y < 20, (20 - Y) * 1.17, (Y - 20) * 0.91)
        wire = (1 - ramp(np.minimum(abs(X - arm), abs(X - arm - 32)), 1, 7)) * (
            1 - ramp(Y, 106, 110)
        )
        a = np.maximum(a, wire)
    return a.astype("f")


def transport(src, positions, request):
    j = np.searchsorted(positions, request).clip(1, len(positions) - 1)
    a, b = positions[j - 1], positions[j]
    t = np.clip((request - a) / max(0.01, b - a), 0, 1)
    return cv.addWeighted(
        slide(src[j - 1], request - a), 1 - t, slide(src[j], request - b), t, 0
    )


def project(img, u):
    # Reproject the roof and wheel contact lines to the destination x.
    r = 97 + 11 * u / 831
    v = r + (Y - ROOF) * (rail(u) - r) / (LIMIT - ROOF)
    return cv.remap(
        img,
        np.float32(u),
        np.float32(v),
        cv.INTER_CUBIC,
        borderMode=cv.BORDER_REPLICATE,
    )


def full(tram):
    # Use the actual generated driver and headlight. The 69-frame transition
    # accelerated and stalled. Reuse live side footage in reverse travel order
    # for the first saloon and register it to the broadside window mullion.
    cab = decode("enter")
    mid = decode("passC")
    mp = np.array(
        [0, 23, 45.5, 56.5, 78.5, 90.5, 112.5, 134.5, 145.5, 168.5, 180.5, 203, 214]
    )
    path = np.array(tram.spec["path"])
    positions = 831 - path[::-1]
    front = tram.frames[::-1]
    count = 94
    rows = np.loadtxt("axles.csv", delimiter=",")
    rows[:, 0] += count
    more = []
    frames = []
    masks = []
    for i, k in enumerate(np.linspace(-1263, 636, count, endpoint=False)):
        k = float(k)
        nose = k + 1255
        roll = 0.63 * np.sin(i * 0.34) * ramp(Y, 20, 125) * (1 - ramp(Y, 350, 385))
        if k < 425:
            j = np.searchsorted(positions, nose).clip(1, len(front) - 1)
            t = np.clip(
                (nose - positions[j - 1]) / (positions[j] - positions[j - 1]), 0, 1
            )

            def side(idx):
                return project(front[idx], 831 - X + nose - float(positions[idx]))

            a = cv.addWeighted(side(j - 1), 1 - t, side(j), t, 0)
            if nose < 1120:
                b = project(cab[7 + i % 18], X - float(nose - 357))
                b = cv.remap(
                    b,
                    X,
                    np.float32(Y - roll),
                    cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE,
                )
                enamel(b, 0.125)
                w = ramp(X - nose, -264, -246)[..., None]
                a = np.rint(a * (1 - w) + cv.blur(b, (7, 1)) * w).astype("uint8")
        if k > -440:
            if k < 401:
                midframe = project(mid[0], X - float(k - 401))
                midframe = cv.remap(
                    midframe,
                    X,
                    np.float32(Y - roll),
                    cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE,
                )
            else:
                midframe = transport(mid, mp, k - 401)
            enamel(midframe, 0.125)
            midframe = cv.blur(midframe, (9, 1))
            if k >= 425:
                a = midframe
            else:
                w = ramp(X - k, 399, 419)[..., None]
                a = np.rint(a * w + midframe * (1 - w)).astype("uint8")
        frames.append(a)
        masks.append(front_matte(nose, k + 13 if k > -160 else None))
        for m, x in enumerate([nose - 187, nose - 320, k - 278, k - 66, k + 300]):
            if -40 < x < 875:
                more.append([i, m, x, rail(x), 0, 0, 0, 0])
    np.savetxt("axles.csv", np.vstack((more, rows)), delimiter=",")
    tram.frames = frames + tram.frames
    tram.masks = masks + tram.masks
    tram.spec["path"] = list(path[0] + np.arange(-count, 0) * 20.2) + list(path)


def bake():
    cv.setNumThreads(4)
    geometry()
    tram = GeneratedTram()
    full(tram)
    interaction = Interaction05(tram, "Mix")
    rail_mask = tram.fg[..., 3]
    np.save("rail.npy", np.rint(rail_mask * 255).astype("uint8"))
    np.save("overhead.npy", tram.wire)
    lamps = np.zeros((1500, 832), "f")
    cover = np.zeros(1500, "f")
    for n, (frame, mask) in enumerate(zip(tram.frames, tram.masks, strict=True)):
        lamps[START + n] = emitters(frame, mask)
        cover[START + n] = mask[158:236].mean()
    field, metal = receivers(lamps, cover)
    nums = np.arange(1500)
    np.savetxt(
        "tram-light.csv",
        np.column_stack((nums, nums / 25, field)),
        delimiter=",",
        fmt=["%d", "%.3f", "%.6f", "%.6f", "%.6f"],
        header="frame,seconds,left,right,shade",
    )
    city = np.memmap("city.rgb", "u1", "r", shape=(1500, 1080, 1920, 3))
    finish = START + max(i for i, m in enumerate(tram.masks) if m.max() > 0.002) + 1
    meta = {
        "fps": 25,
        "total_frames": 1500,
        "start_frame": START,
        "end_exclusive": finish,
        "entry_s": START / 25,
        "clear_s": finish / 25,
        "direction": "left to right",
    }
    print(meta)
    Path("crossing.json").write_text(json.dumps(meta, indent=2))
    glint = (0.4 + 0.6 * ramp(tram.fg[..., 0], 12, 75)) * rail_mask
    with open("pass.rgb", "wb") as f:
        thumbs = []
        for n in range(finish - START):
            i = START + n
            a = tram.plate(interaction.ground(city[i], n), n)
            w = glint * (0.6 * metal[i] + 0.4 * interaction.iron[n])
            a[:] = np.rint(a + w[..., None] * np.float32([18, 10, 4])).clip(0, 255)
            f.write(memoryview(a))
            if n in (0, 10, 18, 27, 40, 52, 64, 79, 92, 94, 108, 129, 144, 155, 164):
                thumbs.append(
                    cv.resize(a[..., ::-1], (400, 225), interpolation=cv.INTER_AREA)
                )
        cv.imwrite(
            "cross.jpg",
            np.vstack([np.hstack(thumbs[k : k + 3]) for k in range(0, len(thumbs), 3)]),
        )


if __name__ == "__main__":
    bake()
