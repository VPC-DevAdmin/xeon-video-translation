"""A second finish for the registered Wan departure. Dimensions in 832x480 samples."""

import cv2 as cv
import numpy as np

from cities import ramp

# Arc centre estimates on the retimed 24 Hz plate. The first axle pair is
# under the bellows, the second under the rear doors. No new wheel geometry.
CENTRES = (
    [(0, 356), (5, 470), (12, 615), (19, 755), (25, 876)],
    [(0, 565), (5, 665), (12, 812), (15, 874)],
    [
        (18, -65),
        (23, 40),
        (29, 168),
        (36, 312),
        (43, 457),
        (51, 607),
        (54, 670),
        (59, 754),
        (62, 808),
        (66, 880),
    ],
    [
        (11, -77),
        (19, 95),
        (23, 189),
        (29, 315),
        (36, 456),
        (43, 590),
        (51, 735),
        (54, 793),
        (60, 901),
    ],
)


def rail(x):
    return 416.0 - 16 * x / 831


def radius(x):
    return 34.0 - 5.3 * x / 831


def running_gear(frames):
    """Search for the exposed lower rim, rejecting the horizontal rail itself."""
    gray = [cv.cvtColor(f, cv.COLOR_BGR2GRAY).astype("f") for f in frames]
    dx, dy, angle = np.mgrid[-9:10, -7:8, -1.08:1.09:0.06].astype("f")
    tracks = []
    for knots in CENTRES:
        xs = np.interp(np.arange(len(frames)), *np.transpose(knots))
        offsets = np.zeros((len(xs), 2), "f")
        valid = []
        for n, x in enumerate(xs):
            if x < 30 or x > 802:
                continue
            x = float(x)
            r = radius(x)
            u = x + dx + r * np.sin(angle)
            v = rail(x) + dy + r * (np.cos(angle) - 1)

            def sample(d, n=n, u=u, v=v):
                return cv.remap(
                    gray[n],
                    u.reshape(-1, u.shape[-1]),
                    (v + d).reshape(-1, u.shape[-1]),
                    cv.INTER_LINEAR,
                ).reshape(u.shape)

            contrast = sample(0) - 0.55 * sample(-5) - 0.45 * sample(5)
            score = (
                np.mean(contrast.clip(-14, 42), axis=2)
                - 0.044 * dx[:, :, 0] ** 2
                - 0.044 * dy[:, :, 0] ** 2
            )
            i, j = np.unravel_index(score.argmax(), score.shape)
            if score[i, j] < 3:
                continue
            offsets[n] = dx[i, j, 0], dy[i, j, 0]
            valid.append(n)
        assert len(valid) > 5
        delta = np.stack(
            [np.interp(np.arange(len(xs)), valid, col[valid]) for col in offsets.T],
            axis=1,
        )
        delta = cv.GaussianBlur(delta, (1, 7), 1.05, borderType=cv.BORDER_REPLICATE)
        x = xs + delta[:, 0]
        phase = np.cumsum(np.gradient(x) / radius(x))
        tracks.append(np.column_stack((x, delta[:, 1], phase)))
    return np.array(tracks)


def suspension(spec):
    # Two bogies meet the same shallow irregularities at different times.
    # Integrate a damped response to vertical rail input in seconds. Actual
    # measured bank and longitudinal speed remain those of the Wan take.
    path = np.asarray(spec["path"])
    t = np.arange(-48, len(path) * 4) / 96
    axle = np.interp(t * 24, np.arange(len(path)), path)
    axle[t < 0] = path[0] + t[t < 0] * 24 * (path[1] - path[0])
    shifts = []
    for offset in [234, 1083]:
        displacement = velocity = 0.0
        spring = 2 * np.pi * 1.52
        out = []
        for x in axle + offset:
            road = sum(
                a * np.exp(-0.5 * ((x - center) / width) ** 2)
                for center, width, a in [
                    (45, 42, 0.64),
                    (265, 30, -0.87),
                    (513, 46, 0.72),
                    (748, 26, -0.48),
                    (996, 39, 0.6),
                    (1215, 38, -0.37),
                    (1565, 35, 0.42),
                ]
            )
            velocity += (
                spring**2 * (road - displacement) - 0.97 * spring * velocity
            ) / 96
            displacement += velocity / 96
            out.append(displacement)
        shifts.append(out[48::4])
    return np.stack(shifts, axis=1)


def enamel(frame, amount):
    # Reduce only the saturated yellow panel's distance to equal-luma grey.
    # Protect cream paint, marker lights, windows, wheels and door rubbers.
    a = frame[253:390].astype("f")
    b, g, r = cv.split(a)
    y = 0.0722 * b + 0.7152 * g + 0.2126 * r
    m = (
        ramp(r - b, 32, 90)
        * ramp(g - b, 12, 42)
        * (1 - ramp(r - g, 82, 113))
        * (1 - ramp(r, 186, 209))
    )
    a += amount * m[..., None] * (y[..., None] - a)
    frame[253:390] = np.rint(a).astype("uint8")


def finish(frames, masks, spec):
    tracks = running_gear(frames)
    response = suspension(spec)
    y, x = np.mgrid[:480, :832].astype("f")
    rows = []
    for n, (frame, mask) in enumerate(zip(frames, masks)):
        enamel(frame, spec["enamel_reduction"])
        rear, front = response[n]
        mix = np.clip((x - spec["path"][n] - 234) / 849, -0.27, 1.22)
        # A rigid body's heave and small pitch, tapering to zero at the
        # collector shoe and in the dark clearance above the axles.
        shift = (
            (rear + (front - rear) * mix) * ramp(y, 26, 103) * (1 - ramp(y, 363, 386))
        )
        src = np.float32(y - shift)
        for k, (cx, error, phase) in enumerate(tracks[:, n]):
            if cx < -45 or cx > 877:
                continue
            sl = np.s_[353:430, max(0, int(cx) - 49) : min(832, int(cx) + 50)]
            u = x[sl] - cx
            r = radius(cx)
            v = y[sl] - rail(cx) + r
            rho = np.hypot(u, v)
            press = ramp(v, 0, 16) * (1 - ramp(rho, r + 2, r + 11))
            src[sl] += press * (error + shift[sl])
            # Only transport a small modulation of rim reflectance. Keep
            # the hub, stationary lighting and the generated wheel surface.
            theta = np.arctan2(v, u) - phase - k * 1.9
            wear = 0.13 * np.cos(2 * theta) + 0.10 * np.sin(3 * theta + 0.3)
            w = wear * ramp(v, 7, 16) * (1 - ramp(abs(rho - r), 1, 4))
            pix = frame[sl].astype("f")
            frame[sl] = np.uint8(np.rint(pix * (1 + w[..., None])).clip(0, 255))
            rows.append([n, k, cx, rail(cx), error, phase, rear, front])
        frames[n] = cv.remap(
            frame, x, src, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
        )
        masks[n] = cv.remap(
            mask, x, src, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        ) * (1 - ramp(y - rail(x), -0.4, 2.4))
    np.savetxt(
        "axles.csv",
        rows,
        delimiter=",",
        header="frame,axle,x,rail_y,rim_error,phase_rad,rear,front",
    )
