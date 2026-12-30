"""V18 source-frame edit decisions. All times are integer ticks at 24 fps."""

import numpy as np

# Registration of feet, projected feeding length, direction, nearest tick to
# V17Mix takeoff. Audio cues stay on the original clock.
MARKS = (
    (715, 953, 88, -1, 227),
    (967, 1020, 103, -1, 231),
    (846, 819, 62, -1, 221),
    (1776, 877, 76, 1, 234),
)
GROUND = (
    ("look1", "feed3", "walk0", "look0", "feed2"),
    ("look1", "feed2", "look0", "feed1", "look1"),
    ("feed3", "look0", "feed0", "feed2", "look1"),
    ("look0", "feed2", "look1", "walk1", "feed3"),
)
# Source frame at first push-off. Each take continues uncut through exit.
LAUNCH = (("fly0", 8), ("fly3", 17), ("fly4", 14), ("fly2", 23))


def action(j, q):
    lift = MARKS[j][4]
    take, off = LAUNCH[j]
    dt = q - lift
    if dt > (25, 27, 27, 22)[j]:
        return None
    if dt >= -off:
        return take, dt + off, False
    # Assemble backwards from the fixed toe-off. Cut off the first part of
    # the opening action as needed. Shared endpoints are shown just once.
    remaining = -dt - off
    before = False
    for name in reversed(GROUND[j]):
        length = 64 if name.startswith("walk") else 48
        before = before or name.startswith("walk")
        if remaining <= length:
            return name, length - remaining, before
        remaining -= length
    raise ValueError("Insufficient lead-in")


# Manually reviewed torso tracks. Cancel the generated tracking camera
# without stabilizing the head, feet or wing spread against the background.
TORSO = (
    [(8, 520, 422), (10, 524, 378), (14, 524, 360), (23, 522, 342), (34, 510, 321)],
    [(17, 428, 456), (20, 453, 422), (25, 470, 409), (34, 499, 402), (44, 540, 400)],
    [
        (14, 300, 429),
        (18, 294, 391),
        (23, 312, 381),
        (31, 340, 396),
        (36, 367, 395),
        (41, 415, 385),
    ],
    [(23, 447, 460), (27, 447, 420), (34, 495, 398), (40, 540, 372), (45, 568, 358)],
)


def flight(j, dt, i):
    knots, xx, yy = np.array(TORSO[j]).T
    ax, ay = np.interp(i, knots, xx), np.interp(i, knots, yy)
    t = dt * 25 / 24
    # Screen-space paths preserve the V7b clearance, with a softer first jump.
    if j == 3:
        x, y = 1788 - 1.5 * t - 0.48 * t * t, 834 - 33 * t - 0.58 * t * t
        depth = 1 + 0.004 * t
    else:
        x, y, vx, vy, ax2, ay2, bank = [
            (686, 892, 5, 46, 1.12, 1.14, 18),
            (949, 967, 11, 46, 1.14, 0.91, 20),
            (841, 789, 6, 37.5, 1.02, 0.68, 20),
        ][j]
        d = min(t, bank)
        extra = max(t - bank, 0)
        x -= vx * t + ax2 * d * (d + 2 * extra)
        y -= vy * t - ay2 * d * (d + 2 * extra)
        depth = 1 / (1 + 0.015 * max(0, t - 8))
    pitch = (12, 27, 36, 40)[j] * min(1, (dt + 0.2) / 4)
    if j != 3:
        pitch *= np.clip((16 - dt) / 11, 0, 1)
    else:
        pitch += 18 * min(1, dt / 12)
    return ax, ay, x, y, depth, pitch
