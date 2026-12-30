"""Fixed matched patch survey. Regions use 1080p calibration. No source changes."""

import cv2 as cv
import numpy as np

cv.setNumThreads(2)
groups = {
    "Face": {
        "Forehead": (867, 171, 74, 34),
        "Left cheek": (829, 284, 32, 28),
        "Right cheek": (945, 282, 38, 29),
        "Eye L": (821, 244, 57, 26),
        "Eye R": (915, 241, 59, 28),
        "Brow L": (821, 218, 55, 21),
        "Brow R": (913, 215, 61, 23),
        "Nose": (884, 283, 32, 27),
        "Mouth": (862, 342, 85, 36),
        "Chin": (887, 386, 59, 25),
        "Under chin": (879, 437, 64, 20),
        "Ear R": (1016, 264, 11, 39),
        "Crown": (860, 115, 83, 19),
        "Temple L": (801, 185, 12, 29),
        "Temple R": (982, 176, 16, 37),
    },
    "Clothing and hands": {
        "Shoulder L": (659, 490, 79, 62),
        "Shoulder R": (1086, 490, 79, 62),
        "Knit": (696, 580, 88, 95),
        "Shadow knit": (1074, 652, 74, 80),
        "Sleeve L": (555, 700, 60, 63),
        "Sleeve R": (1220, 690, 55, 68),
        "Collar L": (786, 463, 13, 14),
        "Collar R": (1005, 435, 11, 14),
        "Lanyard": (814, 528, 53, 100),
        "Strap R": (1019, 537, 10, 22),
        "Mic": (875, 483, 55, 52),
        "Hand L": (750, 863, 57, 44),
        "Hand R": (1045, 855, 44, 42),
        "Watch": (1118, 833, 61, 81),
        "Watch band": (1123, 837, 28, 16),
        "Ring": (1010, 933, 46, 30),
        "Badge": (877, 796, 122, 189),
        "Badge white": (888, 945, 60, 24),
    },
    "City": {
        "Sky": (310, 27, 170, 59),
        "Roof ridge": (664, 63, 250, 31),
        "Hillside L": (622, 147, 135, 76),
        "Hillside R": (1072, 151, 158, 66),
        "Tree cover": (1350, 169, 180, 50),
        "Palace": (15, 147, 505, 78),
        "Dome": (193, 56, 63, 47),
        "Palace windows": (155, 191, 126, 43),
        "Upper houses": (1267, 75, 309, 68),
        "Lower houses": (317, 395, 189, 117),
        "Quay lamps": (154, 439, 317, 86),
        "Quay wall": (148, 537, 304, 15),
    },
    "Bridge and traffic": {
        "Bridge cap": (1590, 114, 320, 101),
        "Near tower": (1648, 208, 75, 176),
        "Far tower": (1127, 313, 112, 99),
        "Portal": (1740, 301, 65, 78),
        "Chain": (1407, 282, 170, 111),
        "Deck": (1308, 410, 235, 46),
        "Underside": (1325, 459, 176, 22),
        "Pier": (1627, 482, 147, 72),
        "Deck lamps": (1705, 420, 186, 15),
    },
    "Water": {
        "Upper path": (175, 559, 275, 43),
        "Lower path": (173, 656, 260, 51),
        "Upper R": (1311, 557, 195, 28),
        "Gap L": (300, 655, 59, 48),
        "Gap R": (1479, 648, 52, 48),
        "East gap": (1594, 650, 44, 40),
    },
    "Tram": {
        "Roof": (1188, 246, 411, 33),
        "Windows": (1050, 328, 300, 56),
        "Glass": (1334, 401, 71, 49),
        "Doors": (627, 335, 74, 67),
        "Panel": (1510, 669, 179, 79),
        "Lower skirt": (1510, 824, 195, 35),
        "Wheel zone": (1462, 855, 180, 55),
        "Wire": (1100, 7, 310, 30),
    },
    "Promenade": {
        "Rail L": (187, 602, 285, 41),
        "Rail R": (1412, 595, 340, 40),
        "Post L": (53, 665, 70, 86),
        "Post R": (1804, 647, 59, 81),
        "Collar iron": (24, 567, 128, 90),
        "Finial": (43, 465, 77, 86),
        "Post foot": (36, 912, 120, 63),
        "Ornament": (1420, 700, 60, 136),
        "Far fence": (222, 647, 193, 68),
        "Track L": (160, 848, 292, 57),
        "Track R": (1500, 825, 243, 52),
        "Ballast": (1517, 797, 202, 24),
        "Kerb": (209, 988, 315, 50),
        "Paving": (1339, 1045, 301, 30),
    },
}


def regions(n):
    b = {k: v for group in groups.values() for k, v in group.items()}
    if n != 36:
        for k in groups["Tram"]:
            if k != "Wire":
                del b[k]
    if n == 36:
        for k in [
            *groups["Water"],
            *list(groups["Bridge and traffic"])[1:],
            "Lower houses",
            "Quay lamps",
            "Quay wall",
            "Track L",
            "Track R",
            "Ballast",
            "Far fence",
        ]:
            del b[k]
        b.update(
            {
                "Watch": (1100, 848, 61, 82),
                "Watch band": (1101, 859, 27, 16),
                "Ring": (983, 961, 46, 30),
                "Mic": (870, 489, 55, 52),
                "Hand R": (1030, 874, 41, 35),
                "Mouth": (854, 341, 85, 36),
            }
        )
    if n != 300:
        del b["Badge"], b["Badge white"]
    if n == 300:
        b.update(
            {
                "Left cheek": (816, 277, 31, 26),
                "Right cheek": (941, 266, 35, 30),
                "Forehead": (856, 160, 75, 30),
                "Eye L": (810, 239, 53, 26),
                "Eye R": (899, 227, 58, 26),
                "Brow L": (809, 214, 53, 20),
                "Brow R": (897, 199, 63, 21),
                "Nose": (863, 270, 36, 28),
                "Mouth": (845, 326, 87, 37),
                "Chin": (872, 373, 61, 26),
                "Ear R": (1015, 250, 10, 39),
                "Hand L": (636, 872, 48, 55),
                "Hand R": (1149, 882, 43, 53),
                "Temple L": (794, 181, 11, 30),
                "Temple R": (990, 162, 15, 29),
                "Mic": (872, 477, 56, 54),
            }
        )
        for k in ("Watch", "Watch band", "Ring"):
            del b[k]
    return b


def measure(n, im):
    assert im is not None
    im = cv.resize(im, (1600, 900), interpolation=cv.INTER_AREA).astype("f")
    y = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    hp = y - cv.GaussianBlur(y, (7, 7), 1)
    mid = y - hp - cv.GaussianBlur(y, (0, 0), 4)
    data = {}
    for k, rect in regions(n).items():
        x, t, w, h = np.rint(np.array(rect) * 1600 / 1920).astype(int)
        s = np.s_[t : t + h, x : x + w]
        b, g, r = im[s].mean(axis=(0, 1))
        u = y[s]
        warm = (im[s][..., 2] - im[s][..., 0] > 24) & (u > 125)
        vals = [
            u.mean(),
            u.std(),
            *np.percentile(u, [5, 50, 95, 99]),
            r,
            g,
            b,
            b / r,
            hp[s].std(),
            mid[s].std(),
            100 * warm.mean(),
            100 * (u > 235).mean(),
        ]
        data[k] = dict(
            zip(
                [
                    "Y",
                    "SD",
                    "P05",
                    "P50",
                    "P95",
                    "P99",
                    "R",
                    "G",
                    "B",
                    "B/R",
                    "fine",
                    "mid",
                    "warm%",
                    "hot%",
                ],
                [round(float(a), 3) for a in vals],
                strict=True,
            )
        )
    return data


scale = 1600 / 1920


def transitions(y, side, *, isolate_sleeve=False):
    # Search only around the visible sleeve between the two iron bars.
    vals = []
    for row in range(round(655 * scale), round(709 * scale)):
        x = int((524 if side == 1 else 1318) * scale)
        line = np.mean(y[row - 1 : row + 2], 0)
        xx = x + side * np.arange(-39, 41)
        line = line[xx]
        if isolate_sleeve:
            # Exclude the far fence at x~495 / 1350. A sleeve must stay
            # dark on the inside, whereas water resumes behind the picket.
            xx = x + side * np.arange(-39, 66)
            line = np.mean(y[row - 1 : row + 2, xx], 0)
            candidates = np.arange(12, 73)
            pos = xx[candidates] / scale
            valid = (pos > 509) if side == 1 else (pos < 1340)
            scores = line[candidates - 2] - line[candidates + 2]
            loc = candidates[np.argmax(np.where(valid, scores, -999))]
            if np.percentile(line[loc + 7 : loc + 29], 90) > 60:
                continue
        else:
            loc = np.argmax(line[5:55] - line[9:59]) + 7
        if loc < 12 or loc > (72 if isolate_sleeve else 54):
            continue
        outer, inner = line[loc - 10 : loc - 5], line[loc + 6 : loc + 11]
        hi, lo = np.median(outer), np.median(inner)
        if hi - lo < 40 or lo > 62 or np.ptp(outer) > 26:
            continue
        v = (hi - line) / (hi - lo)

        def at(t, v=v, loc=loc):
            s = np.where((v[:-1] < t) & (v[1:] >= t))[0]
            if not len(s):
                return np.nan
            i = s[np.argmin(abs(s + 0.5 - loc))]
            return i + (t - v[i]) / (v[i + 1] - v[i])

        l, m, r = [at(t) for t in (0.1, 0.5, 0.9)]
        if l < m < r and r - l < 12 and abs(m - loc) < 3:
            vals.append([(r - l) / scale, hi - lo, xx[loc] / scale, row / scale])
    if not vals:
        return {}
    extra = {}
    if isolate_sleeve and len(vals) >= 15:
        # Estimate local edge normals from a smooth fit to the visible profile.
        # Horizontal transitions across oblique edges overestimate blur.
        width, _, x, yy = np.array(vals).T
        yy = yy - 680
        fit = np.polyfit(yy, x, 2)
        close = abs(x - np.polyval(fit, yy)) < 2.6
        if close.sum() >= 12 and np.ptp(yy[close]) >= 15:
            fit = np.polyfit(yy[close], x[close], 2)
            dx = np.polyval(np.polyder(fit), yy[close])
            extra["normal"] = float(np.median(width[close] / np.sqrt(1 + dx**2)))
    return {
        **extra,
        "rows": len(vals),
        "px": round(float(np.median(vals, 0)[0]), 2),
        "contrast": round(float(np.median(vals, 0)[1]), 2),
        "mid_x": round(float(np.median(vals, 0)[2]), 1),
    }
