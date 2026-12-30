"""Blue hour on the Thames. Coordinates are native to lounge.png."""

import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from lounge_d import furniture, reflected_shade, ripples


def ease(v):
    u = np.clip(v, 0, 1)
    return u * u * (3 - 2 * u)


class View:
    def __init__(
        self,
        plate,
        *,
        full_river=False,
        lived_in=False,
        optics=False,
        recessed=False,
        practicals=False,
    ):
        recessed = recessed or practicals
        optics = optics or recessed
        lived_in = lived_in or optics
        self.lived_in = lived_in
        full_river = full_river or lived_in
        assert plate.shape == (941, 1672, 3)
        rgb = plate[:, :, ::-1].astype("f") / 255
        rgb = np.where(rgb < 0.081, rgb / 4.5, ((rgb + 0.099) / 1.099) ** (1 / 0.45))
        y, x = np.indices(plate.shape[:2], dtype="f")
        # Hold the sky below the interview key. Preserve bridge and lamp luminance.
        sky = (
            ease((750 - x) / 9)
            * ease((582 - y) / 125)
            * ease((rgb[:, :, 2] - rgb[:, :, 0]) / 0.135)
        )
        room = ease((x - 755) / 20)
        # Gently compress the hot practicals to keep attention on the presenter.
        hot = ease((rgb.max(2) - 0.53) / 0.4)
        gain = (1 - 0.49 * sky) * (1 - 0.23 * hot) * (1 - 0.075 * room)
        rgb *= gain[:, :, None]
        self.base = np.where(rgb < 0.018, rgb * 4.5, 1.099 * rgb**0.45 - 0.099) * 255
        self.y, self.x = np.indices((270, 690), dtype="f")
        xx = self.x + 56
        yy = self.y + 594
        # The table, lampshade, flowers and sill remain perfectly still.
        opening = np.interp(
            yy,
            [594, 615, 620, 690, 700, 785, 809, 845, 863],
            [70, 70, 235, 235, 318, 334, 389, 389, 407],
        )
        self.water = (
            ease((xx - opening) / 9)
            * ease((740 - xx) / 8)
            * ease((yy - 594) / 6)
            * ease((863 - yy) / 9)
        )[:, :, None]
        self.area = np.s_[594:864, 56:746]
        if full_river:
            # Two flags and their thin poles terminate just above the walkway.
            # Interpolate horizontally in the video plate only, following the sky gradient.
            for left, right in ((387, 401), (435, 449)):
                a = self.base[416:441, left - 2 : left]
                b = self.base[416:441, right : right + 2]
                w = np.linspace(0, 1, right - left, dtype="f")[None, :, None]
                self.base[416:441, left:right] = (
                    a.mean(1, keepdims=True) * (1 - w) + b.mean(1, keepdims=True) * w
                )
            self.area = np.s_[585:871, 0:747]
            self.y, self.x = np.indices((286, 747), dtype="f")
            block = furniture() if lived_in else None
            self.water = river_coverage(self.x, self.y + 585, block)[:, :, None]
            if lived_in:
                self.reflection = reflected_shade(rgb, self.water)
        self.optics = None
        if recessed:
            from jamb import PANE_BOTTOM, PANE_RIGHT, Recess, install

            install(self.base)
            if practicals:
                from practical_light import FlushGlass, install_trim, light_room

                install_trim(self.base)
                light_room(self.base)
                self.optics = FlushGlass(self.base)
            else:
                self.optics = Recess(self.base)
            self.water *= self.optics.glass[585:871]
        elif optics:
            from optics import Glass

            self.optics = Glass(self.base)
        self.full_river = full_river
        self.surface = self.base[self.area]
        self.high = self.surface - cv.GaussianBlur(self.surface, (17, 9), 3)
        self.depth = np.uint8(
            255 * (0.36 + 0.63 * ease((746 - x) / 9) * ease((864 - y) / 9))
        )
        self.depth[
            (x < opening.max())
            & (y > 615)
            & (x < np.interp(y, [615, 700, 795, 941], [222, 248, 377, 392]))
        ] = 82

        if lived_in:
            # Align near focus with the new furniture rather than the old vase.
            self.depth[self.area] = 82 + 170 * self.water[:, :, 0]

        if recessed:
            self.depth[:PANE_BOTTOM, PANE_RIGHT:800] = 92
            self.depth[PANE_BOTTOM:, :800] = 82
            self.depth[:PANE_BOTTOM, 16:56] = 92

    def draw(self, t):
        f = self.base.copy()
        y, x = self.y, self.x
        if self.full_river:
            x, y = x - 56, y - 9
        # Modulate existing small reflections with independently travelling
        # wave components. The waterline and broad light columns never drift.
        p = 0.078 * x + 0.37 * y - 3.85 * t
        q = 0.041 * x - 0.58 * y - 2.31 * t
        w = (
            0.94 * np.sin(p)
            + 0.64 * np.sin(q)
            + 0.34 * np.sin(0.22 * x + 0.27 * y + 4.51 * t)
        )
        if self.lived_in:
            dx, dy, waves = ripples(self.x, self.y, t)
        else:
            dx, dy = 1.32 * w, 0.80 * w
        fine = cv.remap(
            self.high,
            self.x + dx,
            self.y + dy,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT_101,
        )
        delta = fine - self.high + 0.11 * w[:, :, None] * fine
        if self.full_river:
            # Visible movement also on dim water with almost no texture.
            # Reject taps that would bring a lampshade or chair into water.
            safe = cv.remap(
                self.water[:, :, 0],
                self.x + dx,
                self.y + dy,
                cv.INTER_LINEAR,
            )
            if not self.lived_in:
                waves = 0.85 * np.sin(p + 0.6 * np.sin(q)) + 0.76 * np.sin(
                    q + 0.031 * x
                )
            delta = delta * safe[:, :, None] + waves[:, :, None]
        f[self.area] += self.water * delta
        if self.lived_in and self.optics is None:
            f[self.area] += self.reflection
        # Deck in source pixels. Subpixel light pairs behind both stone piers.
        v, u = np.indices((16, 676), dtype="f")
        u += 64
        v += 537
        road = np.interp(u, [64, 269, 405, 499, 740], [550, 549, 546, 549, 552])
        through = ease((u - 68) / 5) * ease((739 - u) / 6)
        if self.optics is not None:
            through *= self.optics.glass[537:553, 64:740, 0]
        for lo, hi in [(273, 342), (498, 563)]:
            through *= 1 - ease((u - lo + 2) / 2) * ease((hi + 2 - u) / 2)
        patch = f[537:553, 64:740]
        for origin, speed in [
            (122, 11.6),
            (240, 10.2),
            (446, 12.2),
            (717, -10.6),
            (605, -11.4),
            (405, -9.8),
            (191, -10.0),
        ]:
            center = origin + speed * t
            tint = np.array([1, 0.85, 0.65] if speed > 0 else [1, 0.29, 0.14], "f")
            row = road - (1.6 if speed > 0 else 0.7)
            points = sum(
                np.exp(
                    -0.5
                    * (((u - center - offset) / 0.72) ** 2 + ((v - row) / 0.68) ** 2)
                )
                for offset in (-1, 1)
            )
            strength = 144 if speed > 0 else 94
            if self.lived_in:
                strength *= 1.32 if speed > 0 else 1.55
            patch += (strength * through * points)[:, :, None] * tint
        if self.optics is not None:
            self.optics.apply(f, t)
        return np.clip(f + 0.5, 0, 255).astype("uint8")


def river_coverage(x, y, block=None):
    """Trace visible water in native plate pixels, including gaps between props."""
    bank = np.interp(
        x,
        [0, 56, 175, 260, 264, 342, 346, 472, 479, 564, 572, 746],
        [598, 597, 593, 592, 595, 595, 592, 592, 594, 594, 591, 590],
    )
    mask = ease((y - bank) / 2.2) * ease((870 - y) / 2) * ease((746 - x) / 2)
    # Thin left pane and main glass, separated by a black mullion.
    mask *= 1 - ease((x - 15) / 2) * ease((58 - x) / 2)
    if block is None:
        block = original_furniture(x.shape)
    clear = cv.distanceTransform(1 - block, cv.DIST_L2, 3)
    return (mask * ease(clear / 2.5)).astype("f")


def original_furniture(shape):
    block = np.zeros(shape, np.uint8)
    for outline in [
        [
            (0, 629),
            (62, 640),
            (102, 679),
            (133, 735),
            (158, 819),
            (169, 863),
            (242, 850),
            (315, 860),
            (376, 858),
            (381, 870),
            (0, 870),
        ],
        [
            (81, 659),
            (89, 621),
            (137, 618),
            (218, 621),
            (233, 727),
            (216, 735),
            (124, 738),
        ],
        [(146, 732), (163, 732), (166, 833), (145, 833)],
        [
            (198, 757),
            (215, 730),
            (229, 711),
            (254, 700),
            (281, 701),
            (301, 715),
            (314, 741),
            (300, 762),
            (289, 763),
            (289, 812),
            (233, 812),
            (230, 758),
        ],
        [(187, 797), (204, 792), (236, 798), (237, 840), (186, 840)],
        [
            (120, 804),
            (201, 789),
            (298, 790),
            (348, 800),
            (380, 814),
            (379, 834),
            (356, 846),
            (295, 858),
            (159, 869),
        ],
        [(335, 837), (364, 837), (364, 870), (335, 870)],
    ]:
        cv.fillPoly(block, [np.int32(outline) - np.int32([0, 585])], 1)
    return block


def build(
    full_river=False, lived_in=False, optics=False, recessed=False, practicals=False
):
    recessed = recessed or practicals
    optics = optics or recessed
    lived_in = lived_in or optics
    cv.setNumThreads(2)
    scene = Path(
        "LoungeE"
        if optics
        else "LoungeD"
        if lived_in
        else ("LoungeC" if full_river else "Lounge")
    )
    if recessed:
        scene = Path("LoungeL" if practicals else "LoungeJ")
    scene.mkdir(exist_ok=True)
    view = View(
        cv.imread("lounge_d.png" if lived_in else "lounge.png"),
        full_river=full_river,
        lived_in=lived_in,
        optics=optics,
        recessed=recessed,
        practicals=practicals,
    )
    np.save(scene / "defocus.npy", cv.resize(view.depth, (1920, 1080)))
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-r",
        "25",
        "-s",
        "1920x1080",
        "-i",
        "-",
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        "-threads",
        "6",
        "-preset",
        "veryfast",
        str(scene / "plate.mp4"),
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as enc:
        for n in range(375):
            f = cv.resize(
                view.draw(n / 25), (1920, 1080), interpolation=cv.INTER_LANCZOS4
            )
            if not n:
                cv.imwrite(
                    "window-l.png"
                    if practicals
                    else "window-j.png"
                    if recessed
                    else "window-e.png"
                    if optics
                    else "window-d.png"
                    if lived_in
                    else ("window-c.png" if full_river else "window.png"),
                    f[:, :, ::-1],
                )
            enc.stdin.write(f.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Plate encode failed")


if __name__ == "__main__":
    build(
        "--full-river" in sys.argv,
        "--lived-in" in sys.argv,
        "--optics" in sys.argv,
        "--recessed" in sys.argv,
        "--practicals" in sys.argv,
    )


def preview(path):
    """Portable review copy of the moving plate without the presenter."""
    view = View(cv.imread(str(Path(__file__).with_name("lounge.png"))))
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-r",
        "25",
        "-s",
        "1920x1080",
        "-i",
        "-",
        "-vf",
        "fps=24,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-preset",
        "fast",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as enc:
        for n in range(375):
            enc.stdin.write(
                cv.resize(
                    view.draw(n / 25), (1920, 1080), interpolation=cv.INTER_LANCZOS4
                ).tobytes()
            )
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Preview encode failed")
