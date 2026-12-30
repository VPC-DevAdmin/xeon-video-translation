"""Matched 24 Hz still selections from the Seine F English camera, with fixed plates."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from presenter import Riverside
from seine_finish import SkinFinish
from treatment import COUNT, SOURCE, START, Session, digest, direct

# Keep the back of the roadside sign clear of the guest's right shoulder.
OFFSET = {"SF-A": 300, "SF-B": 300, "SF-C": 400, "SF-D": 300, "SF-E": 392, "SF-F": 392}
OFFSET.update({"SF-E2": 392, "SF-F2": 392, "SF-G": 414, "SF-H": 414})
# Filename, unscaled 16:9 crop (width, height, left, top), placement offset.
# Only real location photographs. See the source and attribution notes.
STREET = {
    "SF-I": ("r13.jpg", (3648, 2052, 0, 530), 436),
    "SF-I2": ("r13.jpg", (3648, 2052, 0, 640), 436),
    "SF-J": ("down.jpg", (1792, 1008, 256, 284), 434),
    "SF-K": ("steps.jpg", (4448, 2502, 12, 2100), 219),
    "SF-L": ("r20.jpg", (3696, 2079, 0, 340), 430),
}
OFFSET.update({name: setup[2] for name, setup in STREET.items()})
RELIT = {"SF-G2", "SF-H2"}
OFFSET.update(dict.fromkeys(RELIT, 414))
VISITORS = {"SF-H", "SF-H2"}
SOURCE_PLATE = {
    "SF-D": "SF-B",
    "SF-F": "SF-E",
    "SF-E2": "SF-E",
    "SF-F2": "SF-E",
    "SF-H": "SF-G",
    **dict.fromkeys(RELIT, "SF-G"),
}
RAIL = {"SF-D", "SF-F", "SF-F2"}
BRIDGE = {"SF-G", "SF-H"} | RELIT
DEEP = {"SF-E2", "SF-F2"}
RAIL_TOP = 724
FRAMES = [0, 138, 300]
PARIS = Path("../seine-bridge-01")


class WorldLighting(Riverside):
    def light(self, rgb, alpha, bg, *args):
        # Earlier scene lighting and badge code already use delivery coordinates.
        return super().light(rgb, alpha, self.world, *args)


class SanFrancisco(SkinFinish, WorldLighting):
    near = None
    progressive = False

    def focus_background(self, bg):
        if self.progressive:
            from seine_finish import gaussian

            # Interpolate lens radii on the original linear plate. Never stack
            # defocus on top of the Seine long-lens preset.
            samples = (0.52, 0.77, 1.04, 1.34, 1.69)
            result = gaussian(bg, samples[0])
            for i, sigma in enumerate(samples[1:]):
                result.lerp_(gaussian(bg, sigma), (4 * self.depth - i).clamp(0, 1))
            return result
        far = super().focus_background(bg)
        if self.near is None:
            return far
        # The closest leaves and rail share the presenter focus plane.
        from seine_finish import gaussian

        return far.lerp(gaussian(bg, 0.72), self.near)

    def light(self, rgb, alpha, bg, *args):
        # SkinFinish's local flare and edge wrap sample in source coordinates.
        # At 100%, shift only those samples by the placement offset.
        x = self.p.x
        self.world = bg
        try:
            local = F.pad(bg[:, :, x:], (0, x, 0, 0), mode="replicate")
            return super().light(rgb, alpha, local, *args)
        finally:
            del self.world


class LocationStill(SanFrancisco):
    """Fixed photographic plates only. Focus the background once, in linear RGB."""

    focused = None

    def light(self, rgb, alpha, bg, *args):
        from scene_render.finish import camera, linear
        from seine_finish import smooth

        if self.focused is None:
            # Achromatic reduction of plate saturation. Preserve real light positions.
            signal = camera(bg)
            luma = (signal * self.weights).sum(0, keepdim=True)
            signal = torch.lerp(luma, signal, 2 / 3)
            base = linear(signal)
            if self.view == "SF-L":
                # Restore some lamp energy lost to clipping before the lens.
                base *= 1 + 2.5 * smooth(luma, 0.86, 0.99)
            self.focused = self.defocus_plate(base)
        fg = super().light(rgb, alpha, self.focused, *args)
        signal = camera(fg)
        level = signal.mean(0, keepdim=True)
        spread = signal.amax(0, keepdim=True) - signal.amin(0, keepdim=True)
        # Balance pale collar and badge without neutralizing skin or cyan straps.
        weight = smooth(level, 0.40, 0.55) * (1 - smooth(spread, 0.11, 0.20))
        weight *= smooth(self.rows, 0.32, 0.4) * (1 - args[-1].skin)
        return linear(torch.lerp(signal, level, weight)) * (
            0.79 if self.view == "SF-L" else 1
        )

    def defocus_plate(self, bg):
        # Interpolate equal-energy circular apertures by projected diameter.
        def disc(d):
            r = d // 2
            axis = torch.arange(-r, r + 1, device=bg.device, dtype=bg.dtype)
            kernel = (d / 2 + 0.5 - (axis[:, None] ** 2 + axis**2).sqrt()).clamp(0, 1)
            kernel /= kernel.sum()
            image = F.pad(bg[:, None], (r, r, r, r), mode="reflect")
            return F.conv2d(image, kernel[None, None])[:, 0]

        out = disc(9)
        samples = (11, 13, 15) if self.view == "SF-I2" else (15, 23, 31)
        for i, diameter in enumerate(samples):
            out.lerp_(disc(diameter), (3 * self.depth - i).clamp(0, 1))
        return out

    def focus_background(self, bg):
        # Session composites the presenter in place.
        return self.focused.clone()


class RailShot(SanFrancisco):
    """Filter the premultiplied rail once so the street stays soft through every gap."""

    def load_rail(self, path):
        import cv2
        from scene_render.finish import linear
        from seine_finish import gaussian

        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        assert raw.shape == (492, 1920, 4)
        rgba = torch.as_tensor(raw, device=self.device).permute(2, 0, 1).float() / 255
        alpha = rgba[3:]
        color = linear(rgba[[2, 1, 0]]) * alpha
        rail = gaussian(torch.cat([color, alpha]), 0.82)[:, : 1080 - RAIL_TOP]
        self.rail_color, self.rail_alpha = rail[:3], rail[3:]

    def with_rail(self, bg):
        result = bg.clone()
        result[:, RAIL_TOP:].mul_(1 - self.rail_alpha).add_(self.rail_color)
        return result

    def light(self, rgb, alpha, bg, *args):
        return super().light(rgb, alpha, self.with_rail(bg), *args)

    def focus_background(self, bg):
        return self.with_rail(super().focus_background(bg))


def near_weight(name):
    y, x = np.ogrid[:1080, :1920]
    mask = np.zeros((1080, 1920), dtype=np.float32)
    if name in ("SF-E", "SF-F") or name in DEEP:
        # The top of the ivy sweeps down to the right under the open curve.
        hedge = np.interp(
            x, [0, 170, 550, 900, 1600, 1919], [691, 696, 811, 830, 862, 900]
        )
        mask[:] = np.clip((y - hedge + 32) / 68, 0, 1)
    return mask


def focus_map(name):
    y, x = np.ogrid[:1080, :1920]
    if name in STREET:
        # Near planting and handrails are in front of the distant street.
        depth = np.interp(y, [180, 485, 770, 980], [255, 221, 101, 0])
        if name == "SF-K":
            depth = np.minimum(
                depth, np.interp(x, [0, 525, 980, 1180, 1620], [0, 70, 195, 175, 12])
            )
        elif name == "SF-J":
            depth = np.minimum(
                depth, np.interp(x, [870, 1150, 1530, 1920], [255, 225, 118, 55])
            )
        elif name in ("SF-I", "SF-I2"):
            depth = np.minimum(
                depth,
                np.interp(
                    x, [0, 340, 640, 1030, 1220, 1920], [95, 112, 255, 255, 167, 150]
                ),
            )
        distance = np.broadcast_to(depth, (1080, 1920))
    elif name in DEEP:
        # Follow the inside curb around the first switchback. Plants on the
        # center island project well above the road at the same distance.
        curb = np.interp(
            x,
            [0, 330, 585, 735, 835, 890, 920, 1920],
            [749, 770, 745, 726, 695, 653, 589, 589],
        )
        distance = np.interp(
            curb - y, [-60, 0, 90, 210, 305, 375], [35, 54, 90, 147, 216, 254]
        )
        island = np.clip(1 - ((x - 616) / 330) ** 2 - ((y - 618) / 196) ** 2, 0, 1)
        distance -= island * np.maximum(0, distance - 85)
        # Side buildings lie nearer than the crest. Keep their upper stories
        # at the same focus as their lower windows.
        distance = np.minimum(
            distance,
            np.interp(
                x,
                [0, 155, 340, 615, 1140, 1710, 1919],
                [112, 146, 235, 255, 187, 154, 128],
            ),
        )
        distance *= 1 - near_weight(name)
    elif name in BRIDGE:
        distance = np.broadcast_to(
            np.interp(y, [615, 692, 767, 837, 844], [255, 205, 130, 125, 18]),
            (1080, 1920),
        )
    elif name == "SF-C":
        # Bay to beach to near grass, with a sloping waterline.
        distance = np.interp(y - 0.052 * x, [540, 770, 875, 1010], [92, 60, 24, 0])
    elif name in ("SF-E", "SF-F"):
        distance = np.broadcast_to(
            np.interp(y, [380, 515, 720, 830], [120, 90, 39, 0]), (1080, 1920)
        )
    else:
        # Hill recedes above the intersection. Right tree is on the near corner.
        hill = np.interp(y, [340, 535, 708, 1080], [115, 78, 60, 12])
        tree = np.clip((x - 790) / 285, 0, 1)
        distance = hill - tree * np.maximum(0, hill - 64)
    return np.rint(distance).astype(np.uint8)


def ffmpeg(*args):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args], check=True
    )


def dry_overlook(output):
    # In the native G view, keep the pier footing and hull above the splice.
    # Feather the neutral water into the existing ripples. Replace the entire
    # coping, leaving the vertical wall and the path in the original exposure.
    # Feather laterally as well as vertically past each occluder. A stepped
    # waterline leaves vertical cuts across the ship wake and beside the pier.
    pier = "clip((Y-618)/7,0,1)"
    hull = "clip((Y-583)/14,0,1)*clip((X-459)/36,0,1)"
    bank = "clip((Y-562)/7,0,1)*clip((X-640)/52,0,1)"
    water = (
        f"max({pier},max({hull},{bank}))*clip((X-275)/25,0,1)"
        "*clip((945-X)/72,0,1)*clip((635+0.079*X-Y)/4,0,1)"
    )
    cap = "clip((Y-730)/4,0,1)*clip((805-Y)/10,0,1)"
    ffmpeg(
        "-i",
        "SF-G.png",
        "-i",
        "neutral.png",
        "-filter_complex",
        "[0:v]format=gbrp[base];[1:v]format=gbrp[donor];"
        f"[base][donor]blend=all_expr='A+(B-A)*max({water},{cap})',format=rgb24",
        "-frames:v",
        "1",
        output,
    )


def plate_inputs(name):
    if name in STREET:
        w, h, x, y = STREET[name][1]
        return [
            "-vf",
            # Cache the cropped frame instead of decoding a 30 MP JPEG every tick.
            (
                f"format=rgb24,crop={w}:{h}:{x}:{y},scale=1920:1080:flags=lanczos,"
                "setsar=1,loop=loop=-1:size=1:start=0"
            ),
        ]
    if name in VISITORS:
        # Occlude the walkers below the back edge of the parapet. Same path,
        # vessel, light pattern and field of view as the empty overlook.
        return [
            "-i",
            "walkers.png",
            "-filter_complex",
            (
                "[0:v]scale=1920:1080:flags=lanczos,setsar=1[bay];"
                "[1:v]format=rgba,scale=160:141:flags=area,crop=160:115:0:0[people];"
                "[bay][people]overlay=x=719:y=724:format=rgb"
            ),
        ]
    name = SOURCE_PLATE.get(name, name)
    lens_input = "scale=1920:1080:flags=lanczos,setsar=1"
    if name in ("SF-C", "SF-E", "SF-G"):
        return ["-vf", lens_input]
    # Attach the weathered inserts in the original 1672x941 street coordinates.
    # The sign beside the steps sits in shade. Retain the cooler evening fill.
    left, right = (
        ("0.79:gg=0.80:bb=0.83", "0.52:gg=0.55:bb=0.54")
        if name == "SF-A"
        else ("0.63:gg=0.65:bb=0.74", "0.43:gg=0.45:bb=0.52")
    )
    graph = (
        "[1:v]format=rgba,split[a][b];"
        f"[a]scale=41:41:flags=area,colorchannelmixer=rr={left}[street];"
        f"[b]scale=37:37:flags=area,colorchannelmixer=rr={right}[steps];"
        "[0:v][street]overlay=x=469:y=447:format=rgb[base];"
        "[base][steps]overlay=x=952:y=453:format=rgb," + lens_input
    )
    return ["-i", "sign.png", "-filter_complex", graph]


def dusk_reflections(device):
    # Static still study. Sample bright wavelets in the *clean* water, before
    # the lens pass. The visible patch ends above the cable rail and walkers.
    y, x = np.ogrid[646:741, 320:1000]
    x = x * 1672 / 1920
    y = y * 941 / 1080
    bank = np.where(x < 461, 620, np.where(x < 646, 585, 565))
    rail = np.minimum(630, 608 + 0.066 * x)
    visible = np.clip((y - bank) / 4, 0, 1) * np.clip((rail - y) / 6, 0, 1)
    # Perspective shortens and narrows the paths toward Marin. Fixed road
    # lights only. The passing cars have no persistent trails on the bay.
    field = np.zeros_like(visible)
    for cx in (
        334,
        382,
        416,
        466,
        502,
        553,
        582,
        612,
        638,
        686,
        722,
        743,
        769,
        793,
        837,
    ):
        t = (cx - 334) / 503
        center = 644 - 62 * t
        field += (1 - 0.5 * t) * np.exp(
            -0.5 * (((x - cx) / (9 - 4 * t)) ** 2 + ((y - center) / (23 - 10 * t)) ** 2)
        )
    return torch.as_tensor(visible * field, device=device, dtype=torch.float32)


class Overlook(SanFrancisco):
    reflections = None

    def configure_room(self):
        super().configure_room()
        # Static headlamp cues at the road surface below the amber streetlights.
        # Source coordinates, skipping both tower legs. No traffic animation.
        y, x = np.ogrid[456:586, :1000]
        emit = np.zeros((130, 1000), dtype="f")
        for cx in (
            32,
            69,
            91,
            153,
            208,
            221,
            278,
            326,
            366,
            412,
            463,
            505,
            517,
            562,
            597,
            626,
            669,
            693,
            706,
            728,
            783,
            800,
        ):
            cy = np.interp(
                cx,
                [0, 150, 300, 400, 500, 600, 700, 780, 850],
                [422, 429, 436, 442, 449, 459, 472, 487, 501],
            )
            r = 1.38 - 0.00073 * cx
            for offset in (-r, r):
                emit += np.exp(
                    -0.5
                    * (
                        (x - cx * 1920 / 1672 - offset) ** 2
                        + (y - cy * 1080 / 941) ** 2
                    )
                    / r**2
                )
        lamp = torch.as_tensor(emit, device=self.device)
        self.lamps = lamp * lamp.new_tensor([1.8, 1.72, 1.55])[:, None, None]

    def light(self, rgb, alpha, bg, *args):
        from seine_finish import gaussian

        # Short-range loss of skylight over the near coping only.
        a = F.pad(alpha[:, :, : self.shape[1] - self.p.x], (self.p.x, 0))
        shade = gaussian(a, 86, 10)
        bg[:, 844:] *= 1 - 0.16 * shade[:, 844:]
        bg[:, 456:586, :1000] += self.lamps
        if self.reflections is not None:
            water = bg[:, 646:741, 320:1000]
            ripple = water[1:2] - gaussian(water[1:2], 2.3)
            glint = self.reflections * (0.07 + (ripple * 36).clamp(0, 1))
            water.add_(glint * water.new_tensor([0.46, 0.20, 0.025])[:, None, None])
        return super().light(rgb, alpha, bg, *args)


def render(name):
    assert name in OFFSET
    source_name = SOURCE_PLATE.get(name, name)
    ref = json.loads(Path("SeineF.scene.json").read_text())
    assert ref == json.loads((PARIS / "SeineF.scene.json").read_text())
    assert START == ref["start"] and COUNT == 375
    assert digest("cache/audit.json") == ref["restoration"]["audit_sha256"]
    for item in (
        "aligned.npy",
        "badge.npy",
        "skin.npy",
        "presenter.py",
        "seine_finish.py",
    ):
        assert digest(PARIS / item) == ref["source_assets"][item], item
    profile = dict(ref["profile"], x=OFFSET[name])
    assert profile["scale"] == 1 and profile["y"] == 0
    original = json.loads(Path("../london-e5-v25/V25.scene.json").read_text())[
        "profile"
    ]
    directory = Path(name)
    directory.mkdir(exist_ok=True)
    (directory / "scene.json").write_text(json.dumps(profile, indent=2))
    np.save(directory / "defocus.npy", focus_map(name))
    plate_input = Path(source_name + ".png")
    if name in STREET:
        plate_input = Path(STREET[name][0])
    if name in RELIT:
        plate_input = directory / "dry.png"
        dry_overlook(plate_input)
    # A static input stream allows the original history, motion protection,
    # camera and output cadence to settle exactly as they do in the benchmark.
    ffmpeg(
        "-loop",
        "1",
        "-framerate",
        "25",
        "-i",
        plate_input,
        *plate_inputs(name),
        "-frames:v",
        str(COUNT),
        "-c:v",
        "libx264rgb",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "0",
        directory / "plate.mp4",
    )
    rail_inputs = []
    if name in RAIL:
        # The near layer stays separate from the distant plate for lens filtering.
        ffmpeg(
            "-i",
            "stoop.png",
            "-vf",
            "scale=1920:492:flags=area,format=rgba,setsar=1",
            directory / "rail.png",
        )
        rail_inputs = [
            "-i",
            directory / "rail.png",
            "-filter_complex",
            f"overlay=0:{RAIL_TOP}:format=rgb",
        ]
    ffmpeg(
        "-i",
        directory / "plate.mp4",
        *rail_inputs,
        "-frames:v",
        "1",
        directory / "clean.png",
    )
    job = Session(
        Path("."),
        name,
        SOURCE,
        "cuda",
        start=START,
        finish_class=LocationStill
        if name in STREET
        else RailShot
        if name in RAIL
        else Overlook
        if name in BRIDGE
        else SanFrancisco,
    )
    job.finish.progressive = name in DEEP or name in BRIDGE or name in STREET
    if name in STREET:
        job.finish.view = name
    if name in RELIT:
        job.finish.reflections = dusk_reflections(job.finish.device)
    if name in ("SF-E", "SF-F"):
        job.finish.near = torch.as_tensor(near_weight(name), device=job.finish.device)[
            None
        ]
    if name in RAIL:
        job.finish.load_rail(directory / "rail.png")
    job.finish.configure_room()
    job.finish.card = job.finish.card.astype("f")
    for i, axis in enumerate(("x", "y")):
        job.finish.card[:, i] = (job.finish.card[:, i] - original[axis]) / original[
            "scale"
        ] + profile[axis]
    with TemporaryDirectory() as tmp:
        clip = Path(tmp) / "stills.mp4"
        with job:
            job.render(clip, START, START + COUNT, output_writer=direct)
        for key in ("analysis", "start", "detail", "windows"):
            assert job.audit[key] == ref[key], key
        for frame in FRAMES:
            ffmpeg(
                "-i",
                clip,
                "-vf",
                f"select='eq(n,{frame})',scale=in_color_matrix=bt709:out_range=full",
                "-frames:v",
                "1",
                directory / f"{frame:03d}.png",
            )
    job.audit.update(
        baseline="SeineF",
        restoration=ref["restoration"],
        stills_24fps=FRAMES,
        plate_image_sha256=digest(
            str(plate_input) if name in STREET else source_name + ".png"
        ),
        photo_crop=STREET[name][1] if name in STREET else None,
        sign_sha256=digest("sign.png") if source_name in ("SF-A", "SF-B") else None,
        rail_sha256=digest("stoop.png") if name in RAIL else None,
        visitors_sha256=digest("walkers.png") if name in VISITORS else None,
        neutral_sha256=digest("neutral.png") if name in RELIT else None,
        progressive_focus=job.finish.progressive,
        motion="static background, no Wan",
    )
    (directory / "audit.json").write_text(json.dumps(job.audit, indent=2))
    print(name, "finished", FRAMES)


if __name__ == "__main__":
    render(sys.argv[1])
