"""Full-length Budapest 26B, with one tram and continuous Hungarian speech."""

import json
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from budapest_v11 import AlignmentFinish
from danube_v14 import GrainMatch
from korzo_v11 import geometry
from line2_plate import GeneratedTram
from scene_render.finish import linear
from scene_render.media import reader
from seine_finish import gaussian, smooth
from treatment import COUNT, SOURCE, START, Session
from wan05_tram import Interaction05
from wan14_presenter import Integration14
from wan15_face import Face15
from wan16_scene import Surround16
from wan17_study import Study17
from wan18_study import Study18
from wan26_scene import SD, sensor26


class Presenter(
    Study18, Study17, Surround16, Face15, Integration14, GrainMatch, AlignmentFinish
):
    variant = replace(AlignmentFinish.variant, optics="V11C")
    version = "D"
    study15 = study16 = trial17 = trial18 = "Mix"

    def configure(self, flags):
        # Exterior London foliage coverage is never used in a Budapest shot.
        super().configure(flags.replace("D", ""))
        self.track = json.loads(Path("track.json").read_text())["track"]

    def frame(self, src, mask, plate, normals, tiles, index, *args):
        n = int((index + 0.5) * 24 / 25)
        self.n05 = n
        field, rails = self.tram.sample(min(n, 359))
        self.active = field.max() > 0 and n < 360
        if self.active:
            self.left, self.right, self.shade = map(float, field)
            self.rail_field = torch.as_tensor(rails, device=self.device)[None, None, :]
        self.passes = []
        plate = self.interaction.ground(plate, n)
        frame = super().frame(
            src, mask, self.tram.plate(plate, n), normals, tiles, index, *args
        )
        assert self.passes == ["light", "background", "camera", "grain"]
        return frame

    def expose_frame(self, composite, index):
        self.frame26 = index
        self.passes.append("camera")
        return self.lens14(composite, index)

    def finish_noise(self, noise, alpha, x, y):
        self.passes.append("grain")
        return sensor26(self, noise * self.sensor, alpha, x, y, SD["B"])

    def light(self, rgb, alpha, bg, *args):
        self.passes.append("light")
        fg = super().light(rgb, alpha, linear(self.tensor(self.control)), *args)
        if not self.active:
            return fg
        surfaces = args[-1]
        # Broad outward-facing lobes derived from the live silhouette.
        soft = gaussian(alpha, 21, 3)
        up = F.pad(soft[:, :-46], (0, 0, 46, 0))
        padded_left = F.pad(soft[:, :, :-61], (61, 0))
        r = F.pad(soft[:, :, 61:], (0, 61))
        left = (soft - 0.74 * padded_left - 0.26 * up).clamp_min(0)
        right = (soft - 0.74 * r - 0.26 * up).clamp_min(0)
        skin = 1 - smooth(surfaces.skin, 0.015, 0.25)
        material = (surfaces.cloth + surfaces.hair).clamp(0, 1) * skin * alpha
        # No change to hands, frontal skin, eyes, lanyard or badge.
        x = torch.arange(1920, device=fg.device)[None, None, :]
        side = smooth((x - 945).abs(), 168, 278)
        material *= 1 - smooth(self.rows, 0.77, 0.86)
        material *= torch.maximum(
            side, (1 - smooth(self.rows, 0.16, 0.23)) * surfaces.hair
        )
        lev = material * (left * self.left + right * self.right) * 3.4
        sky = material * (left + right).clamp_max(1) * self.shade
        wrap = fg.new_tensor([0.011, 0.0052, 0.0016])[:, None, None]
        loss = fg.new_tensor([0.022, 0.05, 0.098])[:, None, None]
        return fg * (1 - loss * sky) + lev * wrap

    def focus_background(self, bg):
        self.passes.append("background")
        out = super().focus_background(bg)
        if not self.active:
            return out
        # The lit rim faces up or sideways. Only iron receives it.
        m = self.rail
        soft = gaussian(m, 5, 2)
        rim = (soft - F.pad(soft[:, :-11], (0, 0, 11, 0))).clamp_min(0)
        left = (soft - F.pad(soft[:, :, :-10], (10, 0))).clamp_min(0)
        right = (soft - F.pad(soft[:, :, 10:], (0, 10))).clamp_min(0)
        facing = 0.115 + 0.85 * rim + 0.42 * (left + right)
        power = m * facing * self.rail_field * (1 - 0.52 * self.occlusion)
        result = (
            out * (1 - 0.035 * m * self.shade)
            + power * bg.new_tensor([0.051, 0.026, 0.008])[:, None, None]
        )

        result = self.interaction.metal(result, self.n05, m, facing, self.occlusion)
        return result


def cycle(frames, i):
    # The clean plates are in world space, before camera motion or grain.
    # Overlap only the city and water. Never loop the tram, audio or subject.
    previous = 0
    for start in (335, 664, 1003):
        if i < start:
            break
        if i < start + 36:
            t = (i - start) / 36
            w = t * t * (3 - 2 * t)
            return cv.addWeighted(frames[i - previous], 1 - w, frames[i - start], w, 0)
        previous = start
    return frames[i - previous]


@torch.inference_mode()
def render(start, end):
    assert START == 0 and COUNT == 1218 and 0 <= start < end <= COUNT
    cv.setNumThreads(2)
    geometry()
    torch.set_num_threads(3)
    assert Path("revised/passed").is_file()
    warm = max(0, start - 20)
    frames = np.memmap("clean.raw", mode="r", dtype="uint8", shape=(375, 1080, 1920, 3))
    job = Session(
        Path("."), "Budapest", SOURCE, "cuda", start=warm, finish_class=Presenter
    )
    assert job.total == COUNT and job.finish.p.scale == 1
    finish = job.finish
    finish.configure_room()
    finish.exposures = [None] * warm
    finish.tram = GeneratedTram()
    finish.interaction = Interaction05(finish.tram, "Mix")
    # The control supplies only broad fill and edge colour. It has no tram.
    with reader(Path("../cities-motion-11C/Budapest/plate.mp4")) as get:
        finish.control = get()
    with ExitStack() as stack:
        edit = []
        for k in range(warm // 250, (end - 1) // 250 + 1):
            data = stack.enter_context(
                np.load(f"revised/edit{k}.speech.npz", allow_pickle=False)
            )
            rects = data["rectangles"]
            assert int(data["version"]) == 1 and int(data["start"]) == k * 250
            assert rects.shape == (min(250, COUNT - k * 250), 4)
            edit.append((250 * k, rects, data))
        src = stack.enter_context(reader(SOURCE, warm, source=True))
        matte = stack.enter_context(reader(job.alpha, warm, gray=True))
        dest = Path(f"segment-{start}-{end}.mkv")
        tmp = dest.with_suffix(".partial.mkv")
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            "25",
            "-i",
            "-",
            "-threads",
            "3",
            "-c:v",
            "libx264rgb",
            "-qp",
            "0",
            "-preset",
            "ultrafast",
            str(tmp),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for i in range(warm, end):
                video, alpha = src(), matte()
                tiles = [
                    (rect[i - a], data[str(i - a)])
                    for a, rect, data in edit
                    if 0 <= i - a < len(rect)
                ]
                assert len(tiles) == 1 and video is not None and alpha is not None, i
                frame = finish.frame(
                    video,
                    alpha,
                    cycle(frames, i),
                    (job.x0, job.normals[i]),
                    tiles,
                    i,
                    None if job.detail is None else job.detail[i],
                    None if job.reconstruction is None else job.reconstruction[i],
                )
                if i >= start:
                    enc.stdin.write(memoryview(frame))
                if i % 40 == 0 or i == start:
                    print(i, flush=True)
        assert enc.returncode == 0
        tmp.replace(dest)
        print("finished", dest)


if __name__ == "__main__":
    render(int(sys.argv[1]), int(sys.argv[2]))
