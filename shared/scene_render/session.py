"""An ordered render session is shared by all speech cores and silent intervals."""

import json
import re
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .finish import Finish, Profile
from .media import FPS, probe, reader, size, writer
from .prepare import digest


class Session:
    def __init__(self, root, scene_id, source, device="cpu", *, start=0, plate_start=0, finish_class=Finish):
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", scene_id)
            or min(start, plate_start) < 0
        ):
            raise ValueError("Invalid scene ID or frame offset")
        self.source = source
        self.index = start
        self.plate_start = plate_start
        self.scene = Path(root) / scene_id
        key = digest(source)
        folder = Path(root) / "sources" / key
        meta = json.loads((folder / "analysis.json").read_text())
        self.shape = size(probe(source))
        self.alpha = folder / "alpha.mkv"
        self.plate = self.scene / "plate.mp4"
        profile = self.scene / "scene.json"
        self.total = meta["frames"]
        plate = probe(self.plate)
        self.plate_frames = int(plate["nb_frames"]) if "nb_frames" in plate else None
        if (
            meta["source"] != key
            or meta["fps"] != FPS
            or meta["version"] != 1
            or self.shape != (meta["height"], meta["width"])
            or digest(self.alpha) != meta["alpha_sha256"]
            or size(plate) != self.shape
        ):
            raise ValueError("Scene, source and analysis do not match")
        self.normals = None
        if "normal_x" in meta:
            path = folder / "normals.npy"
            if digest(path) != meta["normals_sha256"]:
                raise ValueError("Geometry checksum mismatch")
            self.normals = np.load(path, mmap_mode="r", allow_pickle=False)
            self.x0 = meta["normal_x"]
        depth = self.scene / "defocus.npy"
        p = Profile(**json.loads(profile.read_text()))
        if (
            p.key
            or p.overhead
            or p.material_light
            or p.sky_light
            or p.material_shadows
            or p.face_light
            or p.cloth_depth
        ) and self.normals is None:
            raise ValueError("Directional lighting requires source normals")
        if p.optical_match and not depth.exists():
            raise ValueError("Optical matching requires a depth map")
        self.finish = finish_class(
            p,
            self.shape,
            device,
            np.load(depth, allow_pickle=False) if depth.exists() else None,
        )
        self.audit = {
            "analysis": meta,
            "scene": scene_id,
            "profile": vars(p),
            "plate_sha256": digest(self.plate),
            "depth_sha256": digest(depth) if depth.exists() else None,
            "start": start,
            "plate_start": plate_start,
            "windows": [],
            "perceptual_quality_certified": False,
        }

        def load_correction(name):
            directory = folder / name
            info = json.loads((directory / f"{name}.json").read_text())
            path = directory / "delta.npy"
            if (
                info["version"] != 1
                or (
                    name == "reconstruction"
                    and info.get("method") != "backprojection-v1"
                )
                or (name == "detail" and "method" in info)
                or info["source"] != key
                or info["frames"] != self.total
                or info["alpha_sha256"] != meta["alpha_sha256"]
                or info["sha256"] != digest(path)
            ):
                raise ValueError("Detail analysis mismatch")
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if values.dtype != np.int8 or values.shape != (
                self.total,
                *self.shape,
            ):
                raise ValueError("Detail grid mismatch")
            self.audit[name] = info
            return values

        self.detail = (
            load_correction("detail")
            if p.temporal_detail or p.supported_texture
            else None
        )
        self.reconstruction = (
            load_correction("reconstruction") if p.reconstruction else None
        )

    def require_coverage(self, end):
        count = end - self.audit["start"]
        if (
            self.plate_frames is not None
            and count + self.plate_start > self.plate_frames
        ):
            raise ValueError(
                f"Scene needs {count} frames from plate offset {self.plate_start}, plate has {self.plate_frames}"
            )

    def __enter__(self):
        with ExitStack() as stack:
            self.src = stack.enter_context(reader(self.source, self.index, source=True))
            self.mask = stack.enter_context(reader(self.alpha, self.index, gray=True))
            self.bg = stack.enter_context(reader(self.plate, self.plate_start))
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *args):
        self.stack.close()

    def render(
        self,
        path,
        start,
        end,
        *,
        edits=(),
        tail=None,
        watermark=None,
        check_cancel=None,
        output_writer=writer,
    ):
        if start != self.index or end <= start or end > self.total:
            raise ValueError(
                f"Expected scene frame {self.index}, got [{start},{end}) of {self.total}"
            )
        self.require_coverage(end)
        with ExitStack() as stack:
            ranges = []
            checksums = []

            def load(path):
                data = stack.enter_context(np.load(path, allow_pickle=False))
                rects = data["rectangles"]
                if (
                    int(data["version"]) != 1
                    or not len(rects)
                    or rects.shape != (len(rects), 4)
                ):
                    raise ValueError("Invalid speech edit format")
                checksums.append(digest(path))
                return int(data["start"]), rects, data

            cursor = start
            for edit in edits:
                offset, rects, data = load(edit)
                if offset != cursor:
                    raise ValueError("Missing, duplicated or shifted speech edits")
                ranges.append((offset, rects, data))
                cursor += len(rects)
            if edits and cursor != end:
                raise ValueError("Speech edits do not cover this window")
            if tail:
                ranges.append(load(tail))
            with output_writer(
                path, self.shape, watermark, fine=bool(self.finish.p.shared_sensor)
            ) as write:
                for i in range(start, end):
                    if check_cancel:
                        check_cancel()
                    src, mask, bg = self.src(), self.mask(), self.bg()
                    if src is None or mask is None or bg is None:
                        raise ValueError(
                            f"Source, alpha or scene plate ended at frame {i}"
                        )
                    tiles = [
                        (rects[i - offset], data[str(i - offset)])
                        for offset, rects, data in ranges
                        if 0 <= i - offset < len(rects)
                    ]
                    normals = (
                        None if self.normals is None else (self.x0, self.normals[i])
                    )
                    frame = self.finish.frame(
                        src,
                        mask,
                        bg,
                        normals,
                        tiles,
                        i,
                        None if self.detail is None else self.detail[i],
                        None if self.reconstruction is None else self.reconstruction[i],
                    )
                    write(memoryview(frame))
                    self.index += 1
            self.audit["windows"].append(
                {"start": start, "end": end, "edit_sha256": checksums}
            )
