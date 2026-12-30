"""Bounded-memory video IO. The source grid is defined once, before trimming."""

import json
import subprocess
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np

FPS = 25


def probe(path):
    streams = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"]
    if not streams:
        raise ValueError(f"No video in {path}")
    s = streams[0]
    if any(item.get("rotation", 0) for item in s.get("side_data_list", [])):
        raise ValueError("Normalize source orientation before preparing scene assets")
    return s


def size(s):
    return s["height"], s["width"]


@contextmanager
def reader(path, start=0, *, source=False, gray=False, native=False):
    info = probe(path)
    if not source and not native and Fraction(info["avg_frame_rate"]) != FPS:
        raise ValueError(f"{path} must be on the {FPS} fps grid")
    shape = (*size(info), 1 if gray else 3)
    filters = ([f"fps={FPS}"] if source else []) + [
        f"trim=start_frame={start}",
        f"setpts=N/({FPS}*TB)",
    ]
    if native:
        filters = [f"trim=start_frame={start}"]
    if not gray:
        # Untagged older London plates were generated with the SD matrix.
        matrix = "bt709" if info.get("color_space") == "bt709" else "auto"
        filters += [f"scale=in_color_matrix={matrix}:out_range=full"]
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "3",
        "-filter_threads",
        "2",
        "-i",
        str(path),
        "-an",
        "-vf",
        ",".join(filters),
        "-pix_fmt",
        "gray" if gray else "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:

        def read():
            data = proc.stdout.read(int(np.prod(shape)))
            if not data and proc.wait() == 0:
                return None
            if len(data) != np.prod(shape):
                raise RuntimeError(f"Short decode from {path}")
            return np.frombuffer(data, dtype=np.uint8).reshape(shape)

        try:
            yield read
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stdout.close()


@contextmanager
def writer(path, shape, watermark=None, *, fine=False):
    h, w = shape
    out = Path(path)
    tmp = out.with_suffix(".partial.mp4")
    filters = ["scale=out_color_matrix=bt709:out_range=tv", "format=yuv420p"]
    if watermark:
        filters.append(watermark)
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vf",
        ",".join(filters),
        "-c:v",
        "libx264",
        "-preset",
        "medium" if fine else "fast",
        "-crf",
        "13" if fine else "15",
        "-threads",
        "6",
        "-bf",
        "0",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-video_track_timescale",
        "90000",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    try:
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            yield proc.stdin.write
        if proc.returncode:
            raise RuntimeError(f"Scene encode failed for {path}")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
