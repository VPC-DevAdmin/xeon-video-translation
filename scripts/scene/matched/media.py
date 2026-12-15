"""CFR scene I/O. Keep the source, matte and moving background on the same timeline."""

import json
import subprocess as sp
import tempfile
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np


def probe(path):
    info = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,color_space,color_range,codec_name",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    if not info["streams"]:
        raise ValueError(f"No video stream in {path}")
    return info["streams"][0]


def dimensions(info):
    return (info["width"], info["height"])


def rate(info):
    value = info["avg_frame_rate"]
    return Fraction(info["r_frame_rate"] if value == "0/0" else value)


@contextmanager
def decode(path, info, first, count, *, alpha=False):
    width, height = dimensions(info)
    if alpha:
        filters = "format=gray"
        shape = (height, width)
        fmt = "gray"
    else:
        space = info.get("color_space", "bt709")
        if space not in ("bt709", "bt470bg", "smpte170m", "gbr"):
            raise ValueError(f"Convert {path} to SDR BT.709 first (got {space})")
        matrix = "bt601" if space in ("smpte170m", "bt470bg") else "bt709"
        rng = "full" if info.get("color_range") == "pc" else "tv"
        filters = (
            f"scale=in_color_matrix={matrix}:in_range={rng}:out_range=full,format=bgr24"
        )
        shape = (height, width, 3)
        fmt = "bgr24"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "3",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-vf",
        f"trim=start_frame={first}:end_frame={first + count}," + filters,
        "-vsync",
        "0",
        "-pix_fmt",
        fmt,
        "-threads",
        "2",
        "-f",
        "rawvideo",
        "-",
    ]
    with sp.Popen(cmd, stdout=sp.PIPE) as p:

        def frames():
            for i in range(first, first + count):
                arr = np.empty(shape, dtype=np.uint8)
                if p.stdout.readinto(arr) != arr.nbytes:
                    raise ValueError(f"{path} ended before frame {i}")
                yield arr

        try:
            yield frames()
        except BaseException:
            p.kill()
            raise
        else:
            p.stdout.close()
            if p.wait():
                raise RuntimeError(f"Failed to decode {path}")


def window(frames, count):
    """Previous, current and next matte, replicating endpoints."""
    prev = cur = next(frames)
    for i in range(count):
        following = next(frames) if i + 1 < count else cur
        yield prev, cur, following
        prev, cur = cur, following


@contextmanager
def encode(source, out, info, first, count):
    """Only publish a complete render. Short or absent audio must not truncate video."""
    width, height = dimensions(info)
    fps = rate(info)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        movie = Path(tmp) / "render.mp4"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-ss",
            str(float(first / fps)),
            "-t",
            str(float(count / fps)),
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int+bicubic",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-threads",
            "6",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with sp.Popen(cmd, stdin=sp.PIPE) as p:
            try:
                yield p.stdin
                p.stdin.close()
            except BaseException:
                p.kill()
                raise
            if p.wait():
                raise RuntimeError(f"Encoder failed with exit code {p.returncode}")
        result = probe(movie)
        if int(result.get("nb_frames", 0)) != count or rate(result) != fps:
            raise RuntimeError("Unexpected output duration or rate")
        movie.replace(out)


def perspective(profile, size, crop=None):
    """One mirrored camera model for prepared and on-demand backgrounds."""
    width, height = size
    window = "" if crop is None else f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]},"
    return (
        f"v360=input=equirect:output=flat:yaw={profile.yaw}:pitch={profile.pitch}:"
        f"h_fov={profile.hfov}:v_fov={profile.vfov}:w={width}:h={height}:interp=lanczos,"
        f"{window}hflip"
    )


def project(path, size, profile):
    """Tone map the display plate once. Keep the illumination panorama linear."""
    height = size[1]
    curves = []
    for c, gain in zip("rgb", profile.balance):
        v = f"{c}(X,Y)*{profile.exposure}*{gain}"
        curves.append(f"{c}='pow(max(0,{v})/(1+{v}),0.476)'")
    filters = (
        "format=gbrpf32le,geq="
        + ":".join(curves)
        + ",format=gbrp16le,"
        + perspective(profile, size)
        + f",gblur=sigma={profile.defocus * height / 1080},format=rgb24"
    )
    buf = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-vf",
            filters,
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-",
        ]
    )
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
