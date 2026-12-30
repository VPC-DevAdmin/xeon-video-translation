"""Export one 60-second cycle of a supported scene without a presenter."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from . import ambient, optics


def export(profile, source, depth, output):
    if output.exists() or output.suffix.lower() != ".mp4":
        raise ValueError("Choose a new MP4 output")
    params = json.loads(profile.read_text())
    scene = params["daylight"]
    plate, _ = optics.prepare(
        (source, depth), scene, (1920, 1080), params["defocus"], focus_only=True
    )
    motion = ambient.Ambient(plate, scene)
    fps = 25
    with tempfile.TemporaryDirectory(dir=output.parent) as d:
        movie = Path(d) / "background.mp4"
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
            "1920x1080",
            "-r",
            str(fps),
            "-i",
            "-",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv",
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
            "5",
            "-g",
            str(fps * ambient.PERIOD),
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p, p.stdin:
            for i in range(fps * ambient.PERIOD):
                p.stdin.write(motion.frame(i / fps).tobytes())
        if p.returncode:
            raise RuntimeError("Failed to encode ambient background")
        movie.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "source", "depth", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    export(args.profile, args.source, args.depth, args.output)
