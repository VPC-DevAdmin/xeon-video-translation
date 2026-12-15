"""Rebuild calibrated and archived plates from HDR panoramas."""

import argparse
import json
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from . import daylight, media
from .composite import Indoor


def generate(source, output, profile, scene, control=False):
    if control and "control" not in scene:
        raise ValueError("No frozen control for this profile")
    archived = "archived_camera" in scene
    size = (1920, 1080) if archived else scene["crop"][2:]
    daylight.check_camera(scene, profile, tuple(size))
    daylight.check_file(
        source, scene["lighting_sha256" if control else "source_sha256"]
    )
    if control:
        values = scene["control"]
        profile = replace(
            profile,
            **{
                k: values[k]
                for k in ("yaw", "pitch", "hfov", "vfov", "defocus", "exposure")
            },
        )
        projection = media.perspective(profile, size)
    elif "control" not in scene:
        values = scene
        projection = (
            media.perspective(profile, size)
            if archived
            else media.perspective(profile, scene["canvas"], scene["crop"])
        )
    else:
        values = scene
        # Preserve the precision of the original camera recipe.
        profile = replace(profile, vfov=float(f"{profile.vfov:.6g}"))
        projection = media.perspective(profile, scene["canvas"], scene["crop"])
        projection += ",eq=contrast=1.08:brightness=0.004:saturation=1.13"
    curves = []
    for channel, balance in zip("rgb", profile.balance):
        v = f"{channel}(X,Y)*{profile.exposure * balance}"
        gamma = "0.454545"
        if scene.get("room"):
            v = f"{channel}(X,Y)*{profile.exposure}*{balance:.2f}"
            gamma = "0.476"
        curves.append(f"{channel}='pow(max(0,{v})/(1+{v}),{gamma})'")
    filters = (
        "format=gbrpf32le,geq="
        + ":".join(curves)
        + ",format=gbrp16le,"
        + projection
        + f",gblur=sigma={profile.defocus},format=rgb24"
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        temp = Path(work) / "image.png"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(source),
                "-vf",
                filters,
                "-frames:v",
                "1",
                str(temp),
            ],
            check=True,
        )
        daylight.check_file(temp, values["plate_sha256"])
        temp.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--control",
        action="store_true",
        help="Recreate the control reflection plate from the 2K map",
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose an unused PNG output")
    params = json.loads(args.profile.read_text())
    scene = params.pop("daylight")
    generate(args.source, args.output, Indoor(**params), scene, args.control)


if __name__ == "__main__":
    main()
