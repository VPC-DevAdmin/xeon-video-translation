"""Encode the two synchronized review grids and the native-pixel presenter pair."""

import os
import shutil
import subprocess
from pathlib import Path

FONT = os.getenv("REVIEW_FONT", "/System/Library/Fonts/Supplemental/Arial Bold.ttf")
LABELS = {
    "V14C": "Baseline",
    "V15A": "Resampling",
    "V15B": "Temporal detail",
    "V15C": "Local contrast",
    "V15D": "Material lighting",
    "V15E": "Camera finish",
    "V15Mix": "Combined",
}


def encode(
    output, variants, *, labels=LABELS, baseline=Path("../v14/V14C"), audio_index=0
):
    pair = len(variants) == 2
    inputs = []
    filters = []
    streams = ""
    for i, version in enumerate(variants):
        prefix = str(baseline.parent) + "/" if version == baseline.name else ""
        inputs.extend(["-i", f"{prefix}{version}-English.mp4"])
        view = "crop=960:960:850:120" if pair else "scale=960:540:flags=lanczos"
        if len(variants) == 6:
            view = "crop=640:664:1016:184"
        filters.append(
            f"[{i}:v]{view},drawtext=fontfile='{FONT}':text='{version}  /  {labels[version]}'"
            f":fontsize=21:x=21:y=19:fontcolor=white:box=1:boxcolor=0x102027@0.86:boxborderw=9[a{i}]"
        )
        streams += f"[a{i}]"
    layout = (
        "hstack"
        if pair
        else "xstack=inputs=4:layout=0_0|964_0|0_544|964_544:fill=0x172128"
    )
    if len(variants) == 6:
        layout = "xstack=inputs=6:layout=0_0|644_0|1288_0|0_668|644_668|1288_668:fill=0x172128"
    filters.append(streams + layout + "[grid]")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[grid]",
            "-map",
            f"{audio_index}:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
            output,
        ],
        check=True,
    )


if __name__ == "__main__":
    encode("ABC.mp4", ["V14C", "V15A", "V15B", "V15C"])
    encode("DEMix.mp4", ["V14C", "V15D", "V15E", "V15Mix"])
    encode("pair.mp4", ["V14C", "V15Mix"])
    shutil.copyfile(Path(__file__).with_name("compare_v15.html"), "index.html")
