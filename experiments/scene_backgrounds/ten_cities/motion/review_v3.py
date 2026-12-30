"""Matched V2 and V3 comparison. Run in the V3 review folder after review.py."""

import subprocess as sp

from comparisons import FONT
from review import BASE, FF, packet, same_clock

# Each pair shares the exact same crop and clock.
ROWS = [
    ("Trafalgar", "Terrace railing", "crop=960:320:0:672"),
    ("Trafalgar", "Facade", "crop=1440:480:480:70,scale=960:320:flags=lanczos"),
    ("Budapest", "Chain Bridge", "crop=960:320:960:132"),
    ("Prague", "Launch", "crop=960:320:960:276"),
]


def matched(rows=ROWS, previous=2):
    command = FF.copy()
    filters = []
    layout = []
    for i, (city, label, crop) in enumerate(rows):
        for j, path in enumerate((f"../v{previous}/", "./")):
            n = 2 * i + j
            command += ["-i", path + city + "-English.mp4"]
            description = f"V{j + previous}     /     {city}     •     {label}"
            if i == 3 and previous == 2:
                description += ["    100%", "    120%"][j]
            filters.append(
                f"[{n}:v]{crop},setsar=1,pad=960:360:0:40:color=0x101d2a,"
                f"drawtext=fontfile='{FONT}':text='{description}':expansion=none:x=22:y=9:"
                f"fontsize=21:fontcolor=0xffdea0[v{n}]"
            )
            layout.append(f"{960 * j}_{360 * i}")
    filters.append(
        "".join(f"[v{k}]" for k in range(8))
        + "xstack=inputs=8:layout="
        + "|".join(layout)
        + "[grid]"
    )
    command += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[grid]",
        "-map",
        "0:a",
        "-c:a",
        "copy",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "Movement.mp4",
    ]
    sp.run(command, check=True)
    assert packet("Movement.mp4") == packet(BASE) and same_clock("Movement.mp4")
    sp.run(FF + ["-i", "Movement.mp4", "-frames:v", "1", "Details.png"], check=True)


if __name__ == "__main__":
    matched()
