"""Run from v20 beside v19 and reference. Same encoder and English packets."""

import json
import subprocess as sp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "london_e5_v19"))
from publish import ENC, FF, audio

BASE = Path("../v19/V19Mix-English.mp4")
NAMES = ["V19Mix", "V20A", "V20B", "V20C", "V20D", "V20E"]
FILES = [Path(k + "-English.mp4") for k in NAMES]


def verify(path):
    v, a = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]
        )
    )["streams"]
    assert (
        int(v["nb_frames"]),
        v["avg_frame_rate"],
        float(v["duration"]),
        float(a["duration"]),
    ) == (120, "24/1", 5.0, 5.0)
    assert audio(path) == audio("five.m4a")
    return v["width"], v["height"]


def publish():
    expected = json.loads(BASE.with_name("V19Mix.scene.json").read_text())
    assert expected["profile"]["scale"] == 0.85 and expected["start"] == 437
    expected["windows"] = [{"start": 437, "end": 562, "edit_sha256": []}]
    # Last copied AAC packet overlaps the five-second boundary. Trim its duration.
    sp.run(
        FF
        + [
            "-i",
            BASE,
            "-map",
            "0:a",
            "-t",
            "5",
            "-c",
            "copy",
            "-bsf:a",
            "setts=duration='min(DURATION,240000-PTS)'",
            "five.m4a",
        ],
        check=True,
    )
    assert audio("five.m4a") == sp.check_output(
        FF + ["-i", BASE, "-t", "5", "-map", "0:a", "-c", "copy", "-f", "hash", "-"]
    )
    fingerprint = None
    for name, path, weight in zip(
        NAMES, FILES, [None, 0.20, 0.40, 0.60, "adaptive", "face"]
    ):
        meta = json.loads(Path(name + ".scene.json").read_text())
        if weight is not None:
            extra = meta.pop("restoration")
            assert extra["weight"] == weight and extra["source_matches"] == 125
            assert extra["source"] == expected["analysis"]["source"]
            fingerprint = fingerprint or extra["audit_sha256"]
            assert fingerprint == extra["audit_sha256"]
        assert meta == dict(expected, scene=name)
        sp.run(
            FF
            + [
                "-i",
                name + ".mp4",
                "-i",
                "five.m4a",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-vf",
                "fps=24",
                *ENC,
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                "-metadata",
                f"comment={name} original English, generated London scene"
                + (", AI facial restoration study" if weight else ""),
                path,
            ],
            check=True,
        )
        assert verify(path) == (1920, 1080)
        print(path, flush=True)


if __name__ == "__main__":
    publish()
