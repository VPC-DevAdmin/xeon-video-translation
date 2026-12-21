"""Run in the v17 review folder beside v16mix and reference."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from compare_v15 import PATCHES, REGIONS, verify
from motion_v15 import encode
from scene_render.prepare import digest
from scipy import signal
from v17 import CONTROLS, SOUND, VARIANTS, WEATHER

BASE = Path("../v16mix/V16Mix")
CONTROL = Path(str(BASE) + "-English.mp4")


def video_hash(file):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            file,
            "-map",
            "0:v",
            "-c",
            "copy",
            "-f",
            "hash",
            "-",
        ],
        text=True,
    ).strip()


def publish():
    original = json.loads(BASE.with_suffix(".scene.json").read_text())
    for name in VARIANTS:
        audio = Path("outdoor.wav") if name in SOUND else CONTROL
        source = CONTROL if name == "V17A" else Path(name + ".mp4")
        output = Path(name + "-English.mp4")
        codec = ["-c:a", "aac", "-b:a", "256k"] if name in SOUND else ["-c:a", "copy"]
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                source,
                "-i",
                audio,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                *codec,
                "-metadata",
                "comment=Original English performance with AI-generated London background, "
                + name,
                "-movflags",
                "+faststart",
                output,
            ],
            check=True,
        )
        if name == "V17A":
            if video_hash(output) != video_hash(CONTROL):
                raise ValueError("Audio control changed video")
            info = {
                **original,
                "scene": name,
                "video_copy_of": original["scene"],
                "outdoor_sha256": digest(audio),
            }
            Path(name + ".scene.json").write_text(json.dumps(info, indent=2))


def check_audio():
    """Check the actual delivered stereo streams using a unity-gain downmix."""

    def read(path):
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                path,
                "-vn",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-f",
                "f32le",
                "-",
            ]
        )
        samples = np.frombuffer(raw, "<f4").reshape(-1, 2)
        if not 1440000 <= len(samples) < 1441024:
            raise ValueError(f"Unexpected audio length in {path}")
        return samples[:1440000]

    def level(x):
        return round(float(10 * np.log10(np.mean(x**2))), 3)

    source = read(CONTROL)
    active = np.repeat(np.mean(source.reshape(-1, 2400, 2) ** 2, (1, 2)) > 0.0008, 2400)
    results = {}
    for name in [BASE.name, *VARIANTS]:
        samples = source if name == BASE.name else read(name + "-English.mp4")
        offsets = []
        for first in range(0, len(samples), 480000):
            chunk = slice(first, first + 480000)
            corr = signal.correlate(samples[chunk].mean(1), source[chunk].mean(1))
            offsets.append(int(corr.argmax() - 479999))
        change = level(samples[active]) - level(source[active])
        if max(map(abs, offsets)) > 96 or abs(change) > 0.25 or abs(samples).max() >= 1:
            raise ValueError(f"Audio alignment, level or clipping in {name}")
        results[name] = {
            "offset_samples": offsets,
            "active_dbfs": level(samples[active]),
            "pause_dbfs": level(samples[864000:890400]),
            "peak": round(float(abs(samples).max()), 4),
        }
    Path("audio-check.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    publish()
    check_audio()
    shutil.copyfile(Path(__file__).with_name("compare_v17.html"), "index.html")
    PATCHES.update(
        shoulder=(1124, 568),
        sky=(465, 75),
        traffic=(410, 519),
        river=(330, 615),
        window=(1540, 340),
    )
    REGIONS.update(shoulder=(1124, 565, 1194, 624), crown=(1300, 260, 1355, 284))
    weather = digest("continuity.mp4")
    verify(
        list(VARIANTS),
        base=BASE,
        controls=CONTROLS,
        variants=VARIANTS,
        plate_hashes=dict.fromkeys(WEATHER, weather),
        alternate_audio=SOUND,
    )
    labels = {
        "V16Mix": "Baseline",
        "V17B": "Material stability",
        "V17C": "Sensor",
        "V17D": "Edges",
        "V17E": "Weather",
        "V17Mix": "Combined",
    }
    encode(
        "V17Mix-pair.mp4",
        ["V16Mix", "V17Mix"],
        labels=labels,
        baseline=BASE,
        audio_index=1,
    )
    encode("V17-motion.mp4", list(labels), labels=labels, baseline=BASE, audio_index=5)
