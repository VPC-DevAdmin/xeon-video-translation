"""Run from the local v22 review folder beside v21 and v17."""

import hashlib
import json
import subprocess as sp
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path("../v21/V21-English.mp4")
REF = Path("../reference/London-E5-target.png")
ALL = ["V22" + k for k in "ABCDEF"] + ["V22Mix", "V22Select", "V22Pier"]
LABELS = ["V21"] + ALL
FILES = [BASE] + [Path(n + "-English.mp4") for n in ALL]
FF = ["ffmpeg", "-v", "error", "-nostdin", "-y"]


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def packet(path, which):
    return (
        sp.check_output(
            FF + ["-i", path, "-map", "0:" + which, "-c", "copy", "-f", "hash", "-"]
        )
        .decode()
        .strip()
    )


def verify(path, shape=(1920, 1080)):
    video, audio = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]
        )
    )["streams"]
    assert (video["width"], video["height"]) == shape
    assert (
        int(video["nb_frames"]),
        video["avg_frame_rate"],
        float(video["duration"]),
        float(audio["duration"]),
    ) == (360, "24/1", 15, 15)
    assert audio["sample_rate"] == "48000" and audio["channels"] == 2
    assert video["color_space"] == "bt709"


def sound():
    def read(name):
        arr, sr = sf.read("../v17/" + name + ".wav", frames=15 * 48000)
        assert sr == 48000 and arr.shape == (720000, 2)
        return arr

    bed = read("ambience")
    voice = read("outdoor") - bed
    # Reflections off nearby brick. Short, asymmetric, filtered and quiet.
    mono = voice.mean(1)
    filtered = np.convolve(mono, np.hanning(15) / 7, mode="same")
    early = np.zeros_like(voice)
    for ms, db, pan in [(17, -29, (0.60, 1)), (32, -34, (1, 0.58))]:
        offset = round(48 * ms)
        early[offset:] += filtered[:-offset, None] * 10 ** (db / 20) * np.array(pan)

    def rms(z):
        return float(10 * np.log10(np.mean(z * z) + 1e-15))

    stats = {}
    for target in (-23, -20):
        room = bed * 10 ** ((target + 26) / 20)
        mix = voice + early + room
        assert abs(mix).max() < 0.99
        sf.write(f"outdoor{target}.wav", mix, 48000, subtype="PCM_24")
        stats[target] = {
            "bed_dbfs": rms(room),
            "voice_dbfs": rms(voice),
            "peak_dbfs": float(20 * np.log10(abs(mix).max())),
            "early_dbfs": rms(early),
        }
    Path("audio.json").write_text(json.dumps(stats, indent=2))
    sp.run(
        FF + ["-i", "outdoor-20.wav", "-c:a", "aac", "-b:a", "256k", "exterior.m4a"],
        check=True,
    )

    sp.run(
        FF + ["-i", "outdoor-23.wav", "-c:a", "aac", "-b:a", "256k", "outdoor-23.m4a"],
        check=True,
    )


def quiet():
    src = "V22Mix-English.mp4"
    dest = "V22Mix-quiet-English.mp4"
    sp.run(
        FF
        + [
            "-i",
            src,
            "-i",
            "outdoor-23.m4a",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            dest,
        ],
        check=True,
    )
    verify(dest)
    assert packet(dest, "v") == packet(src, "v") and packet(dest, "a") == packet(
        "outdoor-23.m4a", "a"
    )


def publish(name):
    assert name in ALL
    base = json.loads(BASE.with_name("V21.scene.json").read_text())
    assert base["profile"]["scale"] == 0.85 and base["windows"] == [
        {"start": 437, "end": 812, "edit_sha256": []}
    ]
    src = Path(name + ".mp4")
    if name == "V22F":
        src = BASE
        meta = {
            **base,
            "scene": name,
            "trial": {"flags": "F", "source_video": digest(src)},
        }
        Path(name + ".scene.json").write_text(json.dumps(meta, indent=2))
    meta = json.loads(Path(name + ".scene.json").read_text())
    flags = meta.pop("trial")["flags"]
    assert flags == (
        {"V22Mix": "ABCDE", "V22Select": "ABCD", "V22Pier": "ABCDP"}.get(name, name[-1])
    )
    if "D" in flags or "E" in flags:
        assert meta["plate_sha256"] == digest(
            ("V22D" if name in ("V22Select", "V22Pier") else name) + "-plate.mp4"
        )
        meta["plate_sha256"] = base["plate_sha256"]
    assert meta == dict(base, scene=name)
    if "D" in flags:
        assert json.loads(Path(name + ".scene.json").read_text())["trial"][
            "coverage"
        ] == digest("coverage.npy")
    audio = "exterior.m4a" if name in ("V22F", "V22Mix") else BASE
    if name in ("V22Select", "V22Pier"):
        audio = "outdoor-23.m4a"
    copy = "A" in flags or name == "V22F"
    enc = (
        ["-c:v", "copy"]
        if copy
        else [
            "-vf",
            "fps=24",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "13",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
        ]
    )
    dest = name + "-English.mp4"
    sp.run(
        FF
        + [
            "-i",
            src,
            "-i",
            audio,
            "-map",
            "0:v",
            "-map",
            "1:a",
            *enc,
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            "-metadata",
            f"comment={name} original English, restored facial detail, generated London scene and stereo ambience",
            dest,
        ],
        check=True,
    )
    verify(dest)
    assert packet(dest, "a") == packet(audio, "a")
    if copy:
        assert packet(dest, "v") == packet(src, "v")
    print(dest, flush=True)


if __name__ == "__main__":
    sound()
    for name in sys.argv[1:] or ALL:
        publish(name)
    if Path("V22Mix-English.mp4").exists():
        quiet()
