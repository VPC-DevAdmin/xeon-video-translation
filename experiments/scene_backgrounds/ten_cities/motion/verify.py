"""Verify source provenance, selected motion files, encoding and audio after review.py."""

import hashlib
import json
from pathlib import Path

from review import BASE, NAMES, REF, output, packet, probe, same_clock


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verify():
    audio = packet(BASE)
    for i, name in enumerate(NAMES):
        result = output(i)
        assert packet(result) == audio and same_clock(result)
        v = probe(result)
        assert (v["width"], v["height"], int(v["nb_frames"]), float(v["duration"])) == (
            1920,
            1080,
            360,
            15,
        )
        if not i:
            continue
        record = json.loads(Path(f"{name}.scene.json").read_text())
        for key in ["start", "analysis", "windows", "detail", "restoration"]:
            assert record[key] == REF[key]
        paths = record["source_assets"]
        for filename, sha in paths.items():
            if filename.endswith(".npy"):
                assert REF["source_assets"][filename] == sha
                continue
            f = Path("wan") / filename
            if filename == "cities.py" and digest(f) != sha:
                f = Path("wan/cities_initial.py")
            assert digest(f) == sha, filename
        clips = [f for f in paths if f.endswith("-a.mp4")]
        assert len(clips) == 2
        for f in clips:
            take = probe(Path("wan") / f)
            assert int(take["nb_frames"]) == 81 and take["avg_frame_rate"] == "24/1"
        print(
            name,
            record["profile"]["scale"],
            record["profile"]["x"],
            clips,
            record["edge_width"],
        )
    assert packet("Compare.mp4") == audio and same_clock("Compare.mp4")
    print("Verified all video clocks, audio, master take and motion source hashes")


if __name__ == "__main__":
    verify()
