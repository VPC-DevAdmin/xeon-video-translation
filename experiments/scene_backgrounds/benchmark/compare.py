"""Verify the accepted reference and optionally prepare an internal visual comparison."""

import argparse
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def verify_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Reference changed. Restore the approved copy of {path}")


def reference(manifest, movie):
    record = HERE / manifest["render_record"]
    verify_file(record, manifest["render_record_sha256"])
    verify_file(movie, manifest["delivery_sha256"])
    return json.loads(record.read_text())


def probe(path):
    data = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
        )
    )
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if not video:
        raise ValueError(f"No video in {path}")
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), {})
    fields = (
        "codec_name",
        "width",
        "height",
        "avg_frame_rate",
        "color_space",
        "color_range",
        "duration",
        "start_time",
        "nb_frames",
        "pix_fmt",
    )
    info = {k: video.get(k) for k in fields}
    info["audio"] = {
        k: audio.get(k)
        for k in ("codec_name", "sample_rate", "channels", "start_time", "duration")
    }
    return info


def match(control, candidate):
    if not candidate:
        return "unknown source timing"
    if candidate.get("analysis", {}).get("source") != control["analysis"]["source"]:
        return "different or unknown source"
    if (
        candidate["analysis"].get("fps") != control["analysis"]["fps"]
        or candidate.get("start") != control["start"]
    ):
        return "different or unknown analysis clock or start"
    if candidate.get("windows") != control["windows"]:
        return "different or unknown windows or speech edits"
    return "matching source and edit window declared"


def same_clock(path):
    # The mean rate alone can hide duplicate timestamps or a local speed change.
    pts = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(path),
            ]
        )
    )["frames"]
    return len(pts) == 360 and all(
        abs(float(frame.get("best_effort_timestamp_time", "nan")) - i / 24) < 0.00001
        for i, frame in enumerate(pts)
    )


def review_clip(control, candidate, folder, manifest, record, audit):
    source = match(record, audit)
    info = probe(candidate)
    if (
        info["nb_frames"] not in ("360", None)
        or Fraction(info["avg_frame_rate"]) != 24
        or not same_clock(candidate)
    ):
        raise ValueError(
            "Pairing expects 360 frames starting at zero at 24 fps. Review other durations and rates separately with the scene brief."
        )
    if (info["width"], info["height"]) != (1920, 1080):
        raise ValueError("Pairing expects the 1920 x 1080 control format.")
    # New folder only. Never mutate a delivery, a previous review or its decision.
    folder.mkdir(parents=True, exist_ok=False)
    graph = "[0:v]scale=960:540,setsar=1[a];[1:v]scale=960:540,setsar=1[b];[a][b]hstack=shortest=1"

    def render(vf, name, opts):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-n",
                "-nostdin",
                "-i",
                str(control),
                "-i",
                str(candidate),
                "-filter_complex",
                vf,
                "-an",
                *opts,
                str(folder / name),
            ],
            check=True,
        )

    render(
        graph,
        "F-left.mp4",
        [
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ],
    )
    if not same_clock(folder / "F-left.mp4"):
        raise ValueError("Comparison cadence changed.")
    frames = manifest["reference_frames"]
    select = "+".join(f"eq(n,{n})" for n, _ in frames)
    render(
        graph + f",select='{select}',scale=1280:360,tile=1x{len(frames)}",
        "frames.png",
        ["-frames:v", "1"],
    )
    report = {
        "reference": manifest["id"],
        "candidate": str(candidate),
        "candidate_sha256": digest(candidate),
        "candidate_streams": info,
        "timing": source,
        "rows": frames,
        "human_review": "pending",
    }
    (folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    (folder / "review.md").write_text((HERE / "scene-brief.md").read_text())
    print(f"Left = approved F. Right = candidate. Silent comparison in {folder}.")
    print(f"{source}. Listen to each original separately. Human review pending.")


def main():
    manifest = json.loads((HERE / "seine-f.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=ROOT / manifest["delivery"])
    p.add_argument("--candidate", type=Path)
    p.add_argument(
        "--record",
        type=Path,
        help="Candidate scene JSON for comparison of declared source timing",
    )
    p.add_argument("--out", type=Path, help="New directory for paired outputs")
    args = p.parse_args()
    if bool(args.candidate) != bool(args.out) or (args.record and not args.candidate):
        p.error("Pass --candidate and --out together, optionally with --record.")
    try:
        control = reference(manifest, args.reference)
        print("Verified the approved Seine F movie and render record.")
        if args.candidate:
            audit = json.loads(args.record.read_text()) if args.record else None
            review_clip(
                args.reference, args.candidate, args.out, manifest, control, audit
            )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
