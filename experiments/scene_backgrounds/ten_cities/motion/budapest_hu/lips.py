"""Generate continuous Hungarian mouth edits in overlapping context windows."""

import argparse
import subprocess
from pathlib import Path

from app.engine import Engine
from app.main import RenderRequest


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


def main():
    args = argparse.Namespace(
        original=Path("/work2/scenes/london-e5-v18/original.mp4"),
        audio=Path("/out/revised/hungarian.wav"),
        folder=Path("/out/revised"),
    )
    args.folder.mkdir(exist_ok=True, parents=True)
    engine = Engine()
    for i, start in enumerate(range(0, 1218, 250)):
        end = min(start + 250, 1218)
        left, right = max(0, start - 25), min(1218, end + 25)
        if (args.folder / f"edit{i}.speech.npz").exists():
            continue
        video = args.folder / f"src{i}.mp4"
        sound = args.folder / f"snd{i}.wav"
        output = args.folder / f"edit{i}.mp4"
        ffmpeg(
            "-i",
            args.original,
            "-an",
            "-vf",
            f"fps=25,trim=start_frame={left}:end_frame={right},setpts=PTS-STARTPTS",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-qp",
            "0",
            video,
        )
        ffmpeg(
            "-ss",
            str(left / 25),
            "-i",
            args.audio,
            "-t",
            str((right - left) / 25),
            "-ac",
            "1",
            "-ar",
            "24000",
            sound,
        )
        result = engine.render(
            RenderRequest(
                video_path=str(video),
                audio_path=str(sound),
                output_path=str(output),
                face_track_source=str(args.original),
                face_track_offset_frames=left,
                output_start_frame=start - left,
                output_end_frame=end - left,
                export_speech_patch=True,
            )
        )
        print(result["speech_patch"], flush=True)


if __name__ == "__main__":
    main()
