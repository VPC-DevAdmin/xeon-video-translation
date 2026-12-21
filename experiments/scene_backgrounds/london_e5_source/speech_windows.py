"""Reproduce the three London review windows inside an isolated TBDub image."""

import argparse
import subprocess
from pathlib import Path

from app.engine import Engine
from app.main import RenderRequest


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", *args], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    engine = Engine()
    for i in range(3):
        left = 437 + 250 * i - 25
        video = args.folder / f"src{i}.mp4"
        sound = args.folder / f"snd{i}.wav"
        output = args.folder / f"edit{i}.mp4"
        ffmpeg(
            "-i",
            args.original,
            "-an",
            "-vf",
            f"fps=25,trim=start_frame={left}:end_frame={left + 300},setpts=PTS-STARTPTS",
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
            "12",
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
                output_start_frame=25,
                output_end_frame=275,
                export_speech_patch=True,
            )
        )
        print(result["speech_patch"], flush=True)


if __name__ == "__main__":
    main()
