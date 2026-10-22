"""Measure a FlashHead render service's real-time ratio on real speech.

    python renderer_rate.py --url http://127.0.0.1:8195 --image /path/under/jobs.png \
        --audio speech16k.wav --chunks 12 [--lookahead] [--video out.mp4]

Reports the service's own render time (X-Seconds), the client round trip, and
r = seconds of video per wall second (>= 1 sustains live playback with no head start).
--video writes the frames with their audio for watching (needs cv2 + ffmpeg)."""
import argparse, base64, json, statistics, subprocess, tempfile, time, wave
from pathlib import Path
import numpy as np
import urllib.request


def post(url, body, timeout=120):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(), response.headers   # case-insensitive (uvicorn lowercases names)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True); p.add_argument("--image", required=True); p.add_argument("--audio", required=True)
    p.add_argument("--chunks", type=int, default=12); p.add_argument("--lookahead", action="store_true"); p.add_argument("--video")
    a = p.parse_args()
    with wave.open(a.audio) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000), "mono PCM16 16 kHz"
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    raw, _ = post(f"{a.url}/sessions", {"image_path": a.image, "seed": 42})
    info = json.loads(raw)
    step, ahead_len = info["samples_per_chunk"], info.get("lookahead_samples", 0)
    frames, server, client = [], [], []
    for index in range(a.chunks):
        chunk = pcm[index * step:(index + 1) * step]
        body = {"pcm_b64": base64.b64encode(chunk.tobytes()).decode(), "reset": index == 0}
        if a.lookahead and ahead_len:
            body["lookahead_b64"] = base64.b64encode(pcm[(index + 1) * step:(index + 1) * step + ahead_len].tobytes()).decode()
        started = time.monotonic()
        data, headers = post(f"{a.url}/sessions/{info['session_id']}/render", body)
        client.append(time.monotonic() - started)
        server.append(float(headers["X-Seconds"]))
        count, h, w = (int(headers[k]) for k in ("X-Frames", "X-Height", "X-Width"))
        frames.append(np.frombuffer(data, np.uint8).reshape(count, h, w, 3))
    urllib.request.urlopen(urllib.request.Request(f"{a.url}/sessions/{info['session_id']}", method="DELETE"))
    steady = slice(2, None)  # first chunks include allocator/compile tails
    seconds = info["seconds_per_chunk"]
    report = {"world_size": info.get("world_size", 1), "lookahead_samples": ahead_len if a.lookahead else 0,
              "chunks": a.chunks, "seconds_per_chunk": seconds,
              "server_median_s": round(statistics.median(server[steady]), 3), "client_median_s": round(statistics.median(client[steady]), 3),
              "overhead_median_ms": round(1000 * statistics.median(c - s for c, s in zip(client[steady], server[steady])), 1),
              "ratio_server": round(seconds / statistics.median(server[steady]), 3), "ratio_client": round(seconds / statistics.median(client[steady]), 3),
              "server_s": [round(v, 3) for v in server], "client_s": [round(v, 3) for v in client]}
    print(json.dumps(report, indent=2))
    if a.video:
        import cv2
        video = np.concatenate(frames)
        with tempfile.TemporaryDirectory() as tmp:
            silent = Path(tmp) / "v.mp4"; sound = Path(tmp) / "a.wav"
            writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 25, (video.shape[2], video.shape[1]))
            for frame in video:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            with wave.open(str(sound), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed")); w.writeframes(pcm[:len(video) * 640].tobytes())
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(sound), "-c:v", "libx264", "-crf", "16",
                            "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", a.video], check=True)


if __name__ == "__main__":
    main()
