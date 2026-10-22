"""Browser-side A/V playout over a benchmark run (raw.json from assistant-e2e.cjs).

    python playout_skew.py <run dir>... [--every 6]

Per 1 s getStats sample: the audio and video jitter-buffer delay added since the previous
sample (ms per emitted frame) and Chrome's estimatedPlayoutTimestamp audio minus video
(negative: the sound is played before the matching picture). Summarizes how far and how
long the two drifted apart."""
import argparse, json
from pathlib import Path


def series(raw):
    rows, prev = [], None
    start = raw["samples"][0]["at"] if raw.get("samples") else 0
    for sample in raw.get("samples", []):
        stats = sample["stats"]
        items = stats.values() if isinstance(stats, dict) else stats
        tracks = {x["kind"]: x for x in items if x.get("type") == "inbound-rtp" and x.get("kind") in ("audio", "video")}
        if len(tracks) < 2:
            continue
        a, v = tracks["audio"], tracks["video"]
        cur = (sample["at"], a.get("jitterBufferDelay", 0), a.get("jitterBufferEmittedCount", 0),
               v.get("jitterBufferDelay", 0), v.get("jitterBufferEmittedCount", 0),
               a.get("estimatedPlayoutTimestamp"), v.get("estimatedPlayoutTimestamp"))
        if prev:
            rows.append({"t": round((cur[0] - start) / 1000),
                         "audio_jb": round((cur[1] - prev[1]) / max(1, cur[2] - prev[2]) * 1000),
                         "video_jb": round((cur[3] - prev[3]) / max(1, cur[4] - prev[4]) * 1000),
                         "skew": (cur[5] - cur[6]) if cur[5] and cur[6] else None})
        prev = cur
    return rows


def main():
    p = argparse.ArgumentParser(); p.add_argument("runs", nargs="+"); p.add_argument("--every", type=int, default=6); a = p.parse_args()
    for run in a.runs:
        rows = series(json.loads((Path(run) / "raw.json").read_text()))
        skews = [abs(r["skew"]) for r in rows if r["skew"] is not None]
        over = sum(s > 45 for s in skews)
        print(json.dumps({"run": run, "max_abs_skew_ms": max(skews, default=None), "seconds_over_45ms": over,
                          "samples": [(r["t"], r["audio_jb"], r["video_jb"], r["skew"]) for r in rows[::a.every]]}))


if __name__ == "__main__":
    main()
