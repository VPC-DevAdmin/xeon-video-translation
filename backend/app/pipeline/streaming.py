"""Streaming translation: translate a clip per speech span and publish each
finished piece while the rest renders.

The whole-clip pipeline runs transcribe, translate, TTS and lipsync as stages
over the entire video, so nothing is watchable until the last window has
rendered. This module keeps the shared audio and transcribe stages and then
works per *speech span* (transcript segments merged across pauses shorter than
`gap`, padded by `pad`):

  for each span in time order
      synthesize the span's translated speech (per-segment TTS with its slot
      fitting and whisper verification), aligned to the span's own clock
      render only the span's frames, in windows, with the shared face track
      publish each rendered window and each passthrough gap as an HLS segment

Frames outside speech spans are copied from the source untouched, and inside a
span LatentSync changes only the face region, so the output is the original
video with mouth patches on speaking frames. The playlist is an EVENT playlist
the browser can follow while it grows; `lipsynced.mp4` and `translated_audio.wav`
are assembled at the end so the usual mux stage produces the final file.

Head start, as in the video assistant: with media produced at `rate` seconds per
wall second and `remaining` seconds still to come, playback from the start cannot
stall once `ready >= (1/rate - 1) * remaining + margin`. Every `stream_segment`
event carries the numbers so the player can decide when to start.
"""

from __future__ import annotations

import json
import copy
import logging
import math
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..config import settings
from . import lipsync, tts, translate
from .windowed import encode, run_ffmpeg, duration
from ..checkpoints import digest

log = logging.getLogger(__name__)
FPS = 25


@dataclass
class Span:
    index: int
    start: float                # seconds, on the 25 fps grid
    end: float
    segments: list[int]         # transcript / translation segment indices inside it
    speaker: str | None = None  # speakers.py id; spans never cross a speaker change

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class Piece:
    index: int
    start: float
    end: float
    kind: str                   # "gap" (passthrough) or "speech" (rendered)
    path: Path
    audio: Path | None = None
    render_seconds: float = 0.0


def speech_spans(segments: list[dict], total_seconds: float, gap: float = 0.6, pad: float = 0.25) -> list[Span]:
    """Merge transcript segments separated by less than `gap` seconds into spans,
    pad them, snap to the frame grid and clamp to the clip. Segments of
    different speakers never share a span: each span is rendered on its
    speaker's face, and where two speakers' padded spans meet they are cut at
    the frame midway between the two segments."""
    spans: list[Span] = []
    for i, seg in enumerate(segments):
        start, end = float(seg["start"]), float(seg["end"])
        if end <= start:
            continue
        who = seg.get("speaker")
        if spans and start - spans[-1].end <= gap and spans[-1].speaker == who:
            spans[-1].end = end
            spans[-1].segments.append(i)
        else:
            spans.append(Span(len(spans), start, end, [i], who))
    out: list[Span] = []
    for span in spans:
        start = max(0.0, span.start - pad)
        end = min(total_seconds, span.end + pad)
        if out and start <= out[-1].end:
            if out[-1].speaker == span.speaker:
                out[-1].end = max(out[-1].end, math.ceil(end * FPS) / FPS)
                out[-1].segments += span.segments
                continue
            # Different speaker: cut at the frame midway between the two segments.
            previous_speech_end = max(float(segments[i]["end"]) for i in out[-1].segments)
            cut = round(((previous_speech_end + span.start) / 2) * FPS) / FPS
            out[-1].end = min(out[-1].end, cut)
            start = cut
        out.append(Span(len(out), math.floor(start * FPS) / FPS if not out or start > out[-1].end else start,
                        math.ceil(end * FPS) / FPS, list(span.segments), span.speaker))
    return [s for s in out if s.end > s.start]


def head_start_ready(ready: float, remaining: float, rate: float, margin: float = 2.0) -> bool:
    """Playback from the start cannot stall when enough media is ready for the
    production rate to keep ahead of real time for the rest of the clip."""
    if remaining <= 0:
        return True
    if rate >= 1.0:
        return ready >= margin
    if rate <= 0:
        return False
    # The rest takes remaining/rate seconds to make and remaining seconds to play;
    # the difference has to be in hand before playback starts.
    return ready >= remaining * (1.0 / rate - 1.0) + margin


def render_windows(span: Span, window: float, overlap: float, backend: str):
    """Join a short final clip to preserve TBDub motion and crop continuity.

    TBDub carries motion every 72 frames (2.88 s). Include the context
    margins when checking its 450-frame request limit.
    """
    if not math.isfinite(window) or window <= 0 or not math.isfinite(overlap) or overlap < 0:
        raise ValueError("Render window must be positive and context nonnegative")
    pad = round(overlap * FPS) / FPS
    tail_limit = 72 / FPS if backend == "tbdub" else 1.
    cores = []
    t = span.start
    while t < span.end - 1e-6:
        core_end = min(span.end, t + window)
        short_tail = 0 < span.end - core_end < tail_limit
        joined_left = max(span.start, t - pad)
        within_limit = backend != "tbdub" or round((span.end - joined_left) * FPS) <= 450
        if short_tail and within_limit:
            core_end = span.end
        cores.append((t, core_end))
        t = core_end
    return [(s, e, max(span.start, s-pad), min(span.end, e+pad)) for s, e in cores]


def join_cover(levels, frames: int) -> list[float]:
    """How poorly each frame of the new speech would hide a join: 0 well, about 1 badly.

    Two renders of the same moment never match exactly, so a join shows least where the
    mouth is moving a little: a brief dip between words, or the edge of a pause. Loud
    speech is poor (wide open mouths that differ), and so is the inside of a held pause:
    the face is still, each render holds the resting mouth its own way, and nothing
    covers the change. Both are scored from the speech alone, relative to its own level.
    """
    levels = [float(v) for v in levels[:frames]] + [0.0] * max(0, frames - len(levels))
    spoken = sorted(v for v in levels if v > 0)
    median = spoken[len(spoken) // 2] if spoken else 0.0
    silent = [0]
    for v in levels:
        silent.append(silent[-1] + (v <= .1 * median))
    cover = []
    for f, v in enumerate(levels):
        a, b = max(0, f - 10), min(frames, f + 11)
        still = (silent[b] - silent[a]) / (b - a)        # share of the surrounding 0.8 s that is silent
        cover.append((min(1.0, v / median) if median else 0.0) + 2 * max(0.0, still - .5))
    return cover


def pause_cuts(levels, frames: int, workers: int, limit: int, pad: int, settle: int, blend: int, shortest: int = 50,
               lead: int | None = None, search: int = 0):
    """Where to join a span's render windows so the joins are hidden by the speech.

    At a join the skin fades from one window's render to the next over `blend` frames
    and the mouth changes over part-way through. `levels` is the speech level per
    frame; each frame is scored by `join_cover`. With `search` above `blend` the
    renderer chooses the change-over frame itself, anywhere in the `search` frames
    after the join, so a join is scored by the best frame it could use. A window may
    take in at most `limit` frames with its context (`lead` before, default `pad`;
    the longer of `pad` and `search` after; `settle` after the last). Returns the
    frame of each join for the fewest windows whose joins are all well hidden, else
    for the layout with the fewest poorly hidden joins; None when the span fits no layout.
    """
    cover = join_cover(levels, frames)
    reach_ahead, after = max(blend, search), max(pad, search)
    def cost(cut):
        centres = range(cut + blend // 2, max(cut + blend // 2, cut + reach_ahead - blend // 2) + 1)
        return min((sum(cover[c - 1:c + 2]) / len(cover[c - 1:c + 2]) for c in centres if 0 < c < frames), default=1.0)
    def fits(start, end):
        return (end - start >= shortest or (start == 0 and end == frames)) and \
            end - start + ((pad if lead is None else lead) if start else 0) + (after if end < frames else settle) <= limit
    best = None
    for count in range(1, workers + 1):
        # reach[k][end]: (poorly hidden joins, sum of join scores, joins) over layouts of k windows ending at `end`.
        reach = [{0: (0, 0.0, ())}]
        for k in range(1, count + 1):
            row = {}
            for start, (worst, total, cuts) in reach[-1].items():
                for end in ([frames] if k == count else range(start + shortest, min(frames - shortest, start + limit) + 1)):
                    if end <= start or not fits(start, end):
                        continue
                    joined = cost(end) if end < frames else 0.0
                    value = (worst + (joined > .25), total + joined, cuts + ((end,) if end < frames else ()))
                    if end not in row or value[:2] < row[end][:2]:
                        row[end] = value
            reach.append(row)
        found = reach[-1].get(frames)
        if found is None:
            continue
        if best is None or found[:2] < best[:2]:
            best = found
        if found[0] == 0:
            break
    return None if best is None else list(best[2])


def speech_levels(audio: Path) -> list[float]:
    """Root-mean-square level of each 25 fps frame of a sound file."""
    import array
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", "24000", "-f", "s16le", "-"],
                         capture_output=True, timeout=120, check=True).stdout
    samples = array.array("h"); samples.frombytes(raw[:len(raw) // 2 * 2])
    step = 24000 // FPS
    return [math.sqrt(sum(v * v for v in samples[i:i + step]) / step) for i in range(0, len(samples) - step + 1, step)]


class Playlist:
    """An HLS EVENT playlist that grows one segment at a time (atomic rewrite)."""

    def __init__(self, directory: Path, name: str = "stream"):
        self.directory = directory
        self.name = name
        self.entries: list[tuple[str, float]] = []
        self.target = 1

    def segment_name(self, index: int) -> str:
        return f"{self.name}-{index:05d}.ts"

    def add(self, filename: str, seconds: float, ended: bool = False) -> None:
        self.entries.append((filename, seconds))
        self.target = max(self.target, int(math.ceil(seconds)))
        self.write(ended)

    def write(self, ended: bool = False) -> None:
        lines = ["#EXTM3U", "#EXT-X-VERSION:3", f"#EXT-X-TARGETDURATION:{self.target}",
                 "#EXT-X-MEDIA-SEQUENCE:0", "#EXT-X-PLAYLIST-TYPE:EVENT"]
        for filename, seconds in self.entries:
            lines += [f"#EXTINF:{seconds:.3f},", filename]
        if ended:
            lines.append("#EXT-X-ENDLIST")
        path = self.directory / f"{self.name}.m3u8"
        tmp = path.with_suffix(".m3u8.tmp")
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(path)


def _ts_segment(video: Path, audio: Path | None, start: float, out: Path) -> None:
    """Mux a piece into an MPEG-TS segment whose timestamps continue the stream."""
    args = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video)]
    if audio is not None:
        args += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]
    else:
        args += ["-an"]
    args += ["-c:v", "copy", "-output_ts_offset", f"{start:.3f}", "-f", "mpegts", str(out)]
    result = subprocess.run(args, capture_output=True, timeout=600)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1500:])


def _cut_frames(video: Path, left: float, right: float, video_seconds: float, out: Path, *, lossless=False) -> None:
    """The source frames in [left, right) on the 25 fps grid (clone-padded past EOF)."""
    span = right - left
    seek = min(left, max(0.0, video_seconds - 0.08))
    encode(["-ss", seek, "-i", video, "-an", "-vf",
            f"fps={FPS},tpad=stop_mode=clone:stop_duration={span},trim=end_frame={round(span * FPS)},setpts=PTS-STARTPTS",
            "-r", FPS, "-fps_mode", "cfr",
            # Same time base as the renderer's pieces: the final stream-copy join
            # misreads timestamps when pieces disagree (a 30 s clip became 211 s).
            "-video_track_timescale", "90000"], out, lossless=lossless)


def _cut_audio(audio: Path, left: float, span: float, out: Path, rate: int = 24000) -> None:
    """`span` seconds of `audio` from `left`, padded with silence past its end."""
    if left >= duration(audio):
        run_ffmpeg(["-f", "lavfi", "-i", f"anullsrc=r={rate}:cl=mono", "-t", span, out])
        return
    run_ffmpeg(["-ss", left, "-i", audio, "-af", f"apad=whole_dur={span},atrim=end={span},asetpts=PTS-STARTPTS",
                "-ar", rate, "-ac", "1", out])


def _shift(segment: dict, offset: float) -> dict:
    """A segment dict (translation or transcript) moved earlier by `offset`."""
    out = dict(segment)
    out["start"] = round(float(segment["start"]) - offset, 3)
    out["end"] = round(float(segment["end"]) - offset, 3)
    if "words" in segment and segment["words"]:
        out["words"] = [{**w, "start": round(float(w["start"]) - offset, 3), "end": round(float(w["end"]) - offset, 3)}
                        for w in segment["words"]]
    return out


def _fingerprint(value: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _cached_output(path: Path, fingerprint: str) -> dict | None:
    try:
        record = json.loads(path.with_suffix(".cache.json").read_text())
        if record["fingerprint"] == fingerprint and path.is_file() and record["sha256"] == digest(path):
            return record.get("data", {})
    except (OSError, ValueError, KeyError):
        pass
    return None


def _record_output(path: Path, fingerprint: str, data: dict) -> None:
    sidecar = path.with_suffix(".cache.json")
    temporary = sidecar.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"fingerprint": fingerprint, "sha256": digest(path), "data": data}))
    temporary.replace(sidecar)


def span_speech_options(span, translation, options):
    """Listening feedback invalidates only the utterances it identifies."""
    from ..options import speech_review
    local = dict(options or {})
    local.pop('speech_reviews', None)
    reviews = [speech_review(options, translation['segments'][i]['text'],
                            translation['segments'][i]['start']) for i in span.segments]
    reviews = [r for r in reviews if r]
    if reviews:
        local['speech_reviews'] = reviews
    return local


def reviewed_timings(out, segments):
    try:
        record = json.loads(out.with_suffix('.cache.json').read_text())
        timings = record['data']['timings']
        if (record['sha256'] != digest(out)
            or [r['text'] for r in timings] != [s['text'] for s in segments]
            or any(abs(r['start'] - s['start']) > .002 for r, s in zip(timings, segments))):
            raise ValueError('Reviewed speech content or checksum changed')
        return timings
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError('Reviewed speech cannot be reused; retry from TTS explicitly') from exc


def protect_unreviewed_lines(before, after, span, options):
    """A mixed span must keep every unreviewed fitted waveform and placement."""
    from ..options import speech_review
    if len(before) != len(after):
        raise RuntimeError('Listening retake changed the number of approved utterances')
    for old, new in zip(before, after):
        if speech_review(options, old['text'], span.start + old['start']):
            continue
        if (not old.get('final_audio_sha256')
            or any(old.get(k) != new.get(k) for k in
                   ('text', 'final_audio_sha256', 'placed_start', 'speech_seconds'))):
            raise RuntimeError('Listening retake changed an unreviewed utterance; review the entire speech span explicitly')


def synthesize_span(span: Span, translation: dict, transcript: dict, reference_audio: Path, out: Path,
                    backend: str | None, options: dict | None, reference_hash: str | None = None,
                    reuse_reviewed_speech: bool = False) -> Path:
    """The span's translated speech on the span's clock (silence before the first
    word, segments at their original onsets, slot fitting), padded to the span."""
    segments = [_shift(translation["segments"][i], span.start) for i in span.segments]
    options = span_speech_options(span, translation, options)
    raw = out.with_name(out.stem + "-raw.wav")
    approved = reviewed_timings(out, segments) if reuse_reviewed_speech else None
    if reuse_reviewed_speech and not options.get('speech_reviews'):
        # A render-only revision explicitly keeps the completed parent's speech.
        # Timing annotations added after synthesis must not trigger a new voice.
        timings = approved
        raw.with_suffix(".timing.json").write_text(json.dumps(timings))
        _apply_spoken_timings(span, translation, timings)
        return out
    sub = {"target_language": translation["target_language"], "source_language": translation.get("source_language"),
           "backend": translation.get("backend"), "text": " ".join(s["text"] for s in segments), "segments": segments}
    speech_settings = {k: v for k, v in settings.model_dump().items() if k.startswith("tts_") or k in {"model_revision", "whisper_model", "whisper_compute_type"}}
    if options.get('translation_profile') != 'quality':
        speech_settings.pop('tts_automatic_quality_enabled',None)
    # Only the short retained-phrase policy changed. Keep reviewed speech for
    # other spans byte-for-byte; a wording edit already changes `translation`.
    natural_short_phrase = (backend == "moss" and (options or {}).get("translation_profile") == "quality"
                            and (options or {}).get("match_timing", True)
                            and any(tts._moss_duration_target(s, s["text"], True) is None for s in segments))
    fingerprint = _fingerprint({"policy": "translation-speech-automatic-quality-v6" if backend == "moss" and settings.tts_speech_qc_enabled and settings.tts_automatic_quality_enabled and options.get('translation_profile') == 'quality' else "translation-speech-bank-activity-v5" if backend == "moss" and settings.tts_speech_qc_enabled and settings.tts_activity_timing_enabled else "translation-speech-bank-v4" if backend == "moss" and settings.tts_speech_qc_enabled else "translation-speech-oct8-v12" if natural_short_phrase else "translation-speech-oct8-v11", "translation": sub,
        "reference": reference_hash or digest(reference_audio), "transcript": transcript,
        "backend": backend, "options": options, "settings": speech_settings, "span_seconds": span.seconds,
        "tail": settings.stream_tail_overlap_seconds, "source_offset_seconds": span.start})
    cached = _cached_output(out, fingerprint)
    if cached is not None:
        if "timings" in cached:
            raw.with_suffix(".timing.json").write_text(json.dumps(cached["timings"]))
            _apply_spoken_timings(span, translation, cached["timings"])
        return out
    # A span's last line may run into the next span's first moments when nothing
    # else fits (tts.py); that tail is kept in the span audio and mixed under the
    # next span by assemble_audio.
    tail = float(settings.stream_tail_overlap_seconds)
    options = {**(options or {}), "tail_overlap_seconds": tail, "source_offset_seconds": span.start}
    # The full, unshifted transcript keeps the voice reference selection on the real clip.
    tts.synthesize(translation=sub, reference_audio=reference_audio, output_path=raw,
                   first_speech_seconds=segments[0]["start"], source_duration_seconds=span.seconds,
                   transcript_segments=transcript.get("segments") or None, backend=backend, options=options)
    if approved is not None:
        protect_unreviewed_lines(approved, json.loads(raw.with_suffix('.timing.json').read_text()), span, options)
    _cut_audio(raw, 0.0, span.seconds + tail if duration(raw) > span.seconds + 1/24000 else span.seconds, out)
    raw.unlink(missing_ok=True)
    timings = json.loads(raw.with_suffix(".timing.json").read_text()) if raw.with_suffix(".timing.json").exists() else []
    _apply_spoken_timings(span, translation, timings)
    _record_output(out, fingerprint, {"timings": timings})
    return out


def _apply_spoken_timings(span, translation, timings):
    for index, row in zip(span.segments, timings):
        if "text" not in row or "placed_start" not in row or "speech_seconds" not in row:
            continue
        segment = translation["segments"][index]
        if segment["text"] != row["text"]:
            segment.setdefault("original_text", segment["text"])
            segment["text"] = row["text"]
        segment["spoken_start"] = round(span.start + row["placed_start"], 3)
        segment["spoken_end"] = round(segment["spoken_start"] + row["speech_seconds"], 3)


def assemble_audio(placed: list[tuple[float, Path]], total_seconds: float, out: Path, rate: int = 24000) -> dict:
    """translated_audio.wav: every span's speech at its offset over silence."""
    import numpy as np
    import soundfile as sf

    timeline = np.zeros(int(round(total_seconds * rate)), dtype=np.float32)
    for start, path in placed:
        if not path.exists():
            raise FileNotFoundError(f"Missing translated speech span: {path.name}")
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != rate:
            tmp = path.with_suffix(".24k.wav")
            run_ffmpeg(["-i", path, "-ar", rate, "-ac", "1", tmp])
            data, _ = sf.read(str(tmp), dtype="float32", always_2d=False)
            tmp.unlink(missing_ok=True)
        offset = int(round(start * rate))
        end = min(len(timeline), offset + len(data))
        if end > offset:
            timeline[offset:end] += data[: end - offset]
    peak = float(np.max(np.abs(timeline))) if timeline.size else 0.0
    sf.write(str(out), timeline, rate, subtype="FLOAT")
    tts._loudnorm(out)
    final, final_rate = sf.read(str(out), dtype="float32")
    if not np.isfinite(final).all():
        raise RuntimeError("Non-finite translated audio after peak control")
    return {"pre_normalization_peak": peak, "overlap_peak_control": True,
            "post_normalization_peak": float(np.abs(final).max()) if final.size else 0.0,
            "full_scale_samples": int((np.abs(final) >= 0.99999).sum()), "sample_rate": final_rate}


class StreamJob:
    """Per-span translate, render and publish for one job. Synchronous: the
    orchestrator runs it in a worker thread and relays `emit` to the event log."""

    def __init__(self, job_dir: Path, input_path: Path, translation: dict, transcript: dict, *,
                 backend: str, steps: int | None, tts_backend: str | None, options: dict | None,
                 emit: Callable[[str, dict], None], cancel: threading.Event | None = None,
                 window_seconds: float | None = None, quality_overrides: dict | None = None,
                 reuse_reviewed_speech: bool = False):
        self.dir = job_dir
        self.input = input_path
        self.translation = copy.deepcopy(translation)
        self.transcript = transcript
        self.backend = backend
        self.steps = steps
        self.tts_backend = tts_backend
        self.reuse_reviewed_speech = reuse_reviewed_speech
        self.options = options or {}
        self.quality_overrides = quality_overrides or {}
        self.audit_windows: list[dict] = []
        self.gaps_ahead: dict = {}
        self.quiet_joins: set = set()   # (span, window): the join before this window falls in a pause
        self.emit = emit
        self.cancel = cancel
        self.window = float(window_seconds or settings.stream_window_seconds)
        if backend == "tbdub":
            self.window = min(self.window, 14.0)  # bounded VAE memory, plus context and a short tail
        self.overlap = float(settings.window_overlap_seconds)
        self.root = job_dir / "stream-pieces"
        self.root.mkdir(exist_ok=True)
        from .speakers import face_map

        self.faces = face_map(transcript)      # speaker -> face identity on screen
        self.playlist = Playlist(job_dir)
        self.pieces: list[Piece] = []
        self.total = duration(input_path)
        self.input_hash = digest(input_path)
        self.started = time.perf_counter()
        self.rendered_media = 0.0
        self.render_wall = 0.0
        self.render_elapsed = 0.0
        self.timings: list[dict] = []
        self.pending_tail: dict | None = None
        self.hold_tail = False
        self.last_window_roi = None
        self.face_tails: list[dict] = []

    # ---------------------------------------------------------------- helpers
    def _check_cancel(self) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise RuntimeError("streaming translation cancelled")

    def ready_seconds(self) -> float:
        return self.pieces[-1].end if self.pieces else 0.0

    def rate(self) -> float:
        """Media seconds produced per wall second so far (gaps are free, speech costs render time)."""
        elapsed = time.perf_counter() - self.started
        return self.ready_seconds() / elapsed if elapsed > 0 else 0.0

    def _publish(self, piece: Piece) -> None:
        segment = self.root.parent / self.playlist.segment_name(piece.index)
        _ts_segment(piece.path, piece.audio, piece.start, segment)
        self.pieces.append(piece)
        self.playlist.add(segment.name, piece.end - piece.start)
        remaining = self.total - self.ready_seconds()
        rate = self.rate()
        self.emit("stream_segment", {
            "index": piece.index, "kind": piece.kind, "start": round(piece.start, 3), "end": round(piece.end, 3),
            "ready_seconds": round(self.ready_seconds(), 3), "total_seconds": round(self.total, 3),
            "rate": round(rate, 3), "render_seconds": round(piece.render_seconds, 2),
            "elapsed_seconds": round(time.perf_counter() - self.started, 2),
            "can_play": head_start_ready(self.ready_seconds(), remaining, rate),
            "playlist": self.playlist.directory.joinpath(f"{self.playlist.name}.m3u8").name,
        })

    def _layer_tail(self, path: Path, start: float, end: float, primary_roi=None) -> dict | None:
        tail = self.pending_tail
        if tail is None:
            return None
        lo, hi = max(start, tail['start']), min(end, tail['end'])
        frames = round((hi-lo)*FPS)
        if frames <= 0:
            return None
        from ._lipsync.tbdub_client import apply_face_tail
        output = path.with_name(path.stem+'-settled.mp4')
        report = apply_face_tail(path, Path(tail['path']), output, tail['roi'],
            round((lo-start)*FPS), round((lo-tail['start'])*FPS), frames, primary_roi,
            **({'fade': False} if tail.get('hold') else {}))
        output.replace(path)
        return report

    def _continuation_tail(self, span: Span, window: int, end: float):
        trail = self.root / f'rendered-{span.index:03d}-{window:03d}.trail.mp4'
        roi = getattr(self, 'last_window_roi', None)
        if roi is None or not trail.is_file() or abs(duration(trail)-(end-span.end)) > .5/FPS:
            return None
        path = self.root / f'tail-{span.index:03d}.mp4'
        shutil.copyfile(trail, path)
        if trail.with_suffix('.discs.json').is_file():  # where the mouth is, so the fade leaves it whole
            shutil.copyfile(trail.with_suffix('.discs.json'), path.with_suffix('.discs.json'))
        else:
            path.with_suffix('.discs.json').unlink(missing_ok=True)
        tail = {'path':str(path),'start':span.end,'end':end,'roi':roi,'sha256':digest(path)}
        return {'tail':tail,'entry':{**tail,'speaker':span.speaker,'render_seconds':0.0,
            'reused':False,'source':'continuation of the last render window'}}

    def _blend_seam(self, part: Path, span_index: int, window: int, previous_roi) -> dict | None:
        """Cross-fade the start of a window from the previous window's own continuation.

        Windows of one speaker are rendered separately and differ slightly in skin and
        beard texture; without this the picture switches in a single frame where they join.
        """
        trail = self.root / f'rendered-{span_index:03d}-{window-1:03d}.trail.mp4'
        if window == 0 or previous_roi is None or not trail.is_file():
            return None
        frames = min(round(duration(trail)*FPS), round(duration(part)*FPS))
        if frames <= 0:
            return None
        from ._lipsync.tbdub_client import apply_face_tail
        output = part.with_name(part.stem+'-blended.mp4')
        # A trail longer than the fade lets the renderer put the change-over where the two renders agree best.
        report = apply_face_tail(part, trail, output, previous_roi, 0, 0, frames, None,
            blend_mouth=(span_index, window) in self.quiet_joins,
            blend_frames=settings.tbdub_seam_blend_frames if frames > settings.tbdub_seam_blend_frames > 0 else None)
        output.replace(part)
        return report

    def _settle_tail(self, span: Span, audio: Path, left: float, end: float) -> None:
        self._commit_settle_tail(self._prepare_settle_tail(span,audio,left,end))

    def _commit_settle_tail(self, result):
        if result is None:
            self.pending_tail = None
            return
        if getattr(self, 'hold_tail', False):  # the video ends on these frames: no fade back
            result['tail']['hold'] = result['entry']['hold'] = True
        self.pending_tail = result['tail']
        self.face_tails.append(result['entry'])
        self.render_wall += result['entry']['render_seconds']

    def _prepare_settle_tail(self, span: Span, audio: Path, left: float, end: float):
        """Render only the outgoing face's silent settling frames. Keep its speech
        core unchanged. Do not replace the incoming tail until ordered cores
        have consumed it; this preparation can run on another GPU concurrently."""
        if end <= span.end:
            return None
        path = self.root / f'tail-{span.index:03d}.mp4'
        fingerprint = _fingerprint({'policy':'tbdub-face-settle-v1','input':self.input_hash,
            'speech':digest(audio),'left':left,'start':span.end,'end':end,
            'face':self.faces.get(span.speaker),'seed':self.quality_overrides.get('seed',42),
            'renderer_revision':settings.tbdub_revision})
        record = _cached_output(path,fingerprint)
        reused = record is not None
        if record is None:
            source = path.with_name(path.stem+'-source.mp4')
            sound = path.with_suffix('.wav')
            _cut_frames(self.input,left,end,self.total,source,lossless=True)
            _cut_audio(audio,left-span.start,end-left,sound)
            started = time.perf_counter()
            opts = {**self.quality_overrides,'face_track_source':str(self.input),
                'face_track_offset_frames':round(left*FPS),
                'face_track_identity':self.faces[span.speaker],
                'output_start_frame':round((span.end-left)*FPS),
                'output_end_frame':round((end-left)*FPS)}
            try:
                lipsync.run('tbdub',source,sound,path,quality_overrides=opts)
                report = json.loads(path.with_suffix('.quality.json').read_text())
                record = {'roi':report['roi'],'render_seconds':time.perf_counter()-started}
                _record_output(path,fingerprint,record)
            finally:
                source.unlink(missing_ok=True);sound.unlink(missing_ok=True)
        if abs(duration(path)-(end-span.end)) > .5/FPS:
            raise RuntimeError('Outgoing face tail has the wrong duration')
        tail = {'path':str(path),'start':span.end,'end':end,
            'roi':record['roi'],'sha256':digest(path)}
        return {'tail':tail,'entry':{**tail,'speaker':span.speaker,
            'render_seconds':0.0 if reused else record['render_seconds'],'reused':reused}}

    def _gap(self, index: int, start: float, end: float, original_audio: Path) -> None:
        """Frames with no speech pass through from the source, with the original sound."""
        if end - start < 1.0 / FPS:
            return
        clip = self.root / f"gap-{index:05d}.mp4"
        sound = self.root / f"gap-{index:05d}.wav"
        ahead = self.gaps_ahead.pop((start, end), None)
        try:
            early_clip, early_sound = ahead.result() if ahead is not None else (None, None)
        except Exception as exc:
            log.warning("gap %.2f-%.2f cut ahead failed: %s", start, end, str(exc)[-200:])
            early_clip = None
        if early_clip is not None:
            early_clip.replace(clip)
            early_sound.replace(sound)
        else:
            _cut_frames(self.input, start, end, self.total, clip)
            _cut_audio(original_audio, start, end - start, sound, rate=48000)
        self._layer_tail(clip,start,end)
        self._publish(Piece(index, start, end, "gap", clip, sound))

    def _window(self, span: Span, settle_end: float | None = None) -> float:
        """The window length for this span: the configured one, or one that renders
        the whole span at once, one window to a renderer, in the fewest model passes.

        The Teacher renders 77 frames in its first pass and 72 in each later one, and
        a window's time is set by its number of passes. Among layouts with the fewest
        passes, the one with the fewest windows has the fewest joins."""
        if self.backend != 'tbdub' or not settings.stream_window_fit_renderers:
            return self.window
        from ._lipsync.tbdub_client import worker_count
        workers = max(1, worker_count())
        frames = round(span.seconds * FPS)
        for passes in range(1, 7):
            # The Student renders 72 frames in every pass.
            limit = 72 * passes if settings.tbdub_variant == 'student' else 77 + 72 * (passes - 1)
            for count in range(1, workers + 1):
                window = math.ceil(frames / count) / FPS
                if window > self.window or (count > 1 and window < settings.stream_window_floor_seconds):
                    continue
                windows = render_windows(span, window, self.overlap, self.backend)
                if settle_end is not None and settle_end > span.end:
                    windows[-1] = (*windows[-1][:3], settle_end)
                if len(windows) <= workers and max(round((right - left) * FPS) for _, _, left, right in windows) <= limit:
                    return window
        return self.window

    def _pause_windows(self, span: Span, span_audio: Path, settle_end: float | None):
        """The span's windows with their joins moved into pauses in the new speech,
        in the same number of model passes as the evenly spaced layout."""
        from ._lipsync.tbdub_client import worker_count
        frames, pad = round(span.seconds * FPS), round(self.overlap * FPS)
        settle = max(0, round(((settle_end or span.end) - span.end) * FPS))
        even = render_windows(span, self._window(span, settle_end), self.overlap, self.backend)
        longest = max(round((right - left) * FPS) for _, _, left, right in even[:-1] + [(*even[-1][:3], max(even[-1][3], settle_end or 0))])
        student = settings.tbdub_variant == 'student'
        passes = -(-longest // 72) if student else 1 + max(0, -(-(longest - 77) // 72))
        limit = min(450, 72 * passes if student else 77 + 72 * (passes - 1))
        try:
            levels = speech_levels(span_audio)
            # Room for each window to start back in the speech before its pause.
            lead = max(pad, settings.stream_join_lead_frames)
            blend, search = settings.tbdub_seam_blend_frames, settings.tbdub_seam_search_frames
            cuts = pause_cuts(levels, frames, max(1, worker_count(), len(even)), limit, pad, settle, blend, lead=lead, search=search)
            if cuts is None:
                cuts = pause_cuts(levels, frames, max(1, worker_count(), len(even)), limit, pad, settle, blend, search=search)
        except Exception as exc:
            log.warning("span %d: joins not moved to pauses: %s", span.index, str(exc)[-200:])
            return None
        if cuts is None:
            return None
        edges = [0, *cuts, frames]
        spoken = sorted(v for v in levels[:frames] if v > 0)
        quiet = .1 * spoken[len(spoken) // 2] if spoken else 0.0
        after = max(pad, search)
        for i, cut in enumerate(cuts, start=1):
            if max(levels[cut:cut + max(blend, search)] or [0.0]) <= quiet:
                self.quiet_joins.add((span.index, i))
        windows = []
        for a, b in zip(edges, edges[1:]):
            s, e = span.start + a / FPS, (span.end if b == frames else span.start + b / FPS)
            # A window that starts inside a pause renders a closed mouth there, while the
            # window before it, coming out of speech, holds the mouth slightly open. Starting
            # back in the speech before the pause brings both to the pause the same way.
            before = pad
            if a:
                loud = next((f for f in range(a - 1, max(-1, a - 61), -1) if levels[f] > quiet), None)
                room = limit - (b - a) - (pad if b < frames else settle)
                before = max(pad, min(a, room, lead, pad if loud is None else a - loud + 12))
            windows.append((s, e, max(span.start, s - before / FPS), min(span.end, e + after / FPS)))
        return windows

    def _render_span(self, span: Span, span_audio: Path, next_index: int, settle_end: float | None = None) -> int:
        """Render the span in windows of `self.window` seconds with `self.overlap`
        context on both sides; publish each window's core as soon as it exists."""
        from .lipsync import prepare as prepare_window

        windows = render_windows(span, self._window(span, settle_end), self.overlap, self.backend)
        if self.backend == 'tbdub' and settings.stream_window_fit_renderers and settings.stream_join_at_pauses:
            windows = self._pause_windows(span, span_audio, settle_end) or windows
        if self.backend == 'tbdub' and settle_end is not None and settle_end > span.end:
            # Render the last window through the settling frames (its core still ends with the speech).
            s, e, left, _ = windows[-1]
            windows[-1] = (s, e, left, settle_end)

        def overrides(left: float) -> dict:
            merged: dict[str, Any] = {**self.quality_overrides, "preserve_texture": True, "face_track_source": str(self.input), "face_track_offset_frames": int(round(left * FPS))}
            if span.speaker in self.faces:
                merged["face_track_identity"] = self.faces[span.speaker]
            if self.backend == 'tbdub' and settings.tbdub_span_paste_mode:
                # Every window of the span composites the same way: decided on the
                # speaker's movement over the whole span, not over each window.
                merged["paste_decision_offset_frames"] = int(round(windows[0][2] * FPS))
                merged["paste_decision_frames"] = int(round((windows[-1][3] - windows[0][2]) * FPS))
            if self.steps is not None:
                merged["num_inference_steps"] = self.steps
            return merged

        def cut(i: int):
            s, e, left, right = windows[i]
            source = self.root / f"source-{span.index:03d}-{i:03d}.mp4"
            sound = self.root / f"audio-{span.index:03d}-{i:03d}.wav"
            _cut_frames(self.input, left, right, self.total, source, lossless=True)
            _cut_audio(span_audio, left - span.start, right - left, sound)
            return source, sound

        def cut_and_prepare(i: int):
            try:
                source, sound = cut(i)
                if self.backend == "latentsync":
                    prepare_window(self.backend, source, sound, quality_overrides=overrides(windows[i][2]))
            except Exception as exc:
                log.warning("span %d window %d prefetch failed: %s", span.index, i, str(exc)[-200:])

        def cache_overrides(left):
            value = overrides(left)
            # Tracking is content addressed. A revision copies the exact input
            # bytes to another job path; that path must not force another render.
            value["face_track_source"] = self.input_hash
            return value

        fingerprints = [_fingerprint({"policy": "translation-render-reviewed-v4", "input": self.input_hash,
            "profile": self.options.get("translation_profile", "fast"),
            "incoming_face_tail": {k:v for k,v in self.pending_tail.items() if k != "path"} if self.pending_tail and w[0] < self.pending_tail["end"] else None,
            "speech": digest(span_audio), "window": w, "overrides": cache_overrides(w[2]),
            "backend": self.backend, "revision": settings.model_revision,
            "service": settings.tbdub_service_url if self.backend == "tbdub" else settings.latentsync_service_url,
            "renderer_revision": settings.tbdub_revision if self.backend == "tbdub" else None}) for w in windows]
        parts = [self.root / f"part-{span.index:03d}-{i:03d}.mp4" for i in range(len(windows))]
        cached = [_cached_output(p, f) for p, f in zip(parts, fingerprints)]
        if self.backend == 'tbdub':
            span_started = time.perf_counter()
            from ..gpu_sets import JobPool as ThreadPoolExecutor
            from ._lipsync.tbdub_client import worker_count
            result = self._parallel_tbdub_windows(span, span_audio, next_index, windows,
                                                  parts, cached, fingerprints, cut, overrides)
            self._check_cancel()
            prepared_tail = None
            if settle_end is not None:
                # The settling frames are the last window's own continuation, so the
                # face does not change where speech ends; a separate render is the fallback.
                prepared_tail = (self._continuation_tail(span, len(windows)-1, settle_end)
                                 or self._prepare_settle_tail(span,span_audio,windows[-1][2],settle_end))
            self._commit_settle_tail(prepared_tail)
            self.render_elapsed += time.perf_counter()-span_started
            return result
        prefetch: dict[int, threading.Thread] = {}
        try:
            for i, (s, e, left, right) in enumerate(windows):
                self._check_cancel()
                source = self.root / f"source-{span.index:03d}-{i:03d}.mp4"
                sound = self.root / f"audio-{span.index:03d}-{i:03d}.wav"
                rendered = self.root / f"rendered-{span.index:03d}-{i:03d}.mp4"
                part = parts[i]
                render_seconds = 0.0
                audit = (cached[i] or {}).get("audit")
                if cached[i] is None:
                    thread = prefetch.pop(i, None)
                    if thread is not None:
                        thread.join()
                    # Always recut a non-prefetched window after a failed attempt:
                    # a stale input may use an older pixel policy or different audio.
                    if thread is None or not (source.exists() and sound.exists()):
                        cut(i)
                    if i + 1 < len(windows) and cached[i + 1] is None:
                        thread = threading.Thread(target=cut_and_prepare, args=(i + 1,), daemon=True,
                                                  name=f"stream-prefetch-{span.index}-{i + 1}")
                        thread.start()
                        prefetch[i + 1] = thread
                    started = time.perf_counter()
                    request_overrides = overrides(left)
                    first, last = round((s - left) * FPS), round((e - left) * FPS)
                    if self.backend in ("latentsync", "tbdub"):
                        request_overrides.update(output_start_frame=first, output_end_frame=last)
                    if self.backend == "tbdub" and i == 0:
                        request_overrides["fade_in_frames"] = settings.tbdub_fade_in_frames
                    from . import render_review
                    audit = render_review.render(lipsync.run, self.backend, source, sound, rendered,
                        request_overrides, quality=self.options.get("translation_profile") == "quality", retries=settings.tbdub_automatic_retakes)
                    render_seconds = time.perf_counter() - started
                    audit_path = rendered.with_suffix(".quality.json")
                    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
                    if self.backend in ("latentsync", "tbdub"):
                        run_ffmpeg(["-i", rendered, "-an", "-c:v", "copy", "-movflags", "+faststart", part])
                    else:
                        encode(["-i", rendered, "-an", "-vf", f"fps={FPS},trim=start_frame={first}:end_frame={last},setpts=PTS-STARTPTS",
                                "-r", FPS, "-fps_mode", "cfr"], part)
                    if abs(duration(part) - (e - s)) > 0.5 / FPS:
                        raise RuntimeError("Renderer did not export the requested core frames; update the renderer service before retrying")
                    tail_report = self._layer_tail(part,s,e,(audit or {}).get("roi"))
                    _record_output(part, fingerprints[i], {"audit": audit, "incoming_face_tail": tail_report})
                if audit is not None:
                    lo, hi = round((s - left) * FPS), round((e - left) * FPS)
                    count = sum(max(0, min(hi, b + 1) - max(lo, a)) for a, b in audit.get("fallback_ranges", []))
                    self.audit_windows.append({"start": s, "end": e,
                        "frames": hi - lo if audit.get("audit_available") else 0, "source_mouth_frames": count, "audit": audit})
                part_audio = self.root / f"part-{span.index:03d}-{i:03d}.wav"
                _cut_audio(span_audio, s - span.start, e - s, part_audio, rate=48000)
                self.rendered_media += e - s
                self.render_wall += render_seconds
                self.timings.append({"span": span.index, "window": i, "seconds": round(e - s, 2),
                                     "render_seconds": round(render_seconds, 2), "reused": cached[i] is not None})
                self._publish(Piece(next_index, s, e, "speech", part, part_audio, render_seconds))
                next_index += 1
                for scratch in (source, sound, rendered):
                    scratch.unlink(missing_ok=True)
        finally:
            for thread in prefetch.values():
                thread.join()
        if self.backend == "tbdub" and settle_end is not None:
            self._settle_tail(span,span_audio,windows[-1][2],settle_end)
        else:
            self.pending_tail = None
        return next_index

    def _parallel_tbdub_windows(self, span, span_audio, next_index, windows,
                               parts, cached, fingerprints, cut, overrides):
        """Bounded preparation/inference with ordered assembly and publication.

        Each task renders the exact existing context window. Generated latent
        carry stays sequential inside that request. Face-tail dependencies and
        cache commits are handled only by this thread, in presentation order.
        """
        from ..gpu_sets import JobPool as ThreadPoolExecutor
        from . import render_review
        from ._lipsync.tbdub_client import first_takes, renderer_session, spare_renderer_session, worker_count
        workers = max(1, worker_count())

        def render_one(i):
            if cached[i] is not None:
                return (cached[i].get('audit'), 0., 0.)
            self._check_cancel()
            began = time.perf_counter()
            source, sound = cut(i)
            prepared = time.perf_counter()
            self._check_cancel()
            s, e, left, right = windows[i]
            opts = {**overrides(left), 'output_start_frame':round((s-left)*FPS),
                    'output_end_frame':round((e-left)*FPS)}
            if i == 0:  # the span opens on the speaker's original face
                opts['fade_in_frames'] = settings.tbdub_fade_in_frames
            # Frames past the core: the next window cross-fades from them; after the last
            # window they are the face settling back to the original.
            trail = round((right-e)*FPS)
            opts['trail_frames'] = max(0, min(max(settings.tbdub_seam_blend_frames, settings.tbdub_seam_search_frames), trail) if i+1 < len(windows) else trail)
            if i and settings.tbdub_split_seam and not settings.tbdub_automatic_retakes:
                opts['head_frames'] = settings.tbdub_seam_blend_frames
            output = self.root / f'rendered-{span.index:03d}-{i:03d}.mp4'
            with renderer_session(leased=lambda: settle(i)):
                audit = render_review.render(lipsync.run, 'tbdub', source, sound, output, opts,
                    quality=self.options.get('translation_profile') == 'quality', retries=settings.tbdub_automatic_retakes,
                    spare=spare_renderer_session if settings.tbdub_automatic_retakes else None)
            return audit, time.perf_counter()-prepared, prepared-began

        def assemble_one(i, render, before):
            # A window's core with the incoming face tail and the seam from the
            # window before it. It reads only its own render and the previous
            # window's continuation and face region, never the previous window's
            # assembled core, so windows are assembled side by side.
            audit = render.result()[0]
            previous = (before.result()[0] or {}).get('roi') if before is not None else None
            if cached[i] is not None:
                return None, None
            self._check_cancel()
            s, e, _, _ = windows[i]
            part = parts[i]
            rendered = self.root / f'rendered-{span.index:03d}-{i:03d}.mp4'
            head = rendered.with_name(rendered.stem+'.head.mp4')
            split = bool((audit or {}).get('head_frames')) and head.is_file()
            seam_report = None
            if split:
                # Only the head is decoded, blended and encoded again; the rest is copied.
                seam_report = self._blend_seam(head, span.index, i, previous)
                listing = rendered.with_suffix('.join.txt')
                listing.write_text(f"file '{head.name}'\nfile '{rendered.name}'\n")
                run_ffmpeg(['-f', 'concat', '-safe', '1', '-i', listing, '-an', '-c:v', 'copy', '-movflags', '+faststart', part])
                listing.unlink(missing_ok=True)
                if seam_report is not None:
                    seam_report = {**seam_report, 'window_frames_copied_unchanged': round(duration(rendered)*FPS)}
            else:
                run_ffmpeg(['-i', rendered, '-an', '-c:v', 'copy', '-movflags', '+faststart', part])
            if abs(duration(part)-(e-s)) > .5/FPS:
                raise RuntimeError('Renderer did not export the requested core frames')
            tail_report = self._layer_tail(part, s, e, (audit or {}).get('roi'))
            if not split:
                seam_report = self._blend_seam(part, span.index, i, previous)
            return tail_report, seam_report

        futures = {}
        rendering = {}
        assembling = {}
        previous_roi = None
        wall_started = time.perf_counter()

        def start(i):
            futures[i] = rendering[i] = pool.submit(render_one, i)
            assembling[i] = assembly.submit(assemble_one, i, rendering[i], rendering.get(i-1))
        # Every window gets the replica for its first take before any window is
        # given a second one for its automatic retake.
        with first_takes(i for i in range(len(windows)) if cached[i] is None) as settle, \
                ThreadPoolExecutor(max_workers=workers, thread_name_prefix='tbdub-window') as pool, \
                ThreadPoolExecutor(max_workers=len(windows), thread_name_prefix='tbdub-assemble') as assembly:
            try:
                for i in range(min(workers, len(windows))):
                    start(i)
                for i, (s, e, left, right) in enumerate(windows):
                    self._check_cancel()
                    audit, render_seconds, prepare_seconds = futures.pop(i).result()
                    # Queue the next window before publishing this one so its
                    # preparation and GPU work overlap CPU/container export.
                    following = i+workers
                    if following < len(windows):
                        start(following)
                    assembly_started = time.perf_counter()
                    part = parts[i]
                    rendered = self.root / f'rendered-{span.index:03d}-{i:03d}.mp4'
                    tail_report, seam_report = assembling.pop(i).result()
                    if cached[i] is None:
                        _record_output(part, fingerprints[i], {'audit':audit, 'incoming_face_tail':tail_report, 'seam_blend':seam_report})
                    previous_roi = (audit or {}).get('roi')
                    if audit is not None:
                        lo, hi = round((s-left)*FPS), round((e-left)*FPS)
                        fallback = sum(max(0, min(hi,b+1)-max(lo,a)) for a,b in audit.get('fallback_ranges',[]))
                        self.audit_windows.append({'start':s,'end':e,
                            'frames':hi-lo if audit.get('audit_available') else 0,
                            'source_mouth_frames':fallback,'audit':audit})
                    part_audio = self.root / f'part-{span.index:03d}-{i:03d}.wav'
                    _cut_audio(span_audio, s-span.start, e-s, part_audio, rate=48000)
                    self.rendered_media += e-s
                    self.render_wall += render_seconds
                    self._publish(Piece(next_index,s,e,'speech',part,part_audio,render_seconds))
                    self.timings.append({'span':span.index,'window':i,'seconds':round(e-s,2),
                        'render_seconds':round(render_seconds,2),'prepare_seconds':round(prepare_seconds,3),
                        'assembly_seconds':round(time.perf_counter()-assembly_started,3),
                        'worker':(audit or {}).get('worker_url'),'reused':cached[i] is not None})
                    next_index += 1
                    for scratch in (rendered, self.root/f'source-{span.index:03d}-{i:03d}.mp4',
                                    self.root/f'audio-{span.index:03d}-{i:03d}.wav'):
                        scratch.unlink(missing_ok=True)
            except BaseException:
                for future in (*futures.values(), *assembling.values()):
                    future.cancel()
                # Executor waits for running requests before returning. Failed
                # jobs never publish later windows or mark their cache complete.
                raise
        self.last_window_roi = previous_roi
        self.emit('stream_render_span', {'span':span.index,'workers':workers,
                                        'wall_seconds':round(time.perf_counter()-wall_started,3)})
        return next_index

    # ------------------------------------------------------------------- run
    def run(self, reference_audio: Path, original_audio: Path) -> dict:
        segments = self.transcript.get("segments") or []
        gap = max(settings.stream_span_gap_seconds, settings.tbdub_continuity_gap_seconds) if self.backend == "tbdub" else settings.stream_span_gap_seconds
        spans = speech_spans(segments, self.total, gap, settings.stream_span_pad_seconds)
        self.emit("stream_plan", {"spans": [{"start": s.start, "end": s.end, "segments": len(s.segments), "speaker": s.speaker,
                                             "face": self.faces.get(s.speaker)} for s in spans],
                                  "speech_seconds": round(sum(s.seconds for s in spans), 2), "total_seconds": round(self.total, 2),
                                  "window_seconds": self.window})
        index = 0
        cursor = 0.0
        tts_seconds = 0.0
        from ..gpu_sets import JobPool as ThreadPoolExecutor

        reference_hash = digest(reference_audio)

        # The passthrough pieces between and after the speech depend only on the
        # source: cut them while speech and rendering run, the same cuts as before.
        def cut_gap(start, end):
            name = f"gapcut-{round(start*FPS):06d}-{round(end*FPS):06d}"
            clip, sound = self.root / f"{name}.mp4", self.root / f"{name}.wav"
            _cut_frames(self.input, start, end, self.total, clip)
            _cut_audio(original_audio, start, end - start, sound, rate=48000)
            return clip, sound
        gap_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stream-gap")
        edge = spans[0].end if spans else 0.0
        for later in [*spans[1:], None]:
            start, end = edge, (later.start if later is not None else self.total)
            if spans and end - start >= 1.0 / FPS:
                self.gaps_ahead[(start, end)] = gap_pool.submit(cut_gap, start, end)
            if later is not None:
                edge = later.end
        gap_pool.shutdown(wait=False)

        def synthesize(span: Span) -> tuple[Path, float]:
            self._check_cancel()
            started = time.perf_counter()
            path = synthesize_span(span, self.translation, self.transcript, reference_audio,
                                   self.root / f"span-{span.index:03d}.wav", self.tts_backend, self.options,
                                   reference_hash=reference_hash, reuse_reviewed_speech=self.reuse_reviewed_speech)
            return path, time.perf_counter() - started

        # Speech for span N+1 is synthesized (speech GPU) while span N renders (pool GPUs),
        # so the renderer never waits for TTS after the first span.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="stream-tts") as pool:
            futures = {spans[0].index: pool.submit(synthesize, spans[0])} if spans else {}
            for position, span in enumerate(spans):
                self._check_cancel()
                if span.start > cursor:
                    self._gap(index, cursor, span.start, original_audio)
                    index += 1
                span_audio, took = futures.pop(span.index).result()
                # Start the next span only after this one's speech gate passes.
                # It still overlaps rendering, but a failed utterance cannot
                # drain minutes of queued speech before the error is reported.
                if position + 1 < len(spans):
                    futures[spans[position + 1].index] = pool.submit(synthesize, spans[position + 1])
                tts_seconds += took
                self.emit("stream_span_audio", {"span": span.index, "seconds": round(span.seconds, 2), "tts_seconds": round(took, 2)})
                settle_end = span.end
                self.hold_tail = False
                if self.backend == 'tbdub' and span.speaker in self.faces:
                    video_end = math.ceil(self.total*FPS)/FPS
                    settle_end = min(video_end, span.end+round(settings.tbdub_settle_seconds*FPS)/FPS)
                    # Nothing more is said and the video ends shortly: stay on the rendered
                    # face to the last frame rather than switch back just before the cut.
                    hold = position+1 == len(spans) and 0 < video_end-span.end <= settings.tbdub_hold_to_end_seconds
                    if hold:
                        settle_end = video_end
                    # A later turn by the same face must not be overwritten.
                    for later in spans[position+1:]:
                        if self.faces.get(later.speaker) == self.faces[span.speaker]:
                            settle_end = min(settle_end,later.start)
                            break
                    # Stay within the renderer's limit, including history.
                    left = render_windows(span,self._window(span,settle_end),self.overlap,self.backend)[-1][2]
                    settle_end = min(settle_end,left+450/FPS)
                    self.hold_tail = hold and settle_end >= video_end
                index = self._render_span(span, span_audio, index, settle_end)
                cursor = span.end
        if cursor < self.total:
            self._gap(index, cursor, self.total, original_audio)
            index += 1
        self.playlist.write(ended=True)
        # Final artifacts for the regular mux stage.
        listing = self.root / "concat.txt"
        listing.write_text("\n".join(f"file '{p.path.name}'" for p in self.pieces))
        run_ffmpeg(["-f", "concat", "-safe", "1", "-i", listing, "-an", "-c:v", "copy", "-movflags", "+faststart",
                    self.dir / "lipsynced.mp4"])
        audio_audit = assemble_audio([(s.start, self.root / f"span-{s.index:03d}.wav") for s in spans], self.total,
                       self.dir / "translated_audio.wav")
        # Revisions copy earlier span caches. Count only this plan's timing files.
        rows = []
        for span in spans:
            for row in json.loads((self.root / f"span-{span.index:03d}-raw.timing.json").read_text()):
                row = {**row, "span": span.index}
                if "start" in row:
                    row["source_start"] = round(span.start + row["start"], 3)
                    row["spoken_start"] = round(span.start + row.get("placed_start", row["start"]), 3)
                rows.append(row)
        self.translation["text"] = " ".join(s["text"] for s in self.translation["segments"])
        (self.dir / "translation.json").write_text(json.dumps(self.translation, ensure_ascii=False, indent=2))
        audited = sum(w["frames"] for w in self.audit_windows)
        fallback = sum(w["source_mouth_frames"] for w in self.audit_windows)
        report = {"profile": self.options.get("translation_profile", "fast"),
                  "renderer": self.backend, "steps": (2 if settings.tbdub_variant == "student" else settings.tbdub_teacher_steps) if self.backend == "tbdub" else self.steps,
                  "experimental": self.backend == "tbdub", "renderer_revision": settings.tbdub_revision if self.backend == "tbdub" else None, "audited_frames": audited,
                  "texture_preservation": self.backend == "latentsync", "source_mouth_frames": fallback, "source_mouth_percent": round(100 * fallback / audited, 2) if audited else None,
                  "speech_lines": len(rows), "sped_up_lines": sum(r.get("speed", 1) > 1.15 for r in rows),
                  "faster_voice_lines": sum(r.get("native_speed", 1) > 1.15 for r in rows),
                  "last_resort_lines": sum(bool(r.get("last_resort")) for r in rows),
                  "duration_adapted_lines": sum(any(a.get("accepted") for a in r.get("duration_adaptation", [])) for r in rows),
                  "spoken_timing_checked_lines": sum(bool(r.get('timing_gate')) for r in rows),
                  "spoken_timing_failed_lines": sum(r.get('timing_gate',{}).get('passed') is False for r in rows),
                  "spoken_timing_retries": sum(len(r.get('duration_adaptation',[])) for r in rows if r.get('timing_gate')),
                  "automatic_quality_checked_lines": sum(bool(r.get('automatic_quality')) for r in rows),
                  "automatic_quality_failed_lines": sum(r.get('automatic_quality',{}).get('assessment',{}).get('passed') is False for r in rows),
                  "automatic_quality_review_lines": sum(bool(r.get('automatic_quality',{}).get('assessment',{}).get('review_required')) for r in rows),
                  "automatic_quality_retries": sum(r.get('speech_bank',{}).get('automatic_quality_retries',0) for r in rows if r.get('speech_bank')),
                  "early_finish_lines": sum(r.get("early_finish_seconds", 0) > .5 for r in rows),
                  "early_finish_seconds": round(sum(r.get("early_finish_seconds", 0) for r in rows), 3),
                  "content_uncertain_lines": sum(r.get("content_verification") != "verified" for r in rows),
                  "continuous_speech_bank_lines": sum(bool(r.get("speech_bank")) for r in rows),
                  "recognizer_disagreement_lines": sum(bool(r.get("final_verification", {}).get("review_required")) for r in rows),
                  "onset_advanced_lines": sum(r.get("onset_advance_seconds",0)>0 for r in rows),
                  "max_onset_advance_seconds": max((r.get("onset_advance_seconds",0) for r in rows),default=0),
                  "speech_candidates_tested": sum(len(r.get("speech_bank", {}).get("candidates", [])) for r in rows if r.get("speech_bank")),
                  "pronunciations": self.options.get("pronunciations", {}),
                  "speech_timing": rows,
                  "voice_backend": self.tts_backend or settings.tts_backend,
                  "reviewed_speech_reused": self.reuse_reviewed_speech,
                  "targeted_speech_reviews": len(self.options.get('speech_reviews', [])),
                  "face_settling_tails": self.face_tails,
                  "voice_model_revision": settings.tts_moss_revision if self.tts_backend == "moss" else settings.tts_cosyvoice_revision if self.tts_backend == "cosyvoice3" else settings.model_revision,
                  "temporal_review_seconds": sorted({round(w["start"] + (frame - w["audit"].get("temporal_diagnostics", {}).get("first_frame", 0)) / FPS, 3)
                      for w in self.audit_windows for frame in w["audit"].get("temporal_diagnostics", {}).get("review_frames", [])}),
                  "temporal_diagnostics_are_perceptual": False,
                  "appearance_review_seconds": sorted({round(w["start"] + (frame - w["audit"].get("output_start_frame", 0))/FPS, 3)
                      for w in self.audit_windows for key in ("chin_texture_review_frames", "upper_face_review_frames")
                      for frame in w["audit"].get("appearance_diagnostics", {}).get(key, [])}),
                  "max_speech_speed": max((r.get("speed", 1) for r in rows), default=1),
                  "audio": audio_audit, "windows": self.audit_windows}
        (self.dir / "quality_report.json").write_text(json.dumps(report, indent=2))
        changed = sum(p.end - p.start for p in self.pieces if p.kind == "speech")
        return {"spans": len(spans), "pieces": len(self.pieces), "speech_seconds": round(changed, 2),
                "total_seconds": round(self.total, 2), "changed_fraction": round(changed / self.total, 3) if self.total else None,
                "render_wall_seconds": round(self.render_elapsed if self.backend == 'tbdub' else self.render_wall, 2),
                "render_work_seconds": round(self.render_wall, 2), "tts_seconds": round(tts_seconds, 2),
                "elapsed_seconds": round(time.perf_counter() - self.started, 2),
                "first_segment_seconds": self.timings[0]["render_seconds"] if self.timings else None,
                "windows": self.timings, "quality_report": {k: v for k, v in report.items() if k != "windows"}}
