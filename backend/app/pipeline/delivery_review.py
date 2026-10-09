"""Verify the delivered encode, not only intermediate waves and face crops."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess

from ..config import settings
from . import speech_candidates, duration_gate, speech_quality, clause_timing


def recognition_window(rows, index, audio_seconds, padding=.1):
    """Include real edge context, bounded by other utterances and the file.

    Hard cutting at a phoneme onset makes ASR sensitive to tiny codec changes.
    Never include a neighbour's spoken samples or synthesize new context.
    """
    row = rows[index]
    start = row["spoken_start"]
    end = start + row["speech_seconds"]
    previous_end = max((r["spoken_start"] + r["speech_seconds"]
        for i, r in enumerate(rows) if i != index and r["spoken_start"] < start), default=0)
    next_start = min((r["spoken_start"] for i, r in enumerate(rows)
        if i != index and r["spoken_start"] > start), default=audio_seconds)
    return max(0, min(start, previous_end), start-padding), min(audio_seconds, max(end, next_start), end+padding)


def video_packets(path):
    result = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_streams", "-show_packets", "-show_entries", "stream=avg_frame_rate,nb_frames,duration:packet=pts_time",
        "-of", "json", str(path)], timeout=120)
    result = json.loads(result)
    stream = result["streams"][0]
    fps = float(Fraction(stream["avg_frame_rate"]))
    pts = sorted(float(p["pts_time"]) for p in result["packets"])
    if not pts or fps <= 0 or any(abs((b-a)-1/fps) > .0001 for a,b in zip(pts, pts[1:])):
        raise RuntimeError("Delivered video has duplicate or missing presentation timestamps")
    return {"frames": len(pts), "fps": fps, "seconds": round(len(pts)/fps, 3), "uniform_pts": True}


def review(root, final):
    import numpy as np
    import soundfile as sf
    root, final = Path(root), Path(final)
    report_path = root / "quality_report.json"
    report = json.loads(report_path.read_text())
    video = video_packets(final)
    command = ["ffmpeg", "-v", "error", "-xerror"]
    if settings.resolved_device == "cuda":
        command += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    subprocess.run(command + ["-i", str(final), "-map", "0:v:0", "-an", "-f", "null", "-"],
                   check=True, capture_output=True, timeout=300)
    decoded = root / "delivery_audio.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(final), "-vn", "-c:a", "pcm_f32le",
                    "-ar", "24000", str(decoded)], check=True, capture_output=True, timeout=120)
    audio, rate = sf.read(decoded, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise RuntimeError("Delivered audio is empty or nonfinite")
    if abs(len(audio)/rate-video["seconds"]) > .15:
        raise RuntimeError("Delivered audio/video durations differ")
    checks = []
    folder = root / "delivery-checks"
    folder.mkdir(exist_ok=True)
    for index, row in enumerate(report["speech_timing"]):
        start = row["spoken_start"]
        end = start + row["speech_seconds"]
        segment = folder / f"utterance-{index:03d}.wav"
        sf.write(segment, audio[round(start*rate):round(end*rate)], rate, subtype="PCM_24")
        expected = row.get("spoken_text", row["text"])
        verification = speech_candidates.verify(segment, json.loads((root/"translation.json").read_text())["target_language"], expected)
        recognition_start=start
        attempts = [{"start": start, "end": end, "verification": verification}]
        # A single fixed context retry handles boundary-sensitive ASR. Require
        # both independent recognizers to match; retain the original failure
        # and flag the line for listening review rather than conceal uncertainty.
        if not verification["passed"]:
            check_start, check_end = recognition_window(report["speech_timing"], index, len(audio)/rate)
            contextual = folder / f"utterance-{index:03d}-context.wav"
            sf.write(contextual, audio[round(check_start*rate):round(check_end*rate)], rate, subtype="PCM_24")
            alternative = speech_candidates.verify(contextual, json.loads((root/"translation.json").read_text())["target_language"], expected)
            attempts.append({"start": check_start, "end": check_end, "verification": alternative})
            if alternative["passed"] and alternative["whisper"]["matched"]:
                verification = {**alternative, "review_required": True, "reason": "complete_match_with_edge_context"}
                recognition_start=check_start
        timing_gate = None
        quality_gate = None
        if row.get('timing_gate') and row.get('source_activity'):
            delivered_activity = duration_gate.activity(root/'delivery-checks/activity', segment)
            timing_gate = duration_gate.assess(row['source_activity'], delivered_activity,
                onset_shift=start-row['source_start'])
        if row.get('automatic_quality') and row.get('source_activity'):
            if timing_gate is None:
                delivered_activity = duration_gate.activity(root/'delivery-checks/activity',segment)
            delivered_quality = speech_quality.measure(root/'delivery-checks/quality',segment)
            quality_gate = {'target':delivered_quality,'assessment':speech_quality.assess(
                row['automatic_quality']['source'],delivered_quality,row['source_activity'],
                delivered_activity,json.loads((root/'translation.json').read_text())['target_language'])}
        clause_gate=None
        if row.get('clause_plan'):
            clause_gate=clause_timing.assess(row['clause_plan'],verification['qwen']['words'],
                shift=recognition_start-row['source_start'],
                language=json.loads((root/'translation.json').read_text())['target_language'])
        elif report.get('quality_enhancements',{}).get('clause_timing'):
            clause_gate={'assessed':False,'passed':True,'review_required':True,'reason':'missing_stored_clause_plan'}
        checks.append({"line": index, "start": start, "end": end,
            "recognition_attempts": attempts, "verification": verification,
            **({'timing_gate':timing_gate} if timing_gate else {}),
            **({'automatic_quality':quality_gate} if quality_gate else {}),
            **({'clause_timing':clause_gate} if clause_gate else {})})
    audit = {"policy": "delivery-review-speech-quality-v5", "video": {**video, "sequential_decode": "passed",
        "decoder": "CUDA NVDEC" if settings.resolved_device == "cuda" else "local CPU test"},
        "audio_seconds": round(len(audio)/rate, 3), "final_sha256": speech_candidates.sha256(final),
        "lines": checks, "content_failed_lines": sum(not c["verification"]["passed"] for c in checks),
        "review_required_lines": sum(c["verification"]["review_required"] for c in checks),
        "timing_checked_lines": sum(bool(c.get('timing_gate')) for c in checks),
        "timing_failed_lines": sum(c.get('timing_gate',{}).get('passed') is False for c in checks),
        "automatic_quality_checked_lines": sum(bool(c.get('automatic_quality')) for c in checks),
        "automatic_quality_failed_lines": sum(c.get('automatic_quality',{}).get('assessment',{}).get('passed') is False for c in checks),
        "automatic_quality_review_lines": sum(bool(c.get('automatic_quality',{}).get('assessment',{}).get('review_required')) for c in checks),
        'clause_timing_checked_lines':sum(bool(c.get('clause_timing',{}).get('assessed')) for c in checks),
        'clause_timing_failed_lines':sum(c.get('clause_timing',{}).get('passed') is False for c in checks),
        'clause_timing_review_lines':sum(bool(c.get('clause_timing',{}).get('review_required')) for c in checks),
        "perceptual_quality_certified": False}
    if report.get('quality_enhancements',{}).get('final_video_checks'):
        from . import delivery_visual
        visual=delivery_visual.review(root,final)
        audit['visual']={k:v for k,v in visual.items() if k not in ('windows','decoder_audit')}
    (root/"delivery_review.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    report["delivery"] = {k:v for k,v in audit.items() if k != "lines"}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if audit["content_failed_lines"]:
        raise RuntimeError(f"Delivered audio has {audit['content_failed_lines']} unverified utterances; see delivery_review.json")
    if audit['timing_failed_lines']:
        raise RuntimeError(f"Delivered audio has {audit['timing_failed_lines']} timing failures; see delivery_review.json")
    if audit['automatic_quality_failed_lines']:
        raise RuntimeError(f"Delivered audio has {audit['automatic_quality_failed_lines']} automatic speech screening failures; see delivery_review.json")
    if audit['clause_timing_failed_lines']:
        raise RuntimeError(f"Delivered audio has {audit['clause_timing_failed_lines']} internal clause timing failures; see delivery_review.json")
    return audit
