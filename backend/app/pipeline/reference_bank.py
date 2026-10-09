"""Whole-word, single-speaker reference selection with cached CUDA analysis."""
import json
import math
from pathlib import Path

POLICY = "clean-reference-bank-v1"


def candidates(segments, speaker, *, minimum=3., maximum=10., budget=6):
    words = sorted((w for s in segments if s.get("speaker") == speaker
                    for w in s.get("words", [])
                    if w.get("start") is not None and w.get("end") is not None
                    and str(w.get("text", w.get("word", ""))).strip()), key=lambda w: float(w["start"]))
    # Exclude intervals assigned to any other speaker, including overlap.
    others = [(float(s["start"]), float(s["end"])) for s in segments
              if s.get("speaker") != speaker]
    rows = []
    for i in range(len(words)):
        first = float(words[i]["start"])
        group = []
        previous = first
        for word in words[i:]:
            a, b = float(word["start"]), float(word["end"])
            if not all(math.isfinite(v) for v in (a,b)) or not 0 <= a < b:
                break
            if a-previous > .45 or b-first > maximum or any(a < e and b > s for s,e in others):
                break
            group.append(word); previous = b
        if group and previous-first >= minimum:
            rows.append({"start": first, "end": previous,
                "text": " ".join(str(w.get("text", w.get("word", ""))).strip() for w in group)})
    # Spread analysis across the source instead of inspecting six overlapping takes.
    picked = []
    for row in sorted(rows, key=lambda r: (-(r["end"]-r["start"]),r["start"])):
        if all(min(row["end"],r["end"])-max(row["start"],r["start"]) < .5 for r in picked):
            picked.append(row)
            if len(picked) == budget: break
    return picked


def score(quality, activity):
    from .duration_gate import metrics
    values = metrics(activity)
    if values["active_seconds"] < 2 or quality["clipping_fraction"] > .01:
        return None
    # MOS is advisory; pitch extremes are not punished as poor quality.
    return (quality["estimated_mos"] - 100*quality["clipping_fraction"]
            - 100*quality["click_fraction"]
            - 2*max(0,values["longest_pause_seconds"]-.4)
            - 2*quality["repetition"]["repeat_fraction"])


def select(source, segments, speaker, root, *, alternatives=()):
    from . import speech_quality, duration_gate
    from .tts import _ffmpeg_atrim
    from ..checkpoints import digest
    root = Path(root); root.mkdir(parents=True,exist_ok=True)
    fingerprint = {"policy": POLICY,"source_sha256": digest(source),
                   "segments": segments,"speaker": speaker,
                   "alternatives":[digest(p) for p in alternatives]}
    record = root/"reference-bank.json"
    try:
        saved = json.loads(record.read_text())
        output = root/"reference.wav"
        if saved["fingerprint"] == fingerprint and saved["selected_sha256"] == digest(output):
            return output, saved["selected"]["text"]
    except (OSError, ValueError, KeyError): pass
    rows = []
    for index,input_audio in enumerate([source,*alternatives]):
        for row in candidates(segments,speaker):
            quality = speech_quality.measure(root/"quality",input_audio,row["start"],row["end"])
            activity = duration_gate.activity(root/"activity",input_audio,row["start"],row["end"])
            value=score(quality,activity)
            if index and value is not None:
                # Compare the same words before/after separation on CUDA. A
                # cleaner signal is not permission to clone a different voice.
                from .tts import _speaker_embedding,_speaker_similarity
                original=root/f'original-{row["start"]:.3f}.wav'
                isolated=root/f'isolated-{row["start"]:.3f}.wav'
                _ffmpeg_atrim(source,original,row['start'],row['end'])
                _ffmpeg_atrim(input_audio,isolated,row['start'],row['end'])
                similarity=_speaker_similarity(isolated,_speaker_embedding(original))
                if similarity<.75:value=None
            rows.append({**row,"input_index":index,"quality":quality,"activity":activity,"score":value})
    valid = [r for r in rows if r["score"] is not None and math.isfinite(r["score"])]
    if not valid: raise ValueError("No clean aligned single-speaker reference within the analysis budget")
    best = max(valid,key=lambda r:(r["score"],-r["start"]))
    output = root/"reference.wav"
    _ffmpeg_atrim([source,*alternatives][best['input_index']],output,best["start"],best["end"])
    record.write_text(json.dumps({"fingerprint":fingerprint,"candidates":rows,
        "selected":best,"selected_sha256":digest(output),"perceptual_rating":False},ensure_ascii=False,indent=2))
    return output,best["text"]
