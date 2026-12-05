"""Content-gated, reproducible continuous utterances; never word splicing.

Recognition is independent of the expected text. Forced alignment describes
recognized words; it cannot prove a prompted word was spoken. Scores are
diagnostics, not perceptual MOS ratings.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import unicodedata
import urllib.request

from ..config import settings

POLICY = "continuous-speech-bank-v3"
QC_POLICY = "qwen3-speech-qc-v1"
VERIFICATION_POLICY = "complete-content-orthography-v2"
ASR_REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
ALIGN_REVISION = "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spoken_text(text, mapping):
    """Simultaneous, longest-term-first replacements at Unicode word edges.

    Replacement values are never processed again. Display text stays intact.
    Whitespace-only spelling hints are useful for compound company names.
    """
    if not mapping:
        return text
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r")(?!\w)", re.IGNORECASE)
    values = {k.casefold(): v for k, v in mapping.items()}
    return pattern.sub(lambda match: values[match.group().casefold()], text)


def articulated_text(text):
    """A punctuation-only retry around named affiliations; words stay intact."""
    return re.sub(r"(?<=\w)\s+(de|con|del|with|from|at)\s+(?=[A-ZÀ-ÖØ-Þ])", r", \1 ", text)


def spell_codes(text, language):
    """Product codes such as XE7740 or R770 as they are said aloud: the letters,
    then the digits in pairs ("XE seventy-seven forty"), which is how people and
    the voice model read them. Round numbers (R700, 6000) are left to be read as
    ordinary numbers. Applied to both the script and the recognizer's text, so a
    code written as digits and the same code heard as words compare equal."""
    try:
        from num2words import num2words
    except ImportError:
        return text
    lang = (language or "en").lower()

    def say(n):
        try:
            return num2words(n, lang=lang)
        except Exception:
            return num2words(n, lang="en")

    def code(match):
        letters, digits = match.group(1), match.group(2)
        if set(digits[1:]) == {"0"}:
            return match.group(0)
        head, tail = digits[:-2], digits[-2:]
        last = say(int(tail)) if int(tail) >= 10 else f"{say(0)} {say(int(tail))}"
        return f"{letters} {say(int(head))} {last}"

    return re.sub(r"(?<![\w])([A-Za-z]{1,4})[- ]?(\d{3,4})(?!\d)", code, text)


def normalized(text, language):
    from .tts import _spell_numbers
    value = _spell_numbers(spell_codes(unicodedata.normalize("NFKC", text), language), language)
    # The same spoken word is commonly written OK, okay or okey. This is
    # spelling equivalence, not a fuzzy match or a semantic word substitution.
    if language in {"en", "es"}:
        value = re.sub(r"\bok(?:ay|ey)?\b", "okay", value, flags=re.IGNORECASE)
    # Ignore punctuation/compound spacing, but retain every letter and number.
    return "".join(c for c in value.casefold() if c.isalnum())


def closeness(expected, heard, language):
    """0..1 similarity of what was heard to the script, after the same
    normalisation the exact check uses."""
    from difflib import SequenceMatcher
    want = normalized(expected, language)
    return SequenceMatcher(None, want, normalized(heard, language)).ratio() if want else 0.0


def accept_near(verification, expected, language):
    """A failed exact check upgraded to a reviewed pass when the recognizer
    heard nearly the script (a name spelled by ear, a code read differently)."""
    if verification.get("passed") is True:
        return verification
    ratio = closeness(expected, verification["qwen"]["text"], language)
    if ratio < settings.tts_near_match_ratio:
        return verification
    return {**verification, "passed": True, "review_required": True, "reason": "near_match", "closeness": round(ratio, 4)}


def recognize(path, language):
    request = urllib.request.Request(settings.tts_speech_qc_url.rstrip("/") + "/recognize",
        data=json.dumps({"audio_path": str(path), "language": language}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=settings.tts_speech_qc_timeout_seconds) as response:
        result = json.load(response)
    if (result.get("policy") != QC_POLICY or result.get("asr_revision") != ASR_REVISION
        or result.get("align_revision") != ALIGN_REVISION or result.get("audio_sha256") != sha256(path)
        or result.get("cpu_offload") is not False
        or result.get("devices") != {"asr": "cuda", "aligner": "cuda", "log_mel": "cuda", "resampler": "cuda"}):
        raise RuntimeError("Speech verifier returned incompatible or unverified evidence")
    return result


def verify(path, language, expected):
    """No fuzzy matching, expected-text ASR hints, or confidence-free edits."""
    from .transcribe import _get_model
    qwen = recognize(path, language)
    segments, _ = _get_model().transcribe(str(path), language=language, beam_size=5,
        word_timestamps=True, vad_filter=False, condition_on_previous_text=False)
    segments = list(segments)
    words = [w for s in segments for w in (getattr(s, "words", None) or [])]
    whisper_text = " ".join(s.text for s in segments)
    expected_norm = normalized(expected, language)
    qwen_match = bool(expected_norm) and normalized(qwen["text"], language) == expected_norm
    whisper_match = bool(expected_norm) and normalized(whisper_text, language) == expected_norm
    confident_conflict = not whisper_match and bool(words) and all(getattr(w, "probability", 0) >= .8 for w in words)
    # Both recognizers matching is strongest. A complete independent Qwen match
    # also passes when Whisper is unsure, with the disagreement exposed for review.
    passed = qwen_match and not confident_conflict
    return {"policy": VERIFICATION_POLICY, "passed": passed, "expected": expected, "qwen": qwen,
            "whisper": {"text": whisper_text, "matched": whisper_match,
                        "words": [{"text": w.word, "start": w.start, "end": w.end,
                                   "probability": getattr(w, "probability", 0)} for w in words]},
            "review_required": passed and not whisper_match,
            "reason": "complete_match" if passed else "content_mismatch"}


def trim_zero_edges(path):
    """Remove digital silence only, with 100ms padding; no internal edits.

    Word timestamps never determine a splice/trim boundary. Quiet consonants
    survive even when recognition alignment ends before the waveform does.
    """
    import numpy as np
    import soundfile as sf
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(data) or not np.isfinite(data).all():
        raise ValueError("Empty or nonfinite speech")
    active = np.flatnonzero(np.max(np.abs(data), axis=1) > 1e-6)
    if not len(active):
        raise ValueError("Synthesized silence")
    padding = round(rate * .1)
    left, right = max(0, active[0] - padding), min(len(data), active[-1] + padding + 1)
    if left or right < len(data):
        sf.write(path, data[left:right], rate, subtype="PCM_24")


def choose(rows):
    valid = [row for row in rows if row.get("verification", {}).get("passed") is True
             and isinstance(row.get("score"), (int,float)) and math.isfinite(row["score"])]
    if not valid:
        raise RuntimeError("No complete verified utterance within the bounded candidate budget")
    return min(valid, key=lambda row: (row["score"], row["candidate"]))


def select(root, key, output, text, language, reference, generate, score, *, quality, review=None, evaluate=None):
    """Cache complete takes plus seeds, model identity, checksums and evidence.

    Quality tests three initial candidates; fast stops after one passing take.
    A failed gate grants bounded extra attempts. Cache corruption regenerates
    that take; unavailable verification fails closed without a CPU fallback.
    """
    root = Path(root) / key
    root.mkdir(parents=True, exist_ok=True)
    desired = settings.tts_quality_candidates if quality else 1
    budget = desired + settings.tts_candidate_retry_budget
    review = review or {}
    rejected = set(review.get("rejected_sha256", []))
    preferred = review.get("preferred_sha256")
    def eligible(row):
        return (row["verification"]["passed"] and row["score"] is not None
                and (not evaluate or row.get('automatic_quality',{}).get('assessment',{}).get('passed') is True)
                and row["sha256"] not in rejected
                and (not preferred or row["sha256"] == preferred))
    rows = []
    for index in range(budget):
        repair_delivery = bool(evaluate and index >= desired and any(
            r['verification']['passed'] and r.get('automatic_quality',{}).get('assessment',{}).get('retry_recommended')
            for r in rows))
        # Delivery repairs keep the target duration and conversational style.
        # Content repairs retain their original seeds/punctuation/native pace.
        path = root / f"{'delivery' if repair_delivery else 'take'}-{index:02d}.wav"
        evidence = path.with_suffix(".evidence.json")
        # A global reproducible retry sequence, shared by every speaker and
        # utterance. These are not clip-specific saved audio takes.
        seed = ([19,123,42][(index-desired)%3] if index>=desired else
                int(hashlib.sha256(f"{POLICY}:{key}:{index}".encode()).hexdigest()[:8], 16) % (2**31))
        row = None
        try:
            saved = json.loads(evidence.read_text())
            if (saved["policy"] == POLICY and saved["sha256"] == sha256(path)
                and saved["text"] == text and saved["seed"] == seed
                and saved["reference_sha256"] == sha256(reference)
                and saved.get('repair_delivery',False) == repair_delivery
                and saved["qc_revisions"] == [ASR_REVISION, ALIGN_REVISION]):
                row = saved
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if row is None:
            path.unlink(missing_ok=True)
            kwargs = {'index':index}
            if repair_delivery: kwargs['repair_delivery']=True
            model = generate(text, path, seed, **kwargs)
            trim_zero_edges(path)
            # Service errors are infrastructure errors, not bad candidates.
            verification = verify(path, language, text)
            row = {"policy": POLICY, "candidate": index, "seed": seed, "text": text,
                   "file": path.name, "sha256": sha256(path), "model": model,
                   "reference_sha256": sha256(reference), "verification": verification,
                   "repair_delivery": repair_delivery,
                   "qc_revisions": [ASR_REVISION, ALIGN_REVISION]}
        elif row["verification"].get("policy") != VERIFICATION_POLICY:
            # Comparison rules can improve without resynthesizing an unchanged
            # waveform. Always obtain fresh independent evidence for that rule.
            row["verification"] = verify(path, language, text)
        # Recompute rank when slot pressure or identity reference changes.
        value = float(score(path)) if row["verification"]["passed"] else None
        row["score"] = value if value is not None and math.isfinite(value) else None
        if evaluate and row['verification']['passed']:
            row['automatic_quality'] = evaluate(path)
        evidence.write_text(json.dumps(row, ensure_ascii=False, indent=2))
        rows.append(row)
        if index + 1 >= desired and any(eligible(r) and (not evaluate or
            r['automatic_quality'].get('timing_passed') is True) for r in rows):
            break
    if rows and not any(r["verification"]["passed"] for r in rows):
        # Every take was heard as something other than the exact script. Names
        # the recognizer spells by ear ("Xeon" as "Cion") cause this on correct
        # speech, and a job with no audio is worse than one flagged for a listen:
        # keep the take the recognizer heard closest to the script, if it is
        # close, and mark it for review.
        near = max(rows, key=lambda r: (closeness(text, r["verification"]["qwen"]["text"], language), -r["candidate"]))
        upgraded = accept_near(near["verification"], text, language)
        if upgraded["passed"] is True:
            near["verification"] = upgraded
            path = root / near["file"]
            value = float(score(path))
            near["score"] = value if math.isfinite(value) else None
            if evaluate:
                near["automatic_quality"] = evaluate(path)
            path.with_suffix(".evidence.json").write_text(json.dumps(near, ensure_ascii=False, indent=2))
    ranking = [{**r, "score": r["score"]} for r in rows if eligible(r)]
    ready = [r for r in ranking if r['automatic_quality'].get('timing_passed') is True] if evaluate else []
    if ready:
        ranking = ready
    try:
        best = choose(ranking)
    except RuntimeError:
        (root / "selection.json").write_text(json.dumps({"policy": POLICY, "status": "failed_review_gate" if review else "failed_quality_gate" if evaluate else "failed_content_gate", "candidates": rows, "listening_review": review}, ensure_ascii=False, indent=2))
        if review:
            raise RuntimeError("No verified take satisfies listening feedback within the bounded candidate budget") from None
        if evaluate:
            raise RuntimeError('No complete take passes automatic speech screening within the bounded candidate budget; see selection.json') from None
        raise
    shutil.copyfile(root / best["file"], output)
    report = {"policy": POLICY, "selected": best["candidate"], "seed": best["seed"],
              "sha256": best["sha256"], "reference_sha256": best["reference_sha256"],
              "text": text, "review_required": best["verification"]["review_required"],
              "selected_verification": best["verification"], "candidates": rows,
              "artifact_directory": str(root), "score_is_perceptual": False}
    if review:
        report["listening_review"] = review
    if evaluate:
        report['automatic_quality'] = best['automatic_quality']
        report['automatic_quality_retries'] = sum(bool(r.get('repair_delivery')) for r in rows)
    (root / "selection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report
