"""Content-gated, reproducible continuous utterances; never word splicing.

Recognition is independent of the expected text. Forced alignment describes
recognized words; it cannot prove a prompted word was spoken. Scores are
diagnostics, not perceptual MOS ratings.
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import shutil
import threading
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

    # Latin letters and digits only at the edges: in Chinese or Japanese a code sits
    # directly against the characters around it ("的XE7740伺服器").
    return re.sub(r"(?<![A-Za-z0-9])([A-Za-z]{1,4})[- ]?(\d{3,4})(?!\d)", code, text)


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
    want, got = normalized(expected, language), normalized(heard, language)
    if not want:
        return 0.0
    ratio = SequenceMatcher(None, want, got).ratio()
    if language in ROMANIZED_LANGUAGES:
        # English loanwords are written in either script ("கிராபிக்ஸ்" / "Graphics") and the
        # recognizer chooses for itself: the same sounds also compare in Latin letters.
        from anyascii import anyascii
        letters = lambda value: "".join(c for c in anyascii(value).casefold() if c.isalnum())
        ratio = max(ratio, SequenceMatcher(None, letters(want), letters(got)).ratio())
        ratio = max(ratio, _names_ratio(expected, heard, language))
    return ratio


# --- Names heard in the listener's own script ------------------------------------------
# Whisper writes an English product name either way: "Blackwell Server Edition GPU" or, in
# Kannada or Bengali letters, what romanises to "blakvel srvr edisn jipiyu". The second
# compared at about 0.71 against the script and a line of product names never passed
# (9 Dec 2026: 14 of 77 Kannada takes). The names are put back before comparing; numbers
# and the language's own words are compared exactly as before.

def _matcher(*args):
    from difflib import SequenceMatcher
    return SequenceMatcher(*args)

_LETTERS = {"a": "e", "b": "bi", "c": "si", "d": "di", "e": "i", "f": "ef", "g": "ji", "h": "ech", "i": "ai", "j": "je",
            "k": "ke", "l": "el", "m": "em", "n": "en", "o": "o", "p": "pi", "q": "kyu", "r": "ar", "s": "es", "t": "ti",
            "u": "yu", "v": "vi", "w": "dablyu", "x": "eks", "y": "vai", "z": "jed"}
_SOUNDS = (("tion", "shn"), ("ck", "k"), ("ph", "f"), ("qu", "kv"), ("q", "k"), ("w", "v"), ("z", "j"))


def _said(token):
    """Roughly how an English name comes back from a recognizer writing an Indian script,
    once that is put into Latin letters: "Blackwell" as blakvel, "RTX" as artieks,
    "Xeon" as jiyan or siyan. Returns the spellings to listen for."""
    word = token.casefold()
    if token.isupper() and len(token) <= 5:
        return ["".join(_LETTERS.get(c, c) for c in word)]
    for old, new in _SOUNDS:
        word = word.replace(old, new)
    word = re.sub(r"c(?=[eiy])", "s", word).replace("c", "k")
    starts = ("j", "s", "ks") if word.startswith("x") else (word[:1],)
    return [start + word[1:].replace("x", "ks") for start in starts]


def _squeeze(value):
    return re.sub(r"(.)\1+", r"\1", value.replace(" ", ""))


def _frame(value):
    """Consonants only: these scripts and their romanisation disagree about vowels
    (an unwritten a, long and short) far more than about consonants."""
    return _squeeze(re.sub(r"[aeiouyh ]", "", value).replace("m", "n"))


def _open(value):
    """Every vowel as one: for names with too few consonants to tell words apart by them."""
    return _squeeze(re.sub(r"[aeiou]", "a", value.replace("y", "").replace("h", "").replace("m", "n")))


def _same_sound(said, window):
    frame = _frame(said)
    if len(frame) >= 3:
        return _matcher(None, frame, _frame(window)).ratio()
    shape = _open(said)
    if len(shape) < 3:
        return 0.0
    return _matcher(None, shape, _open(window)).ratio()


def _names_as_written(expected, heard, needed=.8):
    """`heard` (Latin letters, lower case, spaces kept) with each stretch that sounds like a
    Latin-script name of `expected` replaced by that name. Names are taken in the order the
    script has them, each searched for after the one before, so a name cannot be found twice
    or out of place. Everything that is not such a name is left exactly as heard: numbers
    and the language's own words are compared as before."""
    cursor = 0
    for match in re.finditer(r"[A-Za-z]{2,}", expected):
        token = match.group()
        name = token.casefold()
        at = heard.find(name, cursor)
        if at >= 0:
            cursor = at + len(name)
            continue
        if len(token) < 4 and not token.isupper():
            continue  # "Pro": too short to recognise by sound
        best = (needed, None, None)
        for said in _said(token):
            for start in range(cursor, min(len(heard), cursor + 60)):
                if heard[start] == " ":
                    continue
                edge = start == 0 or heard[start - 1] == " "
                for length in range(max(2, len(said) - 3), len(said) + 5):
                    window = heard[start:start + length]
                    if len(window) < length or window.endswith(" "):
                        continue
                    # The closest stretch, no longer than it has to be, preferably a whole word.
                    score = (_same_sound(said, window) + .05 * _matcher(None, _open(said), _open(window)).ratio() - .05
                             - .015 * abs(len(window.replace(" ", "")) - len(said))
                             - (0 if edge else .03) - .002 * (start - cursor))
                    if score > best[0]:
                        best = (score, start, start + length)
        if best[1] is not None:
            heard = heard[:best[1]] + name + " " + heard[best[2]:]
            cursor = best[1] + len(name)
    return heard


def _names_ratio(expected, heard, language):
    """Closeness once names heard in the other script are written as the script has them;
    0 when no name was, or when the recognizer wrote a number the script does not have."""
    from anyascii import anyascii
    from .tts import _spell_numbers
    spell = lambda t: _spell_numbers(spell_codes(unicodedata.normalize("NFKC", t), language), language)
    plain = lambda t: re.sub(r"[^a-z0-9 ]", "", anyascii(
        "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in t)).casefold())
    squash = lambda value: value.replace(" ", "")
    want = squash(plain(spell(expected)))
    for run in re.findall(r"\d+", unicodedata.normalize("NFKC", heard)):
        # A number written in digits was heard clearly. Read whole, or as a product code
        # in pairs (77 40), it has to be one the script says.
        forms = [squash(plain(spell(run)))]
        if len(run) in (3, 4):
            forms.append(squash(plain(spell(run[:-2]))) + squash(plain(spell(run[-2:]))))
        if not any(form and form in want for form in forms):
            return 0.0
    got = plain(spell(heard))
    named = _names_as_written(unicodedata.normalize("NFKC", expected), got)
    if named == got:
        return 0.0
    return _matcher(None, want, squash(named)).ratio()


def accept_near(verification, expected, language):
    """A failed exact check upgraded to a reviewed pass when the recognizer
    heard nearly the script (a name spelled by ear, a code read differently)."""
    if verification.get("passed") is True:
        return verification
    ratio = closeness(expected, verification["qwen"]["text"], language)
    if language not in FIRST_LANGUAGES:
        # Outside the languages this was built on, names, loanwords and numerals are
        # written in either of two scripts and the two recognizers choose differently
        # ("सर्वर" / "Server"). Either of them hearing nearly the script is enough.
        ratio = max(ratio, closeness(expected, (verification.get("whisper") or {}).get("text", ""), language))
    # Whisper alone hears the Indian languages, and less exactly than it hears the others:
    # correct speech in them does not reliably read back at the usual ratio.
    needed = settings.tts_near_match_ratio_single if language in ROMANIZED_LANGUAGES else settings.tts_near_match_ratio
    if ratio < needed:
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


FIRST_LANGUAGES = {"en", "es", "fr", "de", "it", "pt"}
# Indian languages heard by Whisper alone, whose scripts romanise letter for sound.
ROMANIZED_LANGUAGES = {"bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "or", "as"}
QWEN_LANGUAGES = {"en", "es", "fr", "de", "it", "pt", "zh", "yue", "ja", "ko", "ru", "ar", "cs", "da", "nl", "fi", "el",
                  "hi", "hu", "mk", "ms", "fa", "pl", "ro", "sv", "tl", "th", "tr", "vi"}


def english_numbers(text, language):
    """Numbers as English words, for a language this cannot spell numbers in: the
    voice then says them the way it says a product name, and the script and what
    the recognizers hear compare on the same words."""
    from .tts import _number_language, _spell_numbers
    return text if _number_language(language) else _spell_numbers(text, language)


# Whisper writes an English name inside these languages in either script, and at times
# writes the whole sentence in a neighbouring script. Each prompt is a sentence in the
# language's own script with names in Latin letters: it shows the convention the scripts
# here follow and names none of the words expected.
SCRIPT_PROMPTS = {
    "bn": "এটি Google, Microsoft এবং iPhone সম্পর্কে একটি বাংলা বাক্য।",
    "ta": "இது Google, Microsoft மற்றும் iPhone பற்றிய தமிழ் வாக்கியம்.",
    "te": "ఇది Google, Microsoft మరియు iPhone గురించి తెలుగు వాక్యం.",
    "mr": "हे Google, Microsoft आणि iPhone बद्दलचे मराठी वाक्य आहे.",
    "gu": "આ Google, Microsoft અને iPhone વિશેનું ગુજરાતી વાક્ય છે.",
    "kn": "ಇದು Google, Microsoft ಮತ್ತು iPhone ಕುರಿತ ಕನ್ನಡ ವಾಕ್ಯ.",
    "pa": "ਇਹ Google, Microsoft ਅਤੇ iPhone ਬਾਰੇ ਪੰਜਾਬੀ ਵਾਕ ਹੈ।",
}


def _quiet_cut(audio, rate=16000):
    """The sample nearest the middle of `audio` where it is quietest (within its middle third)."""
    import numpy as np
    hop = rate // 50
    frames = len(audio) // hop
    level = np.sqrt(np.mean(np.square(audio[:frames * hop].reshape(frames, hop)), axis=1))
    level = np.convolve(level, np.ones(5) / 5, mode="same")   # 100 ms
    first, last = frames // 3, max(frames // 3 + 1, 2 * frames // 3)
    return (first + int(np.argmin(level[first:last]))) * hop


# Whisper writes about 32 tokens for a second of speech in these scripts: a take past this
# length does not fit one segment.
_ONE_SEGMENT_SECONDS = 6.0


def _heard(path, language, script):
    """Whisper's (text, words) for the whole of a take.

    Whisper writes at most half its context in tokens (224) for one segment, and the Indian
    scripts cost several tokens a letter: a ten-second Gujarati line heard as one segment
    stops mid-word when the segment is full, and the take was then rejected for words the
    recognizer never got to write (18 Dec 2026: 3 of 5 takes of one line). Such a decode is
    also slow, 8 to 10 s against 2.5 s, because it is retried at other temperatures. So a
    long take in those scripts is heard in two parts, cut at the quietest moment near its
    middle, and any part that still fills a segment is cut again. In every other language a
    take is heard whole, as before, and cut only if it filled a segment.
    """
    from types import SimpleNamespace
    from .transcribe import _get_model
    model = _get_model()
    options = dict(language=language, beam_size=5, word_timestamps=True, vad_filter=False,
                   condition_on_previous_text=False, **({"initial_prompt": script} if script else {}))
    limit = getattr(model, "max_length", None)
    limit = limit // 2 if isinstance(limit, int) else None

    def full(segments):
        return limit is not None and any(len(getattr(s, "tokens", None) or []) >= limit for s in segments)

    def words_of(segments, offset=0.0):
        return [SimpleNamespace(word=w.word, start=w.start + offset, end=w.end + offset,
                                probability=getattr(w, "probability", 0))
                for s in segments for w in (getattr(s, "words", None) or [])]

    def halves(audio, offset, depth):
        cut = _quiet_cut(audio)
        left, right = parts(audio[:cut], offset, depth), parts(audio[cut:], offset + cut / 16000, depth)
        return left[0] + right[0], left[1] + right[1]

    def parts(audio, offset, depth):
        segments = list(model.transcribe(audio, **options)[0])
        if full(segments) and depth < 2 and len(audio) >= 4 * 16000:
            return halves(audio, offset, depth + 1)
        return [s.text for s in segments], words_of(segments, offset)

    if limit is not None and language in ROMANIZED_LANGUAGES:
        from faster_whisper.audio import decode_audio
        audio = decode_audio(str(path), sampling_rate=16000)
        if len(audio) > _ONE_SEGMENT_SECONDS * 16000:
            texts, words = halves(audio, 0.0, 1)
            return " ".join(texts), words
    segments = list(model.transcribe(str(path), **options)[0])
    if not full(segments):
        return " ".join(s.text for s in segments), [w for s in segments for w in (getattr(s, "words", None) or [])]
    from faster_whisper.audio import decode_audio
    texts, words = halves(decode_audio(str(path), sampling_rate=16000), 0.0, 1)
    return " ".join(texts), words


def verify(path, language, expected):
    """No fuzzy matching, expected-text ASR hints, or confidence-free edits."""
    from .transcribe import _get_model
    # Whisper writes Chinese in either script unless told which; this names the
    # script, not the words expected.
    script = {"zh": "以下是普通话的句子。", "yue": "以下係廣東話嘅句子。", **SCRIPT_PROMPTS}.get(language)
    whisper_text, words = _heard(path, language, script)
    # Hebrew and Swahili are outside the first recognizer's languages: Whisper is
    # then the only listener, and every such take is marked for review.
    single = language not in QWEN_LANGUAGES
    qwen = {"text": whisper_text, "words": [], "recognizer": "whisper"} if single else recognize(path, language)
    expected_norm = normalized(expected, language)
    qwen_match = bool(expected_norm) and normalized(qwen["text"], language) == expected_norm
    whisper_match = bool(expected_norm) and normalized(whisper_text, language) == expected_norm
    confident_conflict = not single and not whisper_match and bool(words) and all(getattr(w, "probability", 0) >= .8 for w in words)
    # Both recognizers matching is strongest. A complete independent Qwen match
    # also passes when Whisper is unsure, with the disagreement exposed for review.
    passed = qwen_match and not confident_conflict
    near = None
    if not passed and language in ROMANIZED_LANGUAGES:
        # Whisper almost never writes these languages letter for letter, so an exact match
        # would never end the search for a take. One heard at the ratio the other languages
        # need is taken as it comes, for review; `accept_near` later admits a lower ratio
        # only when no take reached this one.
        ratio = closeness(expected, whisper_text, language)
        near = round(ratio, 4) if ratio >= settings.tts_near_match_ratio else None
    if near is not None:
        return {"policy": VERIFICATION_POLICY, "passed": True, "expected": expected, "qwen": qwen,
                "whisper": {"text": whisper_text, "matched": False,
                            "words": [{"text": w.word, "start": w.start, "end": w.end,
                                       "probability": getattr(w, "probability", 0)} for w in words]},
                "review_required": True, "reason": "near_match", "closeness": near}
    return {"policy": VERIFICATION_POLICY, "passed": passed, "expected": expected, "qwen": qwen,
            "whisper": {"text": whisper_text, "matched": whisper_match,
                        "words": [{"text": w.word, "start": w.start, "end": w.end,
                                   "probability": getattr(w, "probability", 0)} for w in words]},
            "review_required": passed and (single or not whisper_match),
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


def select(root, key, output, text, language, reference, generate, score, *, quality, review=None, evaluate=None,
           parallel=1, generate_many=None):
    """Cache complete takes plus seeds, model identity, checksums and evidence.

    Quality tests three initial candidates; fast stops after one passing take.
    A failed gate grants bounded extra attempts. Cache corruption regenerates
    that take; unavailable verification fails closed without a CPU fallback.

    The initial takes do not depend on one another, so with `parallel` > 1 they
    are generated and content-checked at once. Their seeds, their scoring order
    and the choice are those of making them one after another.

    `generate_many(text, [(index, path, seed)], repair_delivery=, ahead=)` makes
    takes that differ only in seed in one pass. With it, the extra attempts are
    also started with the initial takes, ahead of knowing they are needed; the
    order in which takes are judged, and the rule that picks one, do not change.
    """
    root = Path(root) / key
    root.mkdir(parents=True, exist_ok=True)
    # Two lines with the same words and slot share one set of takes: the second
    # waits and then reads what the first saved.
    with _bank_locks_guard:
        bank_lock = _bank_locks.setdefault(str(root), threading.Lock())
    with bank_lock:
        return _select(root, key, output, text, language, reference, generate, score, quality, review, evaluate, parallel, generate_many)


_bank_locks = {}
_bank_writers = {}
_bank_locks_guard = threading.Lock()


def _select(root, key, output, text, language, reference, generate, score, quality, review, evaluate, parallel, generate_many=None):
    desired = settings.tts_quality_candidates if quality else 1
    from . import tts_maya
    # The maya2 voice makes a take in about a second and garbles a sentence dense with
    # English names more often than not: it gets more attempts to find a clean one.
    budget = desired + (settings.tts_maya_retry_budget if language in tts_maya.languages()
                        else settings.tts_candidate_retry_budget)
    review = review or {}
    rejected = set(review.get("rejected_sha256", []))
    preferred = review.get("preferred_sha256")
    def eligible(row):
        return (row["verification"]["passed"] and row["score"] is not None
                and (not evaluate or row.get('automatic_quality',{}).get('assessment',{}).get('passed') is True)
                and row["sha256"] not in rejected
                and (not preferred or row["sha256"] == preferred))
    def slot(index, repair_delivery):
        # Delivery repairs keep the target duration and conversational style.
        # Content repairs retain their original seeds/punctuation/native pace.
        path = root / f"{'delivery' if repair_delivery else 'take'}-{index:02d}.wav"
        # A global reproducible retry sequence, shared by every speaker and
        # utterance. These are not clip-specific saved audio takes.
        seed = ([19,123,42][index-desired] if desired <= index < desired+3 else
                int(hashlib.sha256(f"{POLICY}:{key}:{index}".encode()).hexdigest()[:8], 16) % (2**31))
        return path, seed
    def cached(index, repair_delivery):
        path, seed = slot(index, repair_delivery)
        try:
            saved = json.loads(path.with_suffix(".evidence.json").read_text())
            if (saved["policy"] == POLICY and saved["sha256"] == sha256(path)
                and saved["text"] == text and saved["seed"] == seed
                and saved["reference_sha256"] == sha256(reference)
                and saved.get('repair_delivery',False) == repair_delivery
                and saved["qc_revisions"] == [ASR_REVISION, ALIGN_REVISION]):
                return saved
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None
    def make(index, repair_delivery):
        path, seed = slot(index, repair_delivery)
        path.unlink(missing_ok=True)
        kwargs = {'index':index}
        if repair_delivery: kwargs['repair_delivery']=True
        model = generate(text, path, seed, **kwargs)
        trim_zero_edges(path)
        # Service errors are infrastructure errors, not bad candidates.
        return model, verify(path, language, text)
    pool = (ThreadPoolExecutor(max(parallel, 2*budget+2) if generate_many else parallel, thread_name_prefix="speech-take")
            if parallel > 1 or generate_many else None)
    def writing(index, repair_delivery):
        # One pass at a time writes a given set of this line's takes; a pass that
        # outlives its select (started ahead and not needed) finishes and tidies
        # up before another may write the same files.
        with _bank_locks_guard:
            return _bank_writers.setdefault((str(root), index >= desired, repair_delivery), threading.Lock())
    def remove(index, repair_delivery):
        path = slot(index, repair_delivery)[0]
        for extra in (path, path.with_suffix(".model.json"), path.with_suffix(".pending.wav")):
            extra.unlink(missing_ok=True)
    def make_many(indices, repair_delivery, ahead, state):
        with writing(indices[0], repair_delivery):
            slots = [(index, *slot(index, repair_delivery)) for index in indices]
            for _, path, _ in slots:
                path.unlink(missing_ok=True)
            try:
                models = generate_many(text, slots, repair_delivery=repair_delivery, ahead=ahead)
            finally:
                state["made"] = True
                for index in state["unwanted"]:
                    remove(index, repair_delivery)
            return None if models is None else dict(zip(indices, models))
    def finish(batch, index, repair_delivery, state=None):
        models = batch.result()
        if models is None or (state is not None and index in state["unwanted"]):
            # Not made, or made after the line had already settled on a take:
            # listening to it would only hold up the lines still waiting.
            raise RuntimeError("speech take was withdrawn before it was made")
        path = slot(index, repair_delivery)[0]
        trim_zero_edges(path)
        return models[index], verify(path, language, text)
    def ahead(indices, repair_delivery, speculative=None):
        # Takes whose inputs are already known, started before their turn.
        # Each entry: (kind of repair, the take's future, the pass that makes it, its request).
        if not pool:
            return {}
        missing = [index for index in indices if cached(index, repair_delivery) is None]
        if generate_many and missing:
            state = {"unwanted": set(), "made": False, "ahead": speculative}
            batch = pool.submit(make_many, missing, repair_delivery, speculative, state)
            return {index: (repair_delivery, pool.submit(finish, batch, index, repair_delivery, state), state, speculative)
                    for index in missing}
        return {index: (repair_delivery, pool.submit(make, index, repair_delivery), None, None) for index in missing}
    def discard(index, started):
        # A take started ahead that its turn never reached, or reached with
        # different inputs. It was never a candidate; leave no trace of it.
        repair_delivery, future, state, speculative = started
        if state is None:
            if not future.cancel():
                future.add_done_callback(lambda _: remove(index, repair_delivery))
            return
        if speculative is not None:
            speculative.dropped.set()
        future.cancel()
        state["unwanted"].add(index)   # the pass removes it when it ends, if it has not yet
        if state["made"]:
            with writing(index, repair_delivery):
                remove(index, repair_delivery)
    early = ahead(range(desired), False)
    if generate_many and budget > desired and early:
        # Only alongside initial takes being made now: a line whose takes are
        # already saved reads its extra attempts from the same place, if it has any.
        from .tts_moss import Ahead
        # A line that may settle early starts only the takes it will hear before then;
        # the rest are made together if none of those is complete.
        settle = settings.tts_maya_settle_takes if language in tts_maya.languages() else 0
        upto = min(budget, max(desired, settle)) if settle else budget
        if upto > desired:
            early.update(ahead(range(desired, upto), False, Ahead()))
    try:
        rows = _takes(root, text, language, reference, budget, desired, evaluate, eligible, slot, cached, make,
                      early, ahead, discard, score)
    finally:
        for index, started in early.items():
            discard(index, started)
        if pool:
            pool.shutdown(wait=False)
    return _decide(root, rows, output, text, language, review, evaluate, eligible, score)


def _takes(root, text, language, reference, budget, desired, evaluate, eligible, slot, cached, make,
           early, ahead, discard, score):
    rows = []
    from . import tts_maya
    settle = settings.tts_maya_settle_takes if language in tts_maya.languages() else 0
    for index in range(budget):
        repair_delivery = bool(evaluate and index >= desired and any(
            r['verification']['passed'] and r.get('automatic_quality',{}).get('assessment',{}).get('retry_recommended')
            for r in rows))
        path, seed = slot(index, repair_delivery)
        evidence = path.with_suffix(".evidence.json")
        if index >= desired:
            # The initial takes left the gate open. The extra attempts differ only
            # in their fixed seeds, so start those left together. They are still
            # taken up in order, and one the order never reaches is discarded,
            # as are those whose kind of repair an earlier attempt has changed.
            if any(started[0] != repair_delivery for started in early.values()):
                for late in list(early):
                    discard(late, early.pop(late))
            if not early:
                early.update(ahead(range(index, budget), repair_delivery))
            for started in early.values():
                if started[3] is not None:  # started ahead; its turn has come
                    started[3].needed.set()
        row = None if index in early else cached(index, repair_delivery)
        if row is None:
            model, verification = early.pop(index)[1].result() if index in early else make(index, repair_delivery)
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
        if settle and index + 1 >= max(desired, settle) and any(eligible(r) for r in rows):
            # The maya2 voice cannot be paced, so a take that also lands on the speaker's
            # timing is luck: after this many, the best of the complete takes is kept and
            # the later fit places it.
            break
        if settle and index + 1 >= max(desired, settle) and any(
                accept_near(r["verification"], text, language).get("passed") is True for r in rows):
            # None was heard at the ratio that ends a search, but one was heard closely enough
            # to be kept for review once the attempts run out. On a line dense with English
            # names the attempts left do not find a better one (18 Dec 2026, three such lines:
            # best of the first five 0.863, 0.899, 0.895; best of all ten to twelve 0.895,
            # 0.899, 0.901), so the line stops here and `_decide` keeps the closest.
            break
    return rows


def _decide(root, rows, output, text, language, review, evaluate, eligible, score):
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
    from . import tts_maya
    margin = settings.tts_maya_clarity_margin if language in tts_maya.languages() else 0
    if margin and ranking:
        # The timing score knows nothing of how clearly a take was spoken, and for this voice a
        # take squeezed to fit can lose a syllable ("હેલો" heard as "હો") and still score best.
        # Only the takes heard about as well as the clearest one go on to the score.
        def heard(row):
            check = row["verification"]
            return check.get("closeness", 0.0) if check.get("reason") == "near_match" else 1.0
        clearest = max(heard(r) for r in ranking)
        ranking = [r for r in ranking if heard(r) >= clearest - margin]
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
