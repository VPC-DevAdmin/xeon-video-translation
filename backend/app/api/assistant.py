"""Plan-then-speak assistant turns.

`/assistant/respond` transcribes the utterance, generates the whole reply text
first (the renderer's head start makes that affordable), then streams XTTS
audio sentence by sentence as PCM16 24 kHz in NDJSON events. No audio files
cross between services. `/assistant/speak` synthesizes a given text the same
way (used for the prepared acknowledgement)."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..config import settings
from .. import llm
from ..pipeline.orchestrator import blocking_call, speech_lock
from ..pipeline import transcribe, tts

router = APIRouter(prefix="/assistant", tags=["assistant"])
log = logging.getLogger(__name__)

# Reply pieces are synthesized on every MOSS replica at once (one request per replica) and
# played in order: piece 2 is being made while piece 1 is said, so long answers start
# sooner and a retake no longer leaves the voice silent. Whisper and XTTS share one GPU
# in this process, so their calls take turns.
MOSS_URLS = [u.strip() for u in os.getenv("ASSISTANT_MOSS_URLS", "").split(",") if u.strip()]
MOSS_DOWN_SECONDS = 60.0
_LISTEN_LOCK = __import__("threading").Lock()
_XTTS_LOCK = __import__("threading").Lock()


class _MossPool:
    """Free MOSS replicas, one request each at a time; a replica that cannot be reached is
    skipped for MOSS_DOWN_SECONDS (a deployment with one replica keeps working)."""

    def __init__(self, urls: list[str]):
        import queue
        import threading
        self.urls = urls
        self.free: "queue.Queue[str]" = queue.Queue()
        for url in urls:
            self.free.put(url)
        self.down: dict[str, float] = {}
        self.lock = threading.Lock()

    def healthy(self) -> int:
        import time
        now = time.monotonic()
        return sum(1 for u in self.urls if self.down.get(u, 0.0) <= now)

    def acquire(self) -> str:
        import time
        tried = 0
        while True:
            url = self.free.get()
            if self.down.get(url, 0.0) <= time.monotonic() or tried >= len(self.urls):
                return url
            self.free.put(url)                      # down: let a healthy one come up
            tried += 1

    def release(self, url: str, failed: bool = False) -> None:
        import time
        if failed:
            with self.lock:
                self.down[url] = time.monotonic() + MOSS_DOWN_SECONDS
        self.free.put(url)


_MOSS_POOL: _MossPool | None = None


def _moss_pool() -> _MossPool:
    global _MOSS_POOL
    if _MOSS_POOL is None:
        _MOSS_POOL = _MossPool(MOSS_URLS or [settings.tts_moss_url, "http://tts-moss-2:8000"])
    return _MOSS_POOL
SAMPLE_RATE = 24000
MAX_TOKENS = int(os.getenv("ASSISTANT_MAX_TOKENS", "220"))
CHUNK_SAMPLES = int(os.getenv("ASSISTANT_TTS_CHUNK_SAMPLES", "12000"))   # 0.5 s per audio event
MATCH_THRESHOLD = float(os.getenv("ASSISTANT_TTS_MATCH", "0.9"))          # share of the sentence's words a take must carry
NEAR_MISS_MATCH = float(os.getenv("ASSISTANT_TTS_NEAR_MISS", "0.6"))     # used when no take reaches MATCH_THRESHOLD
SENTENCE_PAUSE = float(os.getenv("ASSISTANT_SENTENCE_PAUSE", "0.3"))       # silence after each speech unit (s); +0.2 after ? and !
# XTTS samples prosody/accent per call. Listening tests (Oct 20): on single sentences 0.7 /
# repetition penalty 5 / plain punctuation beat 0.55 / 10; on a six-sentence answer that
# was too upbeat and choppy, and 0.6 / top_p 0.7 with grouped sentences, "!" read as ".",
# and 0.3 s gaps was preferred. Accent drift is caught by STYLE_MIN. Retries step down
# by 0.1, never below 0.4.
TTS_TEMPERATURE = float(os.getenv("ASSISTANT_TTS_TEMPERATURE", "0.6"))
# XTTS's own default is 5; 10 over-penalizes repeated sound tokens and skews stress.
TTS_REPETITION_PENALTY = float(os.getenv("ASSISTANT_TTS_REPETITION_PENALTY", "5.0"))
TTS_TOP_P = float(os.getenv("ASSISTANT_TTS_TOP_P", "0.7"))              # XTTS default 0.85; lower narrows prosody
# Long answers: XTTS restarts its intonation at every call, so sentence-by-sentence
# synthesis sounds sing-song over several sentences. After the first sentence (kept alone
# so audio starts early), sentences are joined into calls of up to this many characters
# (XTTS's English limit is 250); 0 keeps one call per sentence.
TTS_GROUP_CHARS = int(os.getenv("ASSISTANT_TTS_GROUP_CHARS", "200"))
# Exclamation marks make XTTS cheerful and get the longer pause; 1 reads them as periods.
TTS_CALM = os.getenv("ASSISTANT_TTS_CALM", "1") == "1"
# A take whose speaking style (XTTS's own conditioning latent of the take) is less similar
# than this to the persona's conditioning is re-synthesized; 0 disables. Words are still
# checked first. If every take is below it, the most similar one is used.
STYLE_MIN = float(os.getenv("ASSISTANT_TTS_STYLE_MIN", "0.80"))
# Speech engines the assistant can switch between per turn. XTTS runs in this process;
# the others are the CUDA voice services (docker-compose.tts-quality.yml). They clone the
# persona's voice from a reference XTTS renders once, so every engine sounds like the
# same person.
ENGINES = ("xtts", "cosyvoice", "moss")
Engine = Literal["xtts", "cosyvoice", "moss"]
# The avatar renderer runs ~1.2x real time and needs speech to arrive steadily: one
# 300-char call left it idle ~10 s mid-reply, which it never recovered (stalls at the
# end of long MOSS answers). Two sentences alone, then calls of up to this many chars.
EXTERNAL_GROUP_CHARS = int(os.getenv("ASSISTANT_TTS_EXTERNAL_GROUP_CHARS", "0"))     # one sentence per call: grouped calls stopped early
EXTERNAL_SOLO_SENTENCES = 2
MOSS_PROFILE = os.getenv("ASSISTANT_MOSS_PROFILE", "steady")             # baseline | controlled | steady
REFERENCE_TEXT = ("Thanks for coming in today. Let me walk you through a few options, "
                  "and we can figure out together what will work best for you.")


class Turn(BaseModel):
    audio_path: str
    language: str = "en"
    voice: str | None = Field(None, max_length=100)
    persona_id: str | None = Field(None, pattern=r"^[0-9a-f]{32}$", description="cloned voice from /personas")
    history: list[dict[str, str]] = Field(default_factory=list, max_length=12)
    engine: Engine = "xtts"


class Speak(BaseModel):
    text: str = Field(..., min_length=1, max_length=800)
    language: str = "en"
    voice: str | None = Field(None, max_length=100)
    persona_id: str | None = Field(None, pattern=r"^[0-9a-f]{32}$")
    verify: bool = Field(True, description="check each sentence with the recognizer and re-synthesize a bad take")
    pause: float | None = Field(None, ge=0.0, le=3.0, description="silence after each sentence (s); default ASSISTANT_SENTENCE_PAUSE")
    engine: Engine = "xtts"


_UNITS = {"sq ft": "square feet", "cu ft": "cubic feet", "fl oz": "fluid ounces", "oz": "ounces", "gal": "gallons",
          "qt": "quarts", "pt": "pints", "lbs": "pounds", "lb": "pounds", "ft": "feet", "yd": "yards", "in": "inch"}
_UNIT_RE = re.compile(r"(\d(?:[\d.,/]*\d)?)\s*(sq ft|cu ft|fl oz|oz|gal|qt|pt|lbs|lb|ft|yd|in)\b(?!\s+stock)", re.I)
_ELECTRIC_RE = re.compile(r"(\d(?:[\d.]*\d)?)\s*(V|W|A|HP|CFM)\b")
_ELECTRIC = {"V": "volt", "W": "watt", "A": "amp", "HP": "horsepower", "CFM": "C F M"}


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _two_digits(n: int) -> str:
    return _ONES[n] if n < 20 else _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")


def _model_number(digits: str) -> str:
    """Digits of a model name the way people say them: 770 "seven seventy", 9680
    "ninety-six eighty", 5200 "fifty-two hundred", 9005 "ninety oh five", 4000 "four thousand"."""
    n = int(digits)
    if len(digits) == 3:
        head, tail = n // 100, n % 100
        return f"{_ONES[head]} hundred" if tail == 0 else f"{_ONES[head]} {'oh ' + _ONES[tail] if tail < 10 else _two_digits(tail)}"
    head, tail = n // 100, n % 100
    if n % 1000 == 0:
        return f"{_ONES[n // 1000]} thousand"
    if tail == 0:
        return f"{_two_digits(head)} hundred"
    return f"{_two_digits(head)} {'oh ' + _ONES[tail] if tail < 10 else _two_digits(tail)}"


# Product model codes: capital-letter prefix and three or four digits ("XE9680L", "R770",
# "GB300", "MI355X"), spoken letter by letter with the number in pairs.
# Letters and digits written together (or hyphenated): "RTX PRO 6000" is words, not a code.
_MODEL_RE = re.compile(r"\b([A-Z]{1,3})-?(\d{3,4})([A-Z]{0,2})\b")


_SUFFIX_MODEL_RE = re.compile(r"\b(\d{3,4})([A-UX-Z])\b")       # one letter, not W (watts) or V (volts)


def _model_words(match: re.Match) -> str:
    letters = " ".join(match.group(1)) + " " + _model_number(match.group(2))
    return letters + ("" if not match.group(3) else " " + " ".join(match.group(3)))


# Capitalized words in product names that are said as words, not letters: NVIDIA "RTX PRO
# 6000", "MAX", "ULTRA". Real acronyms (RTX, GPU, XPS, NVMe) are left to be spelled out.
_CAPS_WORDS = {"PRO", "MAX", "PLUS", "ULTRA", "MINI", "PREMIUM", "ELITE", "PRIME", "EDGE", "SPARK", "EDITION",
               "SERVER", "STATION", "BLACKWELL", "GRACE", "HOPPER", "RUBIN", "VERA", "INSTINCT", "SMART", "CORE"}
# Processor and accelerator series numbers are said like model numbers ("Epic ninety oh five").
_SERIES_RE = re.compile(r"\b(Epic|Ryzen|Threadripper|Instinct|Xeon|Ultra)\s+(\d{3,4})\b")
_CAPS_RE = re.compile(r"\b(" + "|".join(sorted(_CAPS_WORDS)) + r")\b")


def spoken_units(text: str) -> str:
    """Catalog shorthand as it is said: "17.5 oz" -> "17.5 ounces", "20V" -> "20 volt",
    "&" -> "and". Applied to what TTS reads and to what the recognizer heard, so both
    sides of the speech check spell it the same way."""
    text = _UNIT_RE.sub(lambda m: f"{m.group(1)} {_UNITS[m.group(2).lower()]}", text)
    text = _ELECTRIC_RE.sub(lambda m: f"{m.group(1)} {_ELECTRIC[m.group(2)]}", text)
    text = re.sub(r"\b(\d+)\s*[x\u00d7]\s*(\d+)\b", r"\1 by \2", text)              # "6x6" -> "6 by 6"
    text = re.sub(r"\b(inch|feet|yards)\s+[x\u00d7]\s+(\d)", r"\1 by \2", text)       # "1.88 inch x 300 feet"
    text = re.sub(r"\$(\d+)\.(\d\d)\b", lambda m: f"{m.group(1)} dollars {int(m.group(2))} cents"
                  if int(m.group(2)) else f"{m.group(1)} dollars", text)               # "$6.48" -> "6 dollars 48 cents"
    text = re.sub(r"\$(\d+)\b", r"\1 dollars", text)
    text = _CAPS_RE.sub(lambda m: m.group(1).capitalize(), text)                         # "PRO" -> "Pro"
    text = re.sub(r"\bEPYC\b", "Epic", text)                                           # AMD's name, said "epic"
    text = _SERIES_RE.sub(lambda m: f"{m.group(1)} {_model_number(m.group(2))}", text)    # "EPYC 9005" -> "ninety oh five"
    text = re.sub(r"\b(\d{1,2}):1\b", r"\1 to 1", text)                                 # "6:1" data reduction
    text = _MODEL_RE.sub(_model_words, text)
    text = _SUFFIX_MODEL_RE.sub(lambda m: f"{_model_number(m.group(1))} {m.group(2)}", text)   # "5200T"
    return re.sub(r"\s*&\s*", " and ", text)


def respell(text: str, pronunciations: dict | None) -> str:
    """Names the voice models misread, written as they are said: a persona's
    {"Seamus": "Shaymus"} makes every engine say "Shay-mus" while the transcript and
    the page keep the real spelling."""
    for word, said in (pronunciations or {}).items():
        if isinstance(word, str) and isinstance(said, str) and word.strip() and said.strip():
            text = re.sub(rf"\b{re.escape(word.strip())}\b", said.strip(), text, flags=re.I)
    return text


def _name_tokens(pronunciations: dict | None) -> dict[str, list[str]]:
    """Respelled name token -> what the recognizer may write for it (the real spelling
    first): "shaymus" -> ["seamus", "shaymus"]."""
    from .personas import normalize_words as norm
    out: dict[str, list[str]] = {}
    for word, said in (pronunciations or {}).items():
        for real, spoken in zip(norm(str(word)), norm(str(said))):
            out.setdefault(spoken, [real, spoken])
    return out


def speakable(text: str) -> str:
    """Text as XTTS should read it: typographic quotes made plain, dashes as commas.
    XTTS reads an em dash as an abrupt stop and stresses the word after it."""
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = spoken_units(re.sub(r"\s*[\u2014\u2013]\s*", ", ", text))
    return text.replace("!", ".") if TTS_CALM else text


FIRST_UNIT_CHARS = int(os.getenv("ASSISTANT_TTS_FIRST_UNIT_CHARS", "90"))


LONG_UNIT_CHARS = int(os.getenv("ASSISTANT_TTS_LONG_UNIT_CHARS", "150"))


def _split_long(sentences: list[str], limit: int = LONG_UNIT_CHARS) -> list[str]:
    """Sentences over `limit` characters cut at commas into pieces of at most that length:
    MOSS stopped partway through a 180-character list of specs, twice."""
    out = []
    for sentence in sentences:
        while len(sentence) > limit:
            cut = sentence.rfind(", ", 40, limit)
            if cut < 0:
                break
            out.append(sentence[:cut + 1])
            sentence = sentence[cut + 2:]
        out.append(sentence)
    return out


def _quick_start(sentences: list[str]) -> list[str]:
    """Split a long first sentence at its first comma past 30 characters: the reply cannot
    start until the first call is synthesized and checked (~4 s for a 170-character MOSS
    sentence), and a clause is a natural place to breathe."""
    if not sentences or len(sentences[0]) <= FIRST_UNIT_CHARS:
        return sentences
    first = sentences[0]
    cut = first.find(", ", 30)
    if cut < 0 or len(first) - cut < 25:
        return sentences
    return [first[:cut + 1], first[cut + 2:]] + sentences[1:]


def speech_units(sentences: list[str], group_chars: int, solo: int = 1) -> list[str]:
    """What each TTS call says: the first `solo` sentences alone (a long first one split
    at a clause), then consecutive sentences joined up to `group_chars` (0: one per call)."""
    sentences = _quick_start(_split_long(sentences))
    if group_chars <= 0 or len(sentences) <= solo + 1:
        return sentences
    units = list(sentences[:solo])
    for sentence in sentences[solo:]:
        if len(units) > solo and len(units[-1]) + 1 + len(sentence) <= min(group_chars, LONG_UNIT_CHARS):
            units[-1] = f"{units[-1]} {sentence}"
        else:
            units.append(sentence)
    return units


def split_sentences(text: str, max_len: int = 220) -> list[str]:
    """Sentence units for TTS; long run-ons are cut at clause punctuation."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?。！？])\s+", text.strip()) if p.strip()]
    out: list[str] = []
    for part in parts:
        while len(part) > max_len:
            cut = max(part.rfind(c, 0, max_len) for c in ",;:，；")
            if cut < 40:
                cut = max_len
            out.append(part[:cut + 1].strip())
            part = part[cut + 1:].strip()
        if part:
            out.append(part)
    merged: list[str] = []
    for part in out:
        if merged and (len(merged[-1]) < 25 or len(part) < 25) and len(merged[-1]) + len(part) <= max_len:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def pcm_event(audio, sentence_id: int, final: bool, text: str) -> dict:
    import numpy as np
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16).tobytes()
    return {"type": "audio", "pcm_b64": base64.b64encode(pcm).decode(), "sample_rate": SAMPLE_RATE,
            "samples": int(len(clipped)), "sentence_id": sentence_id, "final": final, "text": text}


def _stock_conditioning(model, voice=None):
    speakers = model.speaker_manager.speakers
    name = voice or os.getenv("AVATAR_SPEAKER") or next(iter(speakers))
    if name not in speakers:
        raise RuntimeError("voice is not a bundled XTTS speaker")
    return speakers[name]


def _speaker(voice, persona_id=None):
    model = tts._get_xtts().synthesizer.tts_model
    if persona_id:
        from . import personas
        return model, personas.conditioning(persona_id)
    return model, _stock_conditioning(model, voice)


def _synthesize(model, conditioning, text: str, language: str):
    """Yield float32 24 kHz arrays of about CHUNK_SAMPLES as XTTS streams them."""
    import numpy as np
    import torch

    stream = model.inference_stream(text, tts.XTTS_LANG_CODES[language], conditioning["gpt_cond_latent"],
                                    conditioning["speaker_embedding"], stream_chunk_size=20)
    pending, length = [], 0
    while True:
        with torch.inference_mode():
            chunk = next(stream, None)
            if chunk is not None:
                chunk = chunk.detach().float().cpu().numpy().reshape(-1)
        if chunk is not None:
            pending.append(chunk)
            length += len(chunk)
        if length >= CHUNK_SAMPLES or (chunk is None and length):
            yield np.concatenate(pending)
            pending, length = [], 0
        if chunk is None:
            return


# Spellings the recognizer and the script may legitimately disagree on. Each side is
# mapped to one canonical token sequence before alignment so a take is not rejected
# (and re-synthesized) for saying "I'm" where the text says "I am".
_CANON = {
    "i'm": ["i", "am"], "you're": ["you", "are"], "we're": ["we", "are"], "they're": ["they", "are"], "it's": ["it", "is"],
    "that's": ["that", "is"], "here's": ["here", "is"], "there's": ["there", "is"], "what's": ["what", "is"], "let's": ["let", "us"],
    "i've": ["i", "have"], "we've": ["we", "have"], "i'll": ["i", "will"], "we'll": ["we", "will"], "i'd": ["i", "would"],
    "don't": ["do", "not"], "doesn't": ["does", "not"], "didn't": ["did", "not"], "can't": ["can", "not"], "cannot": ["can", "not"],
    "won't": ["will", "not"], "isn't": ["is", "not"], "aren't": ["are", "not"], "wasn't": ["was", "not"],
    "oz": ["ounces"], "ounce": ["ounces"], "lb": ["pounds"], "lbs": ["pounds"], "pound": ["pounds"], "gal": ["gallons"],
    "gallon": ["gallons"], "qt": ["quarts"], "quart": ["quarts"], "ft": ["feet"], "foot": ["feet"], "inches": ["inch"],
    "alright": ["all", "right"], "okay": ["ok"], "mm-hmm": ["hmm"], "mmhmm": ["hmm"], "mhm": ["hmm"], "mmm": ["hmm"], "mm": ["hmm"],
    "hm": ["hmm"], "uh-huh": ["hmm"], "um": ["hmm"], "uh": ["hmm"], "gonna": ["going", "to"], "wanna": ["want", "to"],
}


def canon(tokens):
    """Normalized tokens with contractions expanded and interjections unified; a run of
    interjections ("mm-hmm" tokenizes as "mm", "hmm") counts once."""
    out = []
    for token in tokens:
        for mapped in _CANON.get(token, [token]):
            if mapped == "hmm" and out and out[-1] == "hmm":
                continue
            out.append(mapped)
    return out


_NUMBER_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
                    "hundred thousand point half quarter".split())


def _is_number(token: str) -> bool:
    return token.isdigit() or token in _NUMBER_WORDS or all(part in _NUMBER_WORDS for part in token.split("-"))


_CURRENCY = {"dollar", "dollars", "cent", "cents"}


def _collapse_numbers(target: list[str], heard: list[tuple]) -> tuple[list[str], list[tuple]]:
    """A run of number words or digits is one token "#" on both sides: the voice says
    "seven ninety seven", the recognizer writes "797" (or "7.97", "seven-ninety-seven").
    Currency words go too: "$6.48" arrives as "$6" ".48" with no "cents" to match."""
    target = [t for t in target if t not in _CURRENCY]
    heard = [h for h in heard if h[0] not in _CURRENCY]
    out_t: list[str] = []
    for token in target:
        if _is_number(token):
            if not out_t or out_t[-1] != "#":
                out_t.append("#")
        else:
            out_t.append(token)
    out_h: list[tuple] = []
    for token, start, end in heard:
        if _is_number(token):
            if out_h and out_h[-1][0] == "#":
                out_h[-1] = ("#", out_h[-1][1], end)
                continue
            out_h.append(("#", start, end))
        else:
            out_h.append((token, start, end))
    return out_t, out_h


def _join_compounds(target: list[str], heard: list[tuple]) -> tuple[list[str], list[tuple]]:
    """Write compounds one way on both sides: the recognizer hears "lawn mower" as
    "lawnmower" (and the reverse), which otherwise reads as a missing word."""
    heard_words = {h[0] for h in heard}
    joined, i = [], 0
    while i < len(target):
        if i + 1 < len(target) and target[i] + target[i + 1] in heard_words:
            joined.append(target[i] + target[i + 1]); i += 2
        else:
            joined.append(target[i]); i += 1
    wanted, merged, i = set(joined), [], 0
    while i < len(heard):
        if i + 1 < len(heard) and heard[i][0] + heard[i + 1][0] in wanted and heard[i][0] not in wanted:
            merged.append((heard[i][0] + heard[i + 1][0], heard[i][1], heard[i + 1][2])); i += 2
        else:
            merged.append(heard[i]); i += 1
    return joined, merged


_CONNECTIVES = {"or", "and", "so", "but", "the", "a", "an", "to", "of", "in", "on", "for", "if", "then", "with", "it"}


def _aligned_span(sentence: str, words, names: dict[str, list[str]] | None = None):
    """(matched ratio, first word start, last word end) of the sentence inside the
    recognized words; babble before or after the sentence falls outside the span.
    `names` (_name_tokens): a respelled name is heard as its real spelling ("Seamus" for
    "Shaymus") or another spelling of the same sound ("Shamus"); both count as said."""
    import difflib
    from .personas import normalize_words as norm

    target = canon(norm(spoken_units(sentence)))
    heard = []
    for w in words:
        for token in canon(norm(spoken_units(w.text if hasattr(w, "text") else w.word))):
            heard.append(([token], w.start, w.end))
    heard = [(h[0][0], h[1], h[2]) for h in heard if h[0] and h[1] is not None and h[2] is not None]
    for spoken, spellings in (names or {}).items():
        if spoken in target:
            heard = [(spoken if t in spellings or any(difflib.SequenceMatcher(a=t, b=x).ratio() >= 0.7 for x in spellings) else t, a, b)
                     for t, a, b in heard]
    target, heard = _join_compounds(target, heard)
    target, heard = _collapse_numbers(target, heard)
    if not target or not heard:
        return 0.0, None, None
    matcher = difflib.SequenceMatcher(a=target, b=[h[0] for h in heard], autojunk=False)
    blocks = [b for b in matcher.get_matching_blocks() if b.size]
    if not blocks:
        # Nothing of the sentence was heard: the span of whatever speech there was,
        # so a caller that has to keep the take at least drops the silence around it.
        return 0.0, float(heard[0][1]), float(heard[-1][2])
    # Penalize repetitions/insertions inside the spoken sentence as well as missing
    # words. Prefix/suffix babble can be trimmed; internal babble cannot.
    count = sum(b.size for b in blocks)
    span = blocks[-1].b + blocks[-1].size - blocks[0].b
    matched = min(count / len(target), count / span)
    first_b, last_b = blocks[0].b, blocks[-1].b + blocks[-1].size - 1
    # A long sentence whose first or last word was heard as a sound-alike ("try Raid" as
    # "Tri-Raid") still starts and ends where it should: keep that word's audio.
    sounds_alike = lambda a, b: difflib.SequenceMatcher(a=a, b=b).ratio() >= 0.5  # noqa: E731
    # A leading connective heard as another short word ("or up to 16" as "were up to 16")
    # is the recognizer, not the voice: the rest of the sentence is all there.
    connective = lambda a, b: a in _CONNECTIVES and len(b) <= 5  # noqa: E731
    if blocks[0].a == 1 and first_b >= 1 and ((len(target) >= 8 and sounds_alike(target[0], heard[first_b - 1][0]))
                                             or (len(target) >= 4 and connective(target[0], heard[first_b - 1][0]))):
        first_b -= 1
        count += 1                         # the word was said; only its spelling differs
    elif blocks[0].a == 1 and target[0] == "hmm" and len(target) >= 3:
        count += 1                         # a soft "Hmm," the recognizer leaves out
    elif blocks[0].a != 0:
        matched = 0.0  # never accept a take that drops the beginning
    end_a = blocks[-1].a + blocks[-1].size
    if end_a == len(target) - 1 and last_b + 1 < len(heard) and len(target) >= 8 and sounds_alike(target[-1], heard[last_b + 1][0]):
        last_b += 1
        count += 1
    elif end_a != len(target):
        matched = 0.0  # ...or its ending
    if matched:
        matched = min(count / len(target), count / (last_b - first_b + 1))
    return matched, float(heard[first_b][1]), float(heard[last_b][2])


PAUSE_MID = float(os.getenv("ASSISTANT_TTS_PAUSE_MID", "0.25"))       # longest silence kept between words of a phrase (s); natural pauses stay
PAUSE_PUNCT = float(os.getenv("ASSISTANT_TTS_PAUSE_PUNCT", "0.6"))    # ...after a comma or full stop
PAUSE_DEPTH = float(os.getenv("ASSISTANT_TTS_PAUSE_DEPTH", "26"))     # dB under the speech level that counts as a pause


def _tighten_pauses(audio, words, offset: float = 0.0):
    """The take with its overlong silences shortened: MOSS's calm delivery leaves 0.3-0.9 s
    gaps inside phrases ("How ... can I help?", "uses ... Intel"), which sound like the
    voice lost its place. Silence (30 dB under the take's speech level) longer than
    PAUSE_MID inside a phrase, or PAUSE_PUNCT after punctuation, is cut down to that
    length from its middle with short crossfades; speech is untouched, and the face,
    rendered from this audio, follows the tighter timing. `words` carry times in the
    original take, `offset` is where `audio` starts in it. Returns (audio, seconds removed)."""
    import numpy as np
    block = SAMPLE_RATE // 100
    n = len(audio) // block
    timed = [w for w in words if w.start is not None and w.end is not None]
    if n < 5 or not timed:
        return audio, 0.0
    db = 20 * np.log10(np.sqrt(np.mean(audio[: n * block].astype(np.float64).reshape(n, block) ** 2, axis=1)) + 1e-9)
    quiet = db < np.percentile(db, 90) - PAUSE_DEPTH
    first_word, last_word = float(timed[0].start) - offset, float(timed[-1].end) - offset
    cuts = []                                            # (start sample, end sample) to remove
    i = 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        at, gap = i / 100, (j - i) / 100
        if first_word < at and (j / 100) < last_word:    # inside the speech, not its edges
            before = [w for w in timed if float(w.start) - offset < at]
            word = str(before[-1].text).strip() if before else ""
            keep = PAUSE_PUNCT if word.endswith((",", ".", ";", ":", "?", "!")) else PAUSE_MID
            if gap > keep:
                middle = (i + j) * block // 2
                half = int((gap - keep) * SAMPLE_RATE / 2)
                cuts.append((middle - half, middle + half))
        i = j
    if not cuts:
        return audio, 0.0
    fade = int(0.01 * SAMPLE_RATE)
    pieces, cursor = [], 0
    out = np.asarray(audio, dtype=np.float32)
    for a, b in cuts:
        head, tail = out[cursor:a].copy(), out[b:b + fade].copy()
        if len(head) >= fade and len(tail) == fade:
            ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            head[-fade:] = head[-fade:] * ramp + tail * (1 - ramp)
            cursor = b + fade
        else:
            cursor = b
        pieces.append(head)
    pieces.append(out[cursor:])
    removed = sum(b - a for a, b in cuts) / SAMPLE_RATE
    return np.concatenate(pieces), round(removed, 2)


def _breath_trim(audio, first: float, last: float) -> tuple[int, int]:
    """Sample range of the take: the words with room for their soft edges (Whisper puts
    the first start late and the last end early), but stopping at the first quiet point
    after the last word and starting after the last quiet point before the first. A
    breath taken after "...cores each." is a sound the face renderer animates as a wide
    open mouth."""
    import numpy as np
    block = SAMPLE_RATE // 100                                     # 10 ms
    lo, hi = max(0, int((first - 0.3) * SAMPLE_RATE)), min(len(audio), int((last + 0.35) * SAMPLE_RATE))

    def level(i):
        seg = audio[i: i + block]
        return 20 * np.log10(float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) + 1e-9) if len(seg) else -120.0
    end = hi
    for i in range(int((last + 0.06) * SAMPLE_RATE), hi - 3 * block, block):
        if all(level(i + k * block) < -48 for k in range(3)):           # 30 ms of near silence
            end = i + block
            break
    start = lo
    for i in range(int((first - 0.06) * SAMPLE_RATE) - 3 * block, lo, -block):
        if all(level(i + k * block) < -48 for k in range(3)):
            start = i + 2 * block
            break
    return max(0, start), min(len(audio), max(end, start + block))


def _spoken_chars(sentence: str) -> int:
    """Length of a sentence as it is said, for the take's time limit: an acronym is said
    letter by letter ("RTX", "GPUs": about three characters a letter) and digits as words
    ("6000" is "six thousand"). Counting written characters gave dense technical lines
    too little time, and a slow, calm voice was rejected for saying them correctly."""
    text = spoken_units(sentence)
    text = re.sub(r"\b[A-Z]{2,4}(?=s?\b)", lambda m: "x" * (3 * len(m.group(0))), text)
    text = re.sub(r"\d", "xxxx", text)
    return len(text)


def _verified_sentence(model, conditioning, sentence: str, language: str, attempts: int = 3, fallback_conditioning=None,
                       synth=None, names: dict[str, list[str]] | None = None):
    """Synthesize one sentence and keep a take whose recognized words are the sentence,
    cut to the span of those words. Cloned voices babble before or after the text,
    especially on short sentences; the cut removes it and a take that still does not
    carry the words is re-synthesized. When every take fails and a stock voice is
    explicitly given, the sentence may be retried in that voice. Otherwise failed
    verification stops the turn instead of publishing the least-bad take.
    `synth(attempt)` replaces XTTS with another engine (float32 at SAMPLE_RATE); the style
    gate is XTTS's own latent, so it applies to XTTS takes only.
    Returns (audio, matched ratio, heard, takes, used_fallback_voice, style similarity or None)."""
    import tempfile
    import numpy as np
    import soundfile as sf
    import torch

    expected = 0.09 * _spoken_chars(sentence) + 1.5
    styled = None                                   # best (style, result) among takes that carried the words
    near = None                                     # best (match, result) among takes that missed the threshold
    for attempt in range(attempts):
        if synth is not None:
            audio = np.asarray(synth(attempt), dtype=np.float32)
        else:
            with _XTTS_LOCK, torch.inference_mode():
                result = model.inference(sentence, tts.XTTS_LANG_CODES[language], conditioning["gpt_cond_latent"],
                                         conditioning["speaker_embedding"], temperature=max(0.4, TTS_TEMPERATURE - 0.1 * attempt),
                                         repetition_penalty=TTS_REPETITION_PENALTY, top_p=TTS_TOP_P)
            audio = np.asarray(result["wav"], dtype=np.float32)
        if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            log.warning("tts take %d rejected: invalid waveform", attempt + 1)
            continue
        with tempfile.TemporaryDirectory(prefix="speak-") as directory:
            wav = Path(directory) / "take.wav"
            sf.write(str(wav), audio, SAMPLE_RATE)
            with _LISTEN_LOCK:
                transcript = transcribe.transcribe(wav, wav.with_suffix(".json"), language)
            words = [w for seg in transcript.segments for w in seg.words]
            matched, first, last = _aligned_span(sentence, words, names)
            if matched < MATCH_THRESHOLD:
                # Brand names can come back as sound-alikes ("Radant" for "Raid Ant"): listen
                # again with the expected words as hotwords. Not the first pass: with that
                # hint Whisper sometimes hallucinates ("Thank you for watching.") over clear
                # speech. Keep whichever reading matches; babble still fails both.
                with _LISTEN_LOCK:
                    hinted = transcribe.transcribe(wav, wav.with_suffix(".hint.json"), language, hotwords=sentence)
                hinted_words = [w for seg in hinted.segments for w in seg.words]
                again = _aligned_span(sentence, hinted_words, names)
                if again[0] > matched:
                    transcript, words, (matched, first, last) = hinted, hinted_words, again
            style = None if synth is not None else _style_similarity(model, conditioning, wav)
        heard = transcript.text.strip()
        if first is not None:
            # Whisper places the first word's start late and the last word's end early
            # (initial consonants and final releases); pad so no word is clipped.
            start, end = _breath_trim(audio, first, last)
            cut = audio[start:end]
        else:
            cut = audio
        if first is not None:
            cut, tightened = _tighten_pauses(cut, words, start / SAMPLE_RATE)
            if tightened:
                log.info("tts take %d: %.2fs of mid-phrase silence removed: %r", attempt + 1, tightened, sentence[:60])
        if matched >= MATCH_THRESHOLD and len(cut) / SAMPLE_RATE <= expected:
            if style is None or style >= STYLE_MIN:
                return cut, matched, heard, attempt + 1, False, style
            log.warning("tts take %d rejected (style %.3f < %.2f): %r", attempt + 1, style, STYLE_MIN, sentence[:60])
            if styled is None or style > styled[0]:
                styled = (style, (cut, matched, heard))
            continue
        log.warning("tts take %d rejected (match %.2f, %.1fs, limit %.1fs): wanted %r heard %r", attempt + 1, matched,
                    len(cut) / SAMPLE_RATE, expected, sentence[:120], heard[:120])
        if len(cut) / SAMPLE_RATE <= expected and (near is None or matched > near[0]):
            near = (matched, (cut, matched, heard, style))
    if styled is not None:
        # The words were right every time; only the style gate failed. Use the closest take.
        cut, matched, heard = styled[1]
        return cut, matched, heard, attempts, False, styled[0]
    if near is not None and near[0] >= NEAR_MISS_MATCH:
        # Saying the closest take beats going silent mid-answer (the recognizer, not the
        # voice, is usually what missed: brand names, sound-alikes).
        cut, matched, heard, style = near[1]
        log.warning("tts: using closest take (match %.2f) for %r", matched, sentence[:60])
        return cut, matched, heard, attempts, False, style
    if fallback_conditioning is not None:
        log.warning("tts: %d cloned takes failed for %r; saying it in the stock voice", attempts, sentence[:60])
        audio, matched, heard, takes, _, style = _verified_sentence(model, fallback_conditioning, sentence, language, attempts=1,
                                                                    names=names)
        return audio, matched, heard, attempts + takes, True, style
    raise RuntimeError("Speech quality check failed. Please try again; the selected voice was preserved.")


def _style_similarity(model, conditioning, wav_path) -> float | None:
    """Cosine similarity of a take's XTTS style latent (mean over its 32 perceiver tokens)
    to the persona's. Accent and delivery drift show up here; the words do not."""
    if not STYLE_MIN or not hasattr(model, "get_conditioning_latents"):
        return None
    import torch
    reference = conditioning.get("gpt_cond_latent")
    if not torch.is_tensor(reference):
        return None
    with _XTTS_LOCK, torch.inference_mode():
        latent, _ = model.get_conditioning_latents(audio_path=[str(wav_path)])
    a, b = latent.mean(1).flatten().float().cpu(), reference.mean(1).flatten().float().cpu()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def with_pause(audio, sentence: str, pause: float | None = None):
    """The sentence's audio with a short fade at its end and the pause a speaker leaves
    before the next sentence. Sentences are synthesized one by one; without this they
    run together and sound like clips butted end to end. A caller that adds its own
    silence (the assistant's filler clips render a silent tail) passes `pause=0`."""
    import numpy as np
    audio = np.asarray(audio, dtype=np.float32)
    fade = min(len(audio), int(0.02 * SAMPLE_RATE))
    if fade:
        audio = audio.copy()
        audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    if pause is None:
        pause = SENTENCE_PAUSE + (0.2 if sentence.rstrip().endswith(("?", "!", "？", "！")) else 0.0)
    return np.concatenate([audio, np.zeros(int(pause * SAMPLE_RATE), np.float32)])


def _engine_reference(model, conditioning, voice, persona_id, language: str) -> tuple[Path, str]:
    """A recording of the session voice for the cloning engines, and its transcript. A
    persona recorded from a real person uses their own speech (personas.engine_reference):
    cloning a clone copies XTTS's version of the voice, not theirs. Stock voices have no
    recording, so XTTS renders one once (verified like any reply), cached by voice."""
    import hashlib
    import numpy as np
    import soundfile as sf

    if persona_id:
        from . import personas
        recorded = personas.engine_reference(persona_id)
        if recorded:
            return recorded
    key = hashlib.sha256(json.dumps([voice, persona_id, language, REFERENCE_TEXT, TTS_TEMPERATURE, TTS_TOP_P]).encode())
    if persona_id:
        from . import personas
        directory = personas.ROOT / persona_id
        voice_file = directory / "voice.pt"
        if voice_file.exists():
            key.update(voice_file.read_bytes())
    else:
        directory = settings.job_artifacts_dir / "assistant-voices"
    path = directory / f"engine-reference-{key.hexdigest()[:12]}.wav"
    if path.exists():
        return path, REFERENCE_TEXT
    directory.mkdir(parents=True, exist_ok=True)
    parts = []
    for sentence in split_sentences(REFERENCE_TEXT):
        audio, *_ = _verified_sentence(model, conditioning, sentence, language)
        parts.append(with_pause(audio, sentence, 0.3))
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), np.concatenate(parts), SAMPLE_RATE)
    tmp.rename(path)
    return path, REFERENCE_TEXT


def _moss(text: str, language: str, reference: Path, out: Path, seed: int) -> None:
    """MOSS service call with its decoding profile (the pipeline client predates it)."""
    import urllib.error
    import urllib.request
    payload = {"text": text, "language": language, "reference_path": str(reference), "output_path": str(out),
               "seed": seed, "decoding_profile": MOSS_PROFILE}
    pool = _moss_pool()
    for attempt in range(2):                        # an unreachable replica: once more on another
        url = pool.acquire()
        request = urllib.request.Request(url.rstrip("/") + "/synthesize", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=settings.tts_moss_timeout_seconds) as response:
                result = json.load(response)
            pool.release(url)
            break
        except urllib.error.HTTPError as exc:
            pool.release(url)
            raise RuntimeError(f"MOSS CUDA service rejected speech: {exc.read().decode()[:500]}") from exc
        except (OSError, ValueError) as exc:
            pool.release(url, failed=True)
            if attempt or pool.healthy() == 0:
                raise RuntimeError(f"MOSS CUDA service unavailable: {exc}") from exc
            log.warning("MOSS replica %s unreachable (%s); using another", url, exc)
    if result.get("status") != "ok" or result.get("output_path") != str(out) or not out.is_file():
        raise RuntimeError("MOSS returned no speech")


def _external_synth(engine: str, text: str, language: str, reference: tuple[Path, str]):
    """A synth(attempt) for _verified_sentence that calls a CUDA voice service."""
    import uuid
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    reference_path, reference_text = reference

    def take(attempt: int):
        out = settings.job_artifacts_dir / "assistant-tts" / f"{uuid.uuid4().hex}.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            if engine == "cosyvoice":
                from ..pipeline import tts_cosyvoice
                tts_cosyvoice.synthesize(text, language, reference_path, out, conditioning="in_context",
                                         reference_text=reference_text, seed=1000 + attempt)
            else:
                _moss(text, language, reference_path, out, seed=1000 + attempt)
            audio, rate = sf.read(str(out), dtype="float32", always_2d=True)
        finally:
            out.unlink(missing_ok=True)
        audio = audio.mean(1)
        if rate != SAMPLE_RATE:
            audio = AF.resample(torch.from_numpy(audio), rate, SAMPLE_RATE).numpy()
        return audio
    return take


def _speak_events(text: str, language: str, voice, persona_id=None, verify: bool = True, pause: float | None = None,
                  engine: str = "xtts"):
    import numpy as np
    model, conditioning = _speaker(voice, persona_id)
    stock = None
    if persona_id and os.getenv("ASSISTANT_ALLOW_STOCK_FALLBACK", "0") == "1":
        try:
            stock = _stock_conditioning(model)       # a cloned voice that will not carry the words falls back to this
        except RuntimeError:
            stock = None
    external = engine != "xtts"
    reference = _engine_reference(model, conditioning, voice, persona_id, language) if external else None
    pronunciations = _persona(persona_id).get("pronunciations") if persona_id else None
    names = _name_tokens(pronunciations)
    text = respell(text, pronunciations)
    unspell = lambda said: respell(said, {v: k for k, v in (pronunciations or {}).items()  # noqa: E731
                                          if isinstance(k, str) and isinstance(v, str)})
    sentences = (speech_units(split_sentences(speakable(text)), EXTERNAL_GROUP_CHARS, EXTERNAL_SOLO_SENTENCES) if external
                 else speech_units(split_sentences(speakable(text)), TTS_GROUP_CHARS))
    def say(piece: str, use_engine: bool = True):
        """Verified audio for `piece`: the chosen engine, else XTTS in the same voice, else
        each of its sentences on its own (models stop early on multi-sentence calls), and
        only a single sentence nobody could say is left out. Yields (text, result)."""
        attempts = []
        if external and use_engine:
            attempts.append((_external_synth(engine, piece, language, reference), 2, None))
        attempts.append((None, 2 if external else 3, None if external else stock))
        for synth, tries, fallback_conditioning in attempts:
            try:
                result = _verified_sentence(model, conditioning, piece, language, attempts=tries,
                                            fallback_conditioning=fallback_conditioning, synth=synth, names=names)
                if synth is None and external:
                    result = result[:4] + (True,) + result[5:]          # said by XTTS instead of the engine
                yield piece, result
                return
            except RuntimeError:
                log.warning("tts: %s could not say %r", engine if synth is not None else "xtts", piece[:60])
        parts = [p for p in re.split(r"(?<=[.!?])\s+", piece.strip()) if p]
        if len(parts) < 2 and len(piece) > 50:
            # One sentence the models keep ending early ("...ants and roaches" and then
            # stop): say it as two clauses, split at the comma or "and" nearest its middle.
            cuts = [m.start() for m in re.finditer(r", | and ", piece) if 20 <= m.start() <= len(piece) - 20]
            if cuts:
                cut = min(cuts, key=lambda c: abs(c - len(piece) / 2))
                head, tail = piece[:cut].rstrip(" ,"), piece[cut:].lstrip(", ")
                parts = [head + ",", tail]
        if len(parts) > 1:
            for part in parts:
                yield from say(part, use_engine)
            return
        log.warning("tts: skipping %r: no engine could say it", piece[:60])

    def made(units):
        """(sentence, result) lists per unit, in order. With several MOSS replicas the units
        are made concurrently (one in flight per replica) and handed over in order; a
        closed stream (barge-in) cancels the ones not started."""
        workers = _moss_pool().healthy() if engine == "moss" else 1
        if workers < 2 or len(units) < 2:
            for unit in units:
                yield list(say(unit))
            return
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="speak")
        futures = [pool.submit(lambda u=unit: list(say(u))) for unit in units]
        try:
            for future in futures:
                yield future.result()
        finally:
            for future in futures:
                future.cancel()
            pool.shutdown(wait=False)

    sentence_id = 0
    if verify or external:
        for made_unit in made(sentences):
            for sentence, (audio, match, heard, takes, fallback, style) in made_unit:
                audio = with_pause(audio, sentence, pause)
                chunks = [audio[i: i + CHUNK_SAMPLES] for i in range(0, len(audio), CHUNK_SAMPLES)] or [np.zeros(0, np.float32)]
                for index, chunk in enumerate(chunks):
                    event = pcm_event(chunk, sentence_id, index == len(chunks) - 1, unspell(sentence))
                    if index == len(chunks) - 1:
                        event.update(verified_match=match, takes=takes, fallback=fallback, seconds=round(len(audio) / SAMPLE_RATE, 2),
                                     engine=engine, style_similarity=None if style is None else round(style, 4))
                    yield event
                sentence_id += 1
    else:
        for unit in sentences:
            chunks = list(_synthesize(model, conditioning, unit, language))
            if chunks:
                chunks[-1] = with_pause(chunks[-1], unit, pause)
            for index, audio in enumerate(chunks):
                yield pcm_event(audio, sentence_id, index == len(chunks) - 1, unit)
            sentence_id += 1

STYLE_RULES = (
    "Talk the way you would face to face: plain spoken sentences, no markdown, lists, line breaks, "
    "emojis or symbols, and say numbers and units the way you would aloud. Keep it short: two or three "
    "sentences, never more than four. For a project with many steps, give the few that matter most and offer to walk "
    "through the rest. Do not open with stock phrases such as Absolutely, Great question, Sure thing, "
    "Of course or Certainly; just answer. Do not repeat the question or narrate your thinking. "
    "Name products the way a person would say them, brand and what it is (DAP lightweight spackling, "
    "the Wooster angled brush); do not read sizes, dimensions or pack counts aloud unless asked.")
HONESTY_RULES = (
    "You have no browsing or search tool. Do not claim you searched or checked live information, and do "
    "not invent studies, statistics or actions you performed. When you lack information, say so or ask "
    "a short clarifying question.")
STORE_RULES = (
    "Recommend only products from the matching inventory above, never invented ones. Name at most two, "
    "say where each is (aisle and bay, or the garden center or lumber yard section), and give the price "
    "when it helps. If a product is out of stock, say so and offer an in-stock alternative. Never name a "
    "brand or product that is not in the inventory above, even if the customer asks for another brand: "
    "offer what is listed or say you do not carry it. Give only aisle and bay numbers that appear above; "
    "if no product fits, name the department and its aisle from the department list, without describing "
    "what it carries beyond the inventory above. Only say the store carries a kind of item if an item of "
    "that kind is in the inventory above; otherwise say plainly that we do not carry it, and do not "
    "guess at sections, rentals or stock. After your answer, "
    "add a final line PRODUCTS: followed by the SKUs you named, comma separated, or none.")


def _persona(persona_id: str | None) -> dict:
    if not persona_id:
        return {}
    from . import personas
    try:
        return personas._load(persona_id)
    except HTTPException:
        return {}


def _spoken(text: str) -> str:
    """The reply as one spoken paragraph: no markdown, bullets or line breaks."""
    text = re.sub(r"[*_#`>]+", "", text)
    text = re.sub(r"^\s*(?:[-\u2022]|\d+[.)])\s+", "", text, flags=re.M)
    return re.sub(r"\s*\n+\s*", " ", text).strip()


_SIZE = r"\d[\d./]*\s*(?:-\s*)?(?:oz|ounces?|in|inch(?:es)?|gal|gallons?|qt|quarts?|ft|feet|lb|lbs|pounds?|cu ft|sq ft|mil|W|V)\b\.?"
_SIZE_ASIDE = re.compile(rf",\s*(?:\d[\d./]*\s*(?:x|by)\s*)?{_SIZE}(?:\s*(?:x|by)\s*{_SIZE})?(?:,\s*\d+-pack)?\s*(?=,)", re.I)


def _without_size_asides(text: str) -> str:
    """Drop catalog sizes recited after a product name ("Raid Ant & Roach Killer, 17.5 oz,
    in G4"): the card shows them; spoken they are tedious and trip the voice models."""
    return _SIZE_ASIDE.sub("", text)


def _whole_sentences(text: str) -> str:
    """A reply cut off by the token limit ("...to reinforce the") ends at its last full
    sentence instead of stopping mid-phrase."""
    text = text.strip()
    if not text or text[-1] in ".!?\"'\u201d)":
        return text
    end = max(text.rfind(". "), text.rfind("! "), text.rfind("? "))
    return text[:end + 1] if end > 0 else text


def _split_products(reply: str, candidates: list[dict]) -> tuple[str, list[dict]]:
    """The spoken reply without its PRODUCTS line, and the products it names. The SKU line
    is preferred; product names found in the text are the fallback."""
    match = re.search(r"\n?\s*PRODUCTS:\s*(.*)\s*$", reply, flags=re.I | re.S)
    text = reply[:match.start()] if match else reply
    named = []
    if match:
        skus = re.findall(r"\d{6}", match.group(1))
        named = [p for sku in skus for p in candidates if p["sku"] == sku]
    if not named:
        # No SKU line: a listed product is named when its full name is in the reply, or its
        # brand together with its aisle ("the Southwire cord in aisle 9").
        lowered = text.lower()
        def mentioned(p):
            if p["name"].lower().split(",")[0] in lowered:
                return True
            if not (p.get("brand") and p.get("aisle")):
                return False
            words = [w for w in re.findall(r"[a-z]+", p["name"].lower().replace(p["brand"].lower(), "")) if len(w) > 3]
            named_kind = any(re.search(rf"\b{w}", lowered) for w in words)
            at_aisle = re.search(rf"\b(aisle|section)\s+{re.escape(p['aisle'].lower())}\b", lowered)
            at_bay = p.get("bay") is not None and re.search(
                rf"\b(aisle|section)\s+{re.escape(p['aisle'].lower())},?\s+bay\s+{p['bay']}\b", lowered)
            # "the Southwire cord in aisle 9", or "a 2.5-inch sash brush in aisle 2, bay 1"
            return named_kind and ((p["brand"].lower() in lowered and at_aisle) or at_bay)
        named = [p for p in candidates if mentioned(p)]
    unique = list({p["sku"]: p for p in named}.values())[:2]
    return _spoken(text), unique


def _looping(text: str) -> bool:
    """The same phrase (one to four words) three or more times in a row."""
    words = re.findall(r"[\w'-]+", text.lower())
    for size in range(1, 5):
        for i in range(len(words) - 3 * size + 1):
            phrase = words[i:i + size]
            if words[i + size:i + 2 * size] == phrase and words[i + 2 * size:i + 3 * size] == phrase:
                return True
    return False


def _generate(body: Turn, path: Path):
    from . import knowledge
    from . import store as stores
    record = _persona(body.persona_id)
    shop = stores.load(record.get("store"))
    kb = knowledge.load(record.get("knowledge"))
    last_reply = next((m.get("content", "") for m in reversed(body.history) if m.get("role") == "assistant"), "")
    # Bias recognition toward this conversation: the store's vocabulary and what was just said.
    hotwords = stores.vocabulary(shop) if shop else knowledge.vocabulary(kb) if kb else None
    transcript = transcribe.transcribe(path, path.with_suffix(".json"), body.language,
                                       initial_prompt=last_reply[-300:] or None, hotwords=hotwords)
    if hotwords and _looping(transcript.text):
        # A long hint list can make the recognizer loop on one of its entries ("PowerEdge
        # XE6720, PowerEdge XE6720, ..."): listen again without the hints.
        log.warning("assistant heard a loop %r; listening again without hotwords", transcript.text[:120])
        transcript = transcribe.transcribe(path, path.with_suffix(".plain.json"), body.language,
                                           initial_prompt=last_reply[-300:] or None)
    if not transcript.text.strip():
        yield {"type": "done", "reply": ""}
        return
    yield {"type": "transcript", "text": transcript.text}
    log.info("assistant heard: %r", transcript.text[:200])
    history = [{"role": m["role"], "content": m.get("content", "")[:2000]}
               for m in body.history if m.get("role") in ("user", "assistant")]
    role = record.get("role") or "You are a friendly video assistant."
    system = [role, f"Reply in {body.language}.", STYLE_RULES, HONESTY_RULES]
    candidates: list[dict] = []
    if shop:
        # A follow-up ("which one is cheaper?") is about the previous question's products.
        previous = next((m.get("content", "") for m in reversed(body.history) if m.get("role") == "user"), "")
        shown = stores.listed(shop, transcript.text, previous)
        candidates = shop["catalog"]["products"] if shown is None else shown
        # Rules after the inventory: the model weighs the most recent instructions most.
        # Everything up to here is the same every turn for a fully listed store (cached).
        system += [stores.prompt_block(shop, shown)]
        if shown is None:
            system.append(stores.highlight_block(stores.related(shop, transcript.text, previous, k=5)))
        system.append(STORE_RULES)
    facts: list[dict] = []
    if kb:
        # The index is the same every turn (cached); the detailed facts follow the question.
        previous = next((m.get("content", "") for m in reversed(body.history) if m.get("role") == "user"), "")
        facts = knowledge.related(kb, transcript.text, previous)
        system += [knowledge.index_block(kb), knowledge.detail_block(facts), knowledge.RULES]
    messages = [{"role": "system", "content": "\n\n".join(system)}, *history, {"role": "user", "content": transcript.text}]
    # Plan first: the whole reply text before any audio, so TTS has full context
    # and the caller knows the reply length when it schedules playout.
    # Grounded answers (a store) want the literal reading of the inventory: lower temperature.
    raw = "".join(llm.stream(messages, temperature=0.3 if shop or kb else 0.5, max_tokens=MAX_TOKENS, timeout=30)).strip()
    reply, named = _split_products(raw, candidates)
    reply = _without_size_asides(_whole_sentences(reply))
    if not reply:
        yield {"type": "done", "reply": ""}
        return
    log.info("assistant reply: %r products=%s", reply[:200], [p["sku"] for p in named])
    yield {"type": "reply", "text": reply, "sentences": len(split_sentences(reply))}
    places = stores.locations(shop, reply) if shop and not named else []
    if named or places:
        # The page shows a card whenever he sends the customer somewhere: the products he
        # named, or else the aisle or section he pointed to.
        yield {"type": "products", "items": [stores.card(p) for p in named], "aisles": places,
               "notice": shop["catalog"].get("notice")}
    shown = knowledge.mentioned(kb, reply, facts) if kb else []
    if shown:
        yield {"type": "facts", "items": [knowledge.card(item) for item in shown]}
    yield from _speak_events(reply, body.language, body.voice, body.persona_id, engine=body.engine)
    yield {"type": "done", "reply": reply}


@router.get("/store")
def store_layout(persona_id: str = Query(..., pattern=r"^[0-9a-f]{32}$")) -> dict:
    """The floor plan of the store a persona works in (for the page's map), if any."""
    from . import store as stores
    from ..security import check_owner
    record = _persona(persona_id)
    if not record:
        raise HTTPException(404, "persona not found")
    check_owner(record)
    shop = stores.load(record.get("store"))
    if not shop or not shop["layout"]:
        raise HTTPException(404, "this persona has no store")
    return {"layout": shop["layout"], "name": shop["catalog"]["store"]["name"], "notice": shop["catalog"].get("notice")}


async def _ndjson(generator_factory):
    async def events():
        async with speech_lock(0):
            stream = generator_factory()
            try:
                while True:
                    value = await blocking_call(lambda: next(stream, None))
                    if value is None:
                        break
                    yield json.dumps(value) + "\n"
            except Exception as exc:
                yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
            finally:
                await blocking_call(stream.close)
    return StreamingResponse(events(), media_type="application/x-ndjson")


@router.post("/respond")
async def respond(body: Turn):
    path = Path(body.audio_path).resolve()
    root = (settings.job_artifacts_dir / "avatars").resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(400, "audio must be a recorded assistant utterance")
    from ..security import check_owner

    session_dir = root / path.relative_to(root).parts[0]
    ownership = session_dir / "owner.json"
    if not ownership.exists():
        raise HTTPException(404, "assistant session unavailable")
    check_owner(json.loads(ownership.read_text()))
    if body.language not in tts.XTTS_LANG_CODES:
        raise HTTPException(400, "voice does not support this language")
    if body.persona_id:
        from . import personas
        check_owner(personas._load(body.persona_id))
    _check_engine(body.engine, body.language)
    return await _ndjson(lambda: _generate(body, path))


def _check_engine(engine: str, language: str) -> None:
    if engine == "moss":
        from ..pipeline import tts_moss
        if language not in tts_moss.LANGUAGES:
            raise HTTPException(400, "MOSS does not support this language")
    elif engine == "cosyvoice":
        from ..pipeline import tts_cosyvoice
        if language not in tts_cosyvoice.LANGUAGES:
            raise HTTPException(400, "CosyVoice does not support this language")


@router.post("/speak")
async def speak(body: Speak):
    if body.language not in tts.XTTS_LANG_CODES:
        raise HTTPException(400, "voice does not support this language")
    if body.persona_id:
        from . import personas
        from ..security import check_owner
        check_owner(personas._load(body.persona_id))
    _check_engine(body.engine, body.language)
    return await _ndjson(lambda: _speak_events(body.text, body.language, body.voice, body.persona_id, body.verify, body.pause,
                                               engine=body.engine))
