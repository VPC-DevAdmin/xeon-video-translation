"""Video assistant sessions over WebRTC.

Turn: Silero endpoint -> a rotating prepared opener plays at once -> the persona
looks away or turns to its tablet while short progress acknowledgements fill the
wait -> the backend plans the reply and streams TTS audio -> FlashHead renders it
chunk by chunk -> the reply starts after a measured head start and plays at 25 fps.
Speaking again or pressing Interrupt clears everything.

Services (ingest runs with host networking):
  ASSISTANT_BACKEND_URL   backend with /assistant/respond and /assistant/speak
  ASSISTANT_RENDERER_URL  FlashHead render service (services/flashhead), also /portrait/pose
Tuning: ASSISTANT_HEAD_START (minimum reply start after the endpoint, s, default 7),
ASSISTANT_MAX_HEAD_START (20), ASSISTANT_IDLE_CHUNKS (2), ASSISTANT_IDLE_SECONDS (12),
ASSISTANT_WORKING_IDLE_SECONDS (6), ASSISTANT_WORKING_POSE ("pitch,yaw,roll,eyes_x,eyes_y"),
ASSISTANT_<KIND>_TEXT_<LANG> ("|"-separated phrases; kinds OPENER, BEAT, BRIDGE, CLOSER),
ASSISTANT_PROGRESS_FILLERS (1 by default; set 0 to disable progress acknowledgements),
ASSISTANT_PROGRESS_HORIZON_SECONDS (12; latest scheduled phrase plus return gesture),
ASSISTANT_FILLER_CUTOFF (1: a filler still talking when the reply is ready is cut off
with a fade, as a person interrupts themselves; 0: the reply waits for it to finish),
ASSISTANT_RENDER_TIMEOUT (30).

Every renderer call of a session goes through one lock (`Renderer.lock`): idle growth,
filler clips and reply chunks never interleave, and the renderer remembers which
footage its motion state continues (`Renderer.motion`) so idle growth knows whether
to extend the current segment or start a new one.
"""

from __future__ import annotations

import asyncio
import base64
import re
import hashlib
import itertools
import json
import os
import random
import time
import uuid
import wave
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import av
import httpx
import numpy as np
from PIL import Image
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .identity import owner, require
from .teeth import tone as tone_teeth
from .timeline import Timeline, glance_handoff, glance_profile, blink_free, closest_anchor_end, closest_loop_end, head_start_required, motion_spikes, playback_wait, stable_idle_end

router = APIRouter(prefix="/assistant", tags=["assistant"])
_sessions: dict = {}
MAX_SESSIONS = int(os.getenv("ASSISTANT_MAX_SESSIONS", os.getenv("AVATAR_MAX_SESSIONS", "1")))
BACKEND = os.getenv("ASSISTANT_BACKEND_URL", os.getenv("BACKEND_URL", "http://localhost:8088"))
RENDERER = os.getenv("ASSISTANT_RENDERER_URL", "http://localhost:8094")
ROOT = Path(os.getenv("JOB_ARTIFACTS_DIR", "./jobs")).resolve() / "avatars"
HEAD_START = float(os.getenv("ASSISTANT_HEAD_START", "0.5"))             # the reply never starts earlier than this
MAX_HEAD_START = float(os.getenv("ASSISTANT_MAX_HEAD_START", "20"))
IDLE_CHUNKS = int(os.getenv("ASSISTANT_IDLE_CHUNKS", "2"))          # rendered before the session answers
IDLE_SECONDS = float(os.getenv("ASSISTANT_IDLE_SECONDS", "12"))      # grown to this in the background, then looped
WORKING_IDLE_SECONDS = float(os.getenv("ASSISTANT_WORKING_IDLE_SECONDS", "6"))
_POSE_VALUES = [float(v) for v in os.getenv("ASSISTANT_WORKING_POSE", "20,-16,0,-10,-15").split(",")]
WORKING_POSE = dict(zip(("pitch", "yaw", "roll", "eyes_x", "eyes_y"), _POSE_VALUES + [0.0] * 5))   # toward the notes card, lower left
_THINK_VALUES = [float(v) for v in os.getenv("ASSISTANT_THINKING_POSE", "-2,5,0,3,2").split(",")]
THINKING_POSE = dict(zip(("pitch", "yaw", "roll", "eyes_x", "eyes_y"), _THINK_VALUES + [0.0] * 5))  # glance up and to the side
THINK_RETURN_AT = 0.70                                               # fraction of the thinking loop with the face back at the camera
WORKING_POSE_ENABLED = os.getenv("ASSISTANT_WORKING_POSE_ENABLED", "0") == "1"
CACHE_DIR = Path(os.getenv("JOB_ARTIFACTS_DIR", "./jobs")).resolve() / "personas"
CACHE_VERSION = 8                                                    # filler clips without the backend sentence pause
FILLER_CUTOFF = os.getenv("ASSISTANT_FILLER_CUTOFF", "0") == "1"     # cut a filler off when the reply is ready (else wait for it)
CLIP_TAIL_SECONDS = max(0.35, float(os.getenv("ASSISTANT_CLIP_TAIL_SECONDS", "0.8")))
CLOSERS_ENABLED = os.getenv("ASSISTANT_CLOSERS_ENABLED", "0") == "1"
PROGRESS_FILLERS = os.getenv("ASSISTANT_PROGRESS_FILLERS", "1") == "1"
PROGRESS_HORIZON_SECONDS = min(MAX_HEAD_START, float(os.getenv("ASSISTANT_PROGRESS_HORIZON_SECONDS", "12")))
FRONT_IDLE_MAX_DELTA = float(os.getenv("ASSISTANT_FRONT_IDLE_MAX_DELTA", "6.0"))
FRONT_IDLE_MIN_SECONDS = float(os.getenv("ASSISTANT_FRONT_IDLE_MIN_SECONDS", "2.0"))   # retain real motion while excluding large pose drift
MIN_IDLE_SECONDS = float(os.getenv("ASSISTANT_MIN_IDLE_SECONDS", "6"))   # shortest take kept as a loop when growth is interrupted
READING_FRAMES = int(os.getenv("ASSISTANT_READING_FRAMES", "150"))   # reading loop at the tablet (LivePortrait), 25 fps
THINKING_FRAMES = int(os.getenv("ASSISTANT_THINKING_FRAMES", "100"))  # thinking loop: away and back within 4 s
TURN_FRAMES = int(os.getenv("ASSISTANT_TURN_FRAMES", "12"))          # head turn to/from the tablet, at 25 fps
RENDER_TIMEOUT = float(os.getenv("ASSISTANT_RENDER_TIMEOUT", "30"))
# Calibrated renderer lip lag (ms, positive delays audio). Leave 0 until the sync
# benchmark measures a consistent offset on real footage and on this renderer.
AV_OFFSET_SECONDS = max(-0.3, min(0.3, float(os.getenv("ASSISTANT_AV_OFFSET_MS", "0")) / 1000))
# How far ahead the reply start may move to land on an idle frame that matches the
# reply's first rendered frame. Longer search: smaller pose jump, later start.
JOIN_SEARCH_SECONDS = float(os.getenv("ASSISTANT_JOIN_SEARCH_SECONDS", "0.4"))
# With a renderer faster than real time, the reply may start before TTS finishes
# (the total length is then estimated). Below this measured ratio it waits.
EARLY_START_RATIO = float(os.getenv("ASSISTANT_EARLY_START_RATIO", "1.15"))
# Test-only A/V sync markers (POST /assistant/sessions/{id}/sync-probe). Off in production.
SYNC_PROBE = os.getenv("ASSISTANT_SYNC_PROBE", "0") == "1"
# Prepared clips are rendered several times and the calmest take kept (fewest lurch
# frames). Best of 6 cut lurch frames only 56 -> 47 on the Oct 18 persona, but 19 -> 6 on
# Seamus's acknowledgements (Oct 22), where nearly all of them sit in the first 1.5 s.
# Clips are cached, so this costs once per persona.
CLIP_TAKES = max(1, int(os.getenv("ASSISTANT_CLIP_TAKES", "6")))
# Speech that starts within this long after an utterance whose answer has not started yet
# is joined to it and answered together (people pause mid-question).
MERGE_SECONDS = float(os.getenv("ASSISTANT_MERGE_SECONDS", "8"))
# An answer starting within this long after the acknowledgement ends follows it directly,
# without the thinking glance in between (the glance has to finish before an answer).
GLANCE_SKIP_SECONDS = float(os.getenv("ASSISTANT_GLANCE_SKIP_SECONDS", "1.5"))
# Cached clips are only valid for the speech they were made with. Bump when the backend's
# voice settings change so every persona re-renders its fillers (Oct 20: XTTS 0.7 /
# repetition penalty 5 / plain punctuation).
# Speech engines the browser may switch between (backend ASSISTANT engines); the first is
# the default. Each keeps its own cached filler clips.
VOICE_ENGINES = [e.strip() for e in os.getenv("ASSISTANT_VOICE_ENGINES", "moss,xtts").split(",") if e.strip()]
VOICE_ENGINE_LABELS = {"xtts": "XTTS v2", "cosyvoice": "CosyVoice 3", "moss": "MOSS-TTS 1.5"}
SPEECH_POLICY = os.getenv("ASSISTANT_SPEECH_POLICY", "identity-verified-v3-xtts-t0.7-rp5")
# Must match the backend's personas.ENGINE_REFERENCE_POLICY: clips cloned from a recorded
# persona's own speech are rendered again when the reference policy changes.
RECORDED_REFERENCE = "recorded-span-v1"
FPS = 25

# Filler repertoire. Openers play the moment the user stops; beats are short progress
# utterances and bridges longer ones, both said while looking at the tablet; closers
# bring the gaze back just before the reply. Every phrase is at least three words so
# the speech verifier can recognize it (XTTS babbles on one-word prompts).
FILLERS = {
    "en": {
        "opener_think": ["Let me think about that for a second.", "Good question, give me a moment.",
                         "Hmm, let me think that through."],
        # Acknowledgements sized to the predicted wait (see ACK_KINDS): opener_think is the medium one.
        "ack_quick": ["Sure, I can help with that.", "Okay, good question.", "Right, let's see."],
        "ack_long": ["Good question, let me figure out the best option for you.",
                     "Let me think about what will work best for that.",
                     "Okay, give me a moment to put that together for you."],
        "opener_lookup": ["I am going to look that up, please give me a second.", "Sure, let me check on that for you.",
                          "Hold on, let me find that for you."],
        "beat": ["Hmm, let me see.", "Okay, almost there.", "Right, one second.", "Mm-hmm, getting closer.",
                 "Okay, nearly there.", "Let's see here."],
        "beat_front": ["Hmm, almost there.", "Okay, one second.", "Right, nearly there."],
        "bridge": ["I'm pulling that up now, it should only take a moment.", "Bear with me, I want to make sure I get this right.",
                   "I'm checking a couple of things so I give you a proper answer.", "Still looking, this one deserves a careful answer.",
                   "Just making sure I have the details straight."],
        "closer": ["Okay, got it.", "Alright, here we go.", "Right, here's what I have.", "Okay, so."],
        "greeting": ["Hi there, I'm ready when you are. How can I help?"],
    },
    "es": {
        "opener_think": ["Déjame pensarlo un momento.", "Buena pregunta, dame un segundo."],
        "opener_lookup": ["Voy a buscarlo, dame un segundo por favor.", "Claro, déjame comprobarlo."],
        "beat": ["A ver, un momento.", "Vale, casi está.", "Mm, ya casi.", "Un segundo más."],
        "beat_front": ["Vale, casi está.", "Un segundo más."],
        "bridge": ["Lo estoy buscando ahora, solo tardará un momento.", "Ten paciencia, quiero asegurarme de que sea correcto.",
                   "Estoy comprobando un par de cosas para darte una buena respuesta."],
        "closer": ["Vale, ya lo tengo.", "Bien, aquí está.", "Listo, esto es lo que tengo."],
    },
    "fr": {
        "opener_think": ["Laissez-moi réfléchir un instant.", "Bonne question, donnez-moi un moment."],
        "opener_lookup": ["Je vais chercher ça, une seconde s'il vous plaît.", "Bien sûr, laissez-moi vérifier."],
        "beat": ["Voyons voir, un instant.", "D'accord, presque fini.", "Hmm, j'y suis presque.", "Encore une seconde."],
        "beat_front": ["D'accord, presque fini.", "Encore une seconde."],
        "bridge": ["Je cherche ça maintenant, ça ne prendra qu'un instant.", "Un peu de patience, je veux être sûr de bien répondre.",
                   "Je vérifie deux ou trois choses pour vous répondre correctement."],
        "closer": ["Voilà, je l'ai.", "Bon, c'est parti.", "D'accord, voici ce que j'ai."],
    },
    "de": {
        "opener_think": ["Lass mich kurz nachdenken.", "Gute Frage, einen Moment bitte."],
        "opener_lookup": ["Das schaue ich kurz nach, einen Moment bitte.", "Klar, lass mich das prüfen."],
        "beat": ["Mal sehen, einen Moment.", "Okay, fast fertig.", "Hm, gleich hab ich es.", "Noch eine Sekunde."],
        "beat_front": ["Okay, fast fertig.", "Noch eine Sekunde."],
        "bridge": ["Ich rufe das gerade auf, es dauert nur einen Moment.", "Einen Augenblick, ich will sichergehen, dass es stimmt.",
                   "Ich prüfe noch zwei Dinge, damit die Antwort passt."],
        "closer": ["Okay, hab es.", "Gut, hier ist es.", "Also, das habe ich gefunden."],
    },
    "it": {"opener_think": ["Fammi pensare un attimo.", "Bella domanda, dammi un momento."], "opener_lookup": ["Certo, un attimo che controllo."]},
    "pt": {"opener_think": ["Deixe-me pensar um instante.", "Boa pergunta, me dê um momento."], "opener_lookup": ["Claro, um momento enquanto verifico."]},
    "zh": {"opener_think": ["让我想一想。"], "opener_lookup": ["好问题，请稍等一下。"]},
    "ja": {"opener_think": ["少し考えさせてください。"], "opener_lookup": ["いい質問ですね、少々お待ちください。"]},
}
# Pose each kind is rendered in: "working" is the posed portrait looking at the notes
# card; openers, closers and the to-camera beats of the thinking mode face the user.
KIND_POSE = {"opener_think": "front", "opener_lookup": "front", "beat": "working", "beat_front": "front",
             "bridge": "working", "closer": "front", "greeting": "front", "ack_quick": "front", "ack_long": "front"}
# The acknowledgement matches how long the answer will take: a quick "Sure, I can help with
# that." when it is nearly ready, a longer phrase when there is time to fill. Predicted
# wait (seconds from the acknowledgement to the answer) up to each bound picks the kind.
ACK_KINDS = (("ack_quick", float(os.getenv("ASSISTANT_ACK_QUICK_MAX", "2.5"))),
             ("opener_think", float(os.getenv("ASSISTANT_ACK_MEDIUM_MAX", "5.0"))),
             ("ack_long", float("inf")))
# The acknowledgement waits for the user's words (~0.4 s), or this long at most.
ACK_WAIT_SECONDS = float(os.getenv("ASSISTANT_ACK_WAIT_SECONDS", "0.6"))
# Typical wait from the acknowledgement to the answer when only the user's words are known:
# a question gets a multi-sentence answer, a remark a line (Oct 20, MOSS, 4-GPU renderer).
QUESTION_WAIT = float(os.getenv("ASSISTANT_QUESTION_WAIT", "7.0"))
REMARK_WAIT = float(os.getenv("ASSISTANT_REMARK_WAIT", "3.5"))
_QUESTION_START = re.compile(r"^\s*(how|what|where|which|why|when|who|can|could|do|does|did|is|are|should|would|will|"
                             r"have|has|i need|i want|i'm looking|looking for|tell me|help)\b", re.I)


def looks_like_question(text: str) -> bool:
    return "?" in text or bool(_QUESTION_START.search(text))
# First verified TTS audio after the reply text, per engine, until measured in this session.
TTS_FIRST_DEFAULT = {"xtts": 1.6, "cosyvoice": 1.9, "moss": 2.9}
# Extra wait per word beyond a one-line answer: longer answers open with longer sentences and
# the early start waits for evidence that TTS keeps ahead (fitted on Oct 20 runs; each
# session then corrects with its own errors, see predict_wait).
WAIT_PER_WORD = {"xtts": 0.03, "cosyvoice": 0.04, "moss": 0.07}
# Said once when the browser connects, so the user knows the assistant is ready. The
# persona's own "greeting" wins (it can carry a name and role), then
# ASSISTANT_GREETING_TEXT_<LANG>; ASSISTANT_GREETING=0 turns it off.
GREETING_ENABLED = os.getenv("ASSISTANT_GREETING", "1") == "1"
GREETING_DELAY = float(os.getenv("ASSISTANT_GREETING_DELAY", "0.8"))   # after connecting, so the browser is already showing video


def greeting_text(language: str, persona_greeting: str | None) -> str | None:
    if not GREETING_ENABLED:
        return None
    if isinstance(persona_greeting, str) and persona_greeting.strip():
        return persona_greeting.strip()[:300]
    return (filler_texts(language, "greeting") or [None])[0]
OPENER_MODE = {"opener_think": "think", "opener_lookup": "lookup"}


def filler_texts(language: str, kind: str) -> list[str]:
    """Phrases of one kind for a language; env overrides win, English openers are the
    last resort so every language has at least an acknowledgement."""
    override = os.getenv(f"ASSISTANT_{kind.upper()}_TEXT_{language.upper()}") or (
        os.getenv(f"ASSISTANT_ACK_TEXT_{language.upper()}") if kind == "opener_think" else None)
    if override:
        return [t.strip() for t in override.split("|") if t.strip()]
    table = FILLERS.get(language) or {}
    texts = list(table.get(kind, []))
    if not texts and kind == "opener_think" and not table:
        texts = list(FILLERS["en"]["opener_think"])
    return texts


def ack_texts(language: str) -> list[str]:
    return filler_texts(language, "opener_think") + filler_texts(language, "opener_lookup")


def ack_text(language: str) -> str:
    return ack_texts(language)[0]


@dataclass
class Clip:
    kind: str
    text: str
    audio48: np.ndarray
    frames: np.ndarray
    pose: str

    @property
    def seconds(self) -> float:
        return max(len(self.audio48) / 48000, len(self.frames) / FPS)


class PcmQueue:
    """PCM16 pieces awaiting the renderer; pops whole renderer chunks without
    re-concatenating everything that is still pending."""

    def __init__(self):
        self.parts: deque = deque()
        self.length = 0

    def push(self, samples: np.ndarray) -> None:
        if len(samples):
            self.parts.append(samples)
            self.length += len(samples)

    def __len__(self) -> int:
        return self.length

    def peek(self, count: int) -> np.ndarray:
        """Up to `count` leading samples without consuming them."""
        out, taken = [], 0
        for part in self.parts:
            if taken >= count:
                break
            out.append(part[:count - taken])
            taken += len(out[-1])
        return np.concatenate(out) if out else np.zeros(0, np.int16)

    def pop(self, count: int) -> np.ndarray:
        out, taken = [], 0
        while self.parts and taken < count:
            part = self.parts.popleft()
            room = count - taken
            if len(part) > room:
                self.parts.appendleft(part[room:])
                part = part[:room]
            out.append(part)
            taken += len(part)
        self.length -= taken
        return np.concatenate(out) if out else np.zeros(0, np.int16)


def resample(samples: np.ndarray, src: int, dst: int) -> np.ndarray:
    """PCM16 mono resample through libswresample."""
    if src == dst or not len(samples):
        return samples.astype(np.int16, copy=False)
    resampler = av.AudioResampler(format="s16", layout="mono", rate=dst)
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples.astype(np.int16))[None, :], format="s16", layout="mono")
    frame.sample_rate = src
    frame.pts = 0
    frame.time_base = Fraction(1, src)
    out = [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
    out += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(out) if out else np.zeros(0, np.int16)


class StreamResampler:
    """One libswresample state for a whole stream.

    Resampling each renderer-sized piece separately flushed the filter at every
    piece edge: a dip/click in the reply audio every 1.12 s, and a matching
    discontinuity in the audio that drives the mouth."""

    def __init__(self, src: int, dst: int):
        self.src, self.dst, self.pts = src, dst, 0
        self.resampler = av.AudioResampler(format="s16", layout="mono", rate=dst) if src != dst else None

    def push(self, samples: np.ndarray) -> np.ndarray:
        samples = np.ascontiguousarray(samples.astype(np.int16, copy=False))
        if self.resampler is None or not len(samples):
            return samples if self.resampler is None else np.zeros(0, np.int16)
        frame = av.AudioFrame.from_ndarray(samples[None, :], format="s16", layout="mono")
        frame.sample_rate, frame.pts, frame.time_base = self.src, self.pts, Fraction(1, self.src)
        self.pts += len(samples)
        out = [f.to_ndarray().reshape(-1) for f in self.resampler.resample(frame)]
        return np.concatenate(out) if out else np.zeros(0, np.int16)

    def flush(self) -> np.ndarray:
        if self.resampler is None:
            return np.zeros(0, np.int16)
        out = [f.to_ndarray().reshape(-1) for f in self.resampler.resample(None)]
        return np.concatenate(out) if out else np.zeros(0, np.int16)


class MicMeter:
    """Microphone audio seen since the last report: whether the browser's track is
    arriving at all, how loud it is, and how much of it the VAD called speech."""

    def __init__(self):
        self.consumer_started = False
        self.total_seconds = 0.0
        self._reset()

    def _reset(self):
        self.seconds, self.voiced_seconds, self.levels = 0.0, 0.0, []

    def add(self, duration: float, level: float, voiced: bool) -> None:
        self.consumer_started = True
        self.seconds += duration
        self.total_seconds += duration
        self.voiced_seconds += duration if voiced else 0.0
        self.levels.append(level)

    def take(self) -> dict:
        levels = np.array(self.levels) if self.levels else np.zeros(1)
        out = {"track": self.consumer_started, "seconds": round(self.seconds, 1), "total_seconds": round(self.total_seconds, 1),
               "voiced_seconds": round(self.voiced_seconds, 2), "rms_p50": round(float(np.median(levels)), 1),
               "rms_p95": round(float(np.percentile(levels, 95)), 1), "rms_max": round(float(levels.max()), 1)}
        self._reset()
        return out


class LoopLag:
    """How late the event loop wakes. Every audio packet and video frame is paced by
    this loop; a 40 ms block skips a frame and bunches audio packets."""

    def __init__(self, period: float = 0.02):
        self.period, self.samples, self.max_ms, self.over_40 = period, deque(maxlen=3000), 0.0, 0
        self.events: deque = deque(maxlen=50)   # (monotonic time the late wake-up ended, ms late) over 40 ms

    async def run(self) -> None:
        while True:
            started = time.monotonic()
            await asyncio.sleep(self.period)
            late = max(0.0, (time.monotonic() - started - self.period) * 1000)
            self.samples.append(late)
            self.max_ms = max(self.max_ms, late)
            self.over_40 += late > 40
            if late > 40:
                self.events.append((time.monotonic(), late))

    def status(self, epoch: float | None = None) -> dict:
        ordered = sorted(self.samples)
        pick = lambda q: round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 2) if ordered else None
        out = {"p50_ms": pick(.5), "p99_ms": pick(.99), "max_ms": round(self.max_ms, 2), "over_40ms": self.over_40}
        if epoch is not None:
            # Timeline seconds, comparable with turn_stages' "t0" and the join/stall events.
            out["events"] = [{"at": round(at - epoch, 3), "ms": round(ms, 1)} for at, ms in self.events]
        return out


class AudioOut(MediaStreamTrack):
    kind = "audio"

    def __init__(self, timeline: Timeline):
        super().__init__()
        self.timeline, self.index = timeline, 0

    async def recv(self):
        tl = self.timeline
        self.index = max(self.index, int(tl.now() * 50))
        pts = self.index * 960
        seconds = pts / 48000
        if tl.first_audio_seconds is None:
            tl.first_audio_seconds = seconds
        await asyncio.sleep(max(0, tl.epoch + seconds - time.monotonic()))
        frame = av.AudioFrame.from_ndarray(tl.audio_packet(seconds, 960)[None, :], format="s16", layout="mono")
        frame.sample_rate, frame.pts, frame.time_base = 48000, pts, Fraction(1, 48000)
        self.index += 1
        return frame



def _read_clip(path: Path, anchor) -> tuple["Clip", bool, bool]:
    """A cached clip fully in memory, with its reviewed transition tail when one applies."""
    from .transition_cache import refined_frames
    with np.load(str(path)) as data:
        data = {k: data[k] for k in data.files}
    error = False
    try:
        frames, refined = refined_frames(path, data, anchor)
    except Exception:
        frames, refined, error = data["frames"], False, True
    return Clip(str(data["kind"]), str(data["text"]), data["audio48"], frames, str(data["pose"])), refined, error


class VideoOut(MediaStreamTrack):
    kind = "video"

    def __init__(self, timeline: Timeline):
        super().__init__()
        self.timeline, self.index = timeline, 0

    async def recv(self):
        tl = self.timeline
        scheduled = max(self.index, int(tl.now() * tl.fps))
        if tl.frames_sent:
            tl.frames_skipped += scheduled - self.index
        self.index = scheduled
        seconds = self.index / tl.fps
        await asyncio.sleep(max(0, tl.epoch + seconds - time.monotonic()))
        image, source = tl.frame_at(seconds)
        tl.frames_sent += 1
        if source != "clip":
            tl.idle_frames_sent += 1
        # Every frame, idle included: a persona photographed smiling shows teeth at rest,
        # and toning only speech frames flashed them brighter whenever he stopped talking.
        image = tone_teeth(image)
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
        frame.pts, frame.time_base = self.index * (90000 // tl.fps), Fraction(1, 90000)
        self.index += 1
        return frame


class Renderer:
    """Client for the FlashHead sessions of one assistant: audio chunk in, RGB frames out.
    One renderer session per portrait pose ("front" listening/talking, "working" looking
    at the tablet); the service switches portraits in about 0.2 s."""

    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self.sessions: dict[str, str] = {}
        self.spec = None
        self.model: dict = {}
        self.chunk_seconds = deque(maxlen=8)
        self.overhead_seconds = deque(maxlen=32)   # client round trip minus the service's own render time
        self.first_chunk_seconds = None
        self.lock = asyncio.Lock()        # one request per assistant at a time, in call order
        self.motion = None                # footage the renderer's motion state continues, e.g. "idle:front", "reply:front"

    @property
    def session_id(self):
        return self.sessions.get("front")

    async def open(self, image_path: Path, pose: str = "front") -> dict:
        if not self.model:
            try:
                health = await self.client.get(f"{RENDERER}/health", timeout=5)
                self.model = {k: health.json().get(k) for k in ("model", "compile")}
            except (httpx.HTTPError, ValueError):
                self.model = {}
        response = await self.client.post(f"{RENDERER}/sessions", json={"image_path": str(image_path), "seed": 42}, timeout=120)
        response.raise_for_status()
        info = response.json()
        self.sessions[pose] = info["session_id"]
        if pose == "front" or self.spec is None:
            self.spec = info
        self.motion = None
        return info

    def has_pose(self, pose: str) -> bool:
        return pose in self.sessions

    def fingerprint(self) -> dict:
        return {**self.model, "chunk": {k: self.spec.get(k) for k in ("frames_per_chunk", "samples_per_chunk", "seconds_per_chunk")},
                # GPU count is deliberately absent: the same model on more GPUs (sequence
                # parallel) renders the same footage, and cached clips/idle loops stay valid.
                **({"lookahead": self.lookahead_samples} if self.lookahead_samples else {})}

    @property
    def lookahead_samples(self) -> int:
        """Future audio (16 kHz samples) the renderer accepts per call; 0 for older services."""
        return int(self.spec.get("lookahead_samples") or 0) if self.spec else 0

    @property
    def samples(self) -> int:
        return int(self.spec["samples_per_chunk"])

    @property
    def seconds(self) -> float:
        return float(self.spec["seconds_per_chunk"])

    @property
    def ratio(self) -> float:
        """Seconds of video produced per wall second (r), from recent chunks; 0.8 until measured."""
        if not self.chunk_seconds:
            return 0.8
        return self.seconds / (sum(self.chunk_seconds) / len(self.chunk_seconds))

    async def render(self, pcm16k: np.ndarray, reset: bool, generation: int, motion: str = "reply:front",
                     pose: str = "front", lookahead: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        async with self.lock:
            return await self.render_locked(pcm16k, reset, generation, motion, pose, lookahead)

    async def render_locked(self, pcm16k: np.ndarray, reset: bool, generation: int, motion: str,
                            pose: str = "front", lookahead: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """Render one chunk; the caller holds `self.lock`. `lookahead` is the audio that
        follows the chunk: the audio encoder is bidirectional, so mouth shapes near
        the chunk's end are better with it (missing future audio is silence)."""
        session_id = self.sessions.get(pose) or self.sessions["front"]
        started = time.monotonic()
        body = {"pcm_b64": base64.b64encode(np.ascontiguousarray(pcm16k.astype(np.int16)).tobytes()).decode(),
                "reset": reset, "generation": generation}
        if self.lookahead_samples and lookahead is not None and len(lookahead):
            ahead = np.ascontiguousarray(lookahead[:self.lookahead_samples].astype(np.int16))
            body["lookahead_b64"] = base64.b64encode(ahead.tobytes()).decode()
        response = await self.client.post(f"{RENDERER}/sessions/{session_id}/render", json=body, timeout=RENDER_TIMEOUT)
        response.raise_for_status()
        elapsed = time.monotonic() - started
        try:
            self.overhead_seconds.append(max(0.0, elapsed - float(response.headers.get("X-Seconds", "nan"))))
        except ValueError:
            pass
        count, height, width = (int(response.headers[k]) for k in ("X-Frames", "X-Height", "X-Width"))
        frames = np.frombuffer(response.content, dtype=np.uint8).reshape(count, height, width, 3) if count else np.zeros((0, height, width, 3), np.uint8)
        self.chunk_seconds.append(elapsed)
        if self.first_chunk_seconds is None:
            self.first_chunk_seconds = elapsed
        self.motion = motion
        return frames, elapsed

    async def reset(self) -> None:
        if self.session_id:
            async with self.lock:
                try:
                    await self.client.post(f"{RENDERER}/sessions/{self.session_id}/reset", timeout=30)
                except httpx.HTTPError:
                    pass
                self.motion = None

    async def close(self) -> None:
        for session_id in list(self.sessions.values()):
            try:
                await self.client.delete(f"{RENDERER}/sessions/{session_id}", timeout=10)
            except httpx.HTTPError:
                pass
        self.sessions.clear()


class Assistant:
    def __init__(self, identifier, directory: Path, still, language, voice, persona_id=None,
                 portrait_digest: str = "", voice_digest: str = "", enhance: dict | None = None):
        self.id, self.directory, self.language, self.voice = identifier, directory, language, voice
        self.persona_id = persona_id
        self.portrait_digest = portrait_digest          # of the portrait as uploaded, before any restoration
        self.voice_digest = voice_digest                # of the persona's voice conditioning (or the stock voice name)
        self.enhance = enhance or {}
        self.timeline = Timeline(FPS, still=still, audio_offset_seconds=AV_OFFSET_SECONDS)
        self.loop_lag = LoopLag()
        self.mic = MicMeter()
        self.lag_task = None
        self.pc = None
        self.channel = None
        self.consumer = None
        self.turn = None
        self.background = None
        self.monitor_task = None
        self.greet_task = None
        self.last_playout_start = -10.0
        self.expiry = None
        self.closed = False
        self.engine = VOICE_ENGINES[0] if VOICE_ENGINES else "xtts"
        self.unanswered: tuple | None = None            # (16 kHz utterance, timeline end) with no answer playing yet
        self.voice_task = None                          # filler clips for a newly selected engine
        self.greeting: str | None = None               # text said once on connect (greeting_text)
        self.greeted = False
        self.connected = False
        self.owner = "local"
        self.history: list = []
        self.clips: dict[str, list[Clip]] = {kind: [] for kind in KIND_POSE}
        self.last_used: dict[str, str] = {}
        self.working_pose = False                       # a posed portrait is open on the renderer
        self.turn_down: np.ndarray | None = None        # head turning from the camera to the tablet (frames)
        self.turn_up: np.ndarray | None = None
        self.client = httpx.AsyncClient(headers={"x-internal-key": os.getenv("INTERNAL_API_KEY", "")})
        self.renderer = Renderer(self.client)
        self.metrics = {"turns": 0, "interruptions": 0, "renderer_errors": 0, "prepare": {},
                        "ack_start_seconds": [], "reply_start_seconds": [], "head_start_seconds": [],
                        "reply_seconds": [], "render_ratio": [], "stalls": 0, "fillers": []}

    def notify(self, event: str, **values):
        """Send an event to the browser over the data channel (dropped when it is not open)."""
        if self.channel and self.channel.readyState == "open":
            self.channel.send(json.dumps({"type": event, **values}))

    # ------------------------------------------------------------- session setup
    async def speak(self, text: str, pause: float | None = None) -> np.ndarray:
        """Synthesize `text` with the session voice; PCM16 at 24 kHz. `pause` overrides the
        backend's sentence pause (filler clips render their own silent tail)."""
        parts = []
        async with self.client.stream("POST", f"{BACKEND}/assistant/speak",
                                      json={"text": text, "language": self.language, "voice": self.voice,
                                            "persona_id": self.persona_id, "verify": True, "pause": pause,
                                            "engine": self.engine},
                                      headers={"x-owner-id": self.owner}, timeout=120) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if event["type"] == "audio":
                    parts.append(np.frombuffer(base64.b64decode(event["pcm_b64"]), dtype=np.int16))
                elif event["type"] == "error":
                    raise RuntimeError(event["message"])
        return np.concatenate(parts) if parts else np.zeros(0, np.int16)

    def turn_active(self) -> bool:
        return self.turn is not None and not self.turn.done()

    async def render_all(self, pcm16k: np.ndarray, motion: str, pose: str = "front") -> np.ndarray:
        """Render a whole clip (idle footage, a filler) from the portrait pose. A reply that
        takes the renderer in between would break the clip's motion, so the clip waits
        for the turn and starts over when its motion state was moved."""
        step = self.renderer.samples
        starts = list(range(0, max(len(pcm16k), 1), step))
        frames: list = []
        while len(frames) < len(starts) and not self.closed:
            if self.turn_active():
                await asyncio.sleep(0.25)
                continue
            async with self.renderer.lock:
                if self.turn_active():
                    continue
                if frames and self.renderer.motion != motion:
                    frames = []                          # someone else rendered since our last chunk: restart the clip
                index = len(frames)
                chunk = pcm16k[starts[index]: starts[index] + step]
                ahead = pcm16k[starts[index] + step: starts[index] + step + self.renderer.lookahead_samples]
                rendered, _ = await self.renderer.render_locked(chunk, index == 0, self.timeline.generation, motion, pose, ahead)
                frames.append(rendered)
        return np.concatenate(frames) if frames else np.zeros((0, 1, 1, 3), np.uint8)

    async def render_reply_piece(self, speech16: np.ndarray, audio48: np.ndarray, final: bool, generation: int,
                                 reset: bool, lookahead16: np.ndarray | None = None,
                                 publish=None) -> tuple[np.ndarray, np.ndarray, int]:
        """Keep the renderer's motion state continuous through speech and its silent tail.

        `speech16` drives the renderer; `audio48` is the same span for playback. Both
        come from one resampler state per reply, so piece edges are seamless."""
        pcm16 = np.concatenate((speech16, np.zeros(int(CLIP_TAIL_SECONDS * 16000), np.int16))) if final else speech16
        step, ahead_len = self.renderer.samples, self.renderer.lookahead_samples
        parts = []
        for offset in range(0, len(pcm16), step):
            ahead = pcm16[offset + step: offset + step + ahead_len]
            if not final and lookahead16 is not None and len(ahead) < ahead_len:
                ahead = np.concatenate((ahead, lookahead16))[:ahead_len]
            frames, _ = await self.renderer.render(pcm16[offset:offset + step], reset and not parts, generation,
                                                   "reply:front", lookahead=ahead)
            parts.append(frames)
        frames = await asyncio.to_thread(np.concatenate, parts) if parts else np.zeros((0, 1, 1, 3), np.uint8)
        if final and len(frames):
            speech_frames = (len(audio48) * FPS + 47999) // 48000
            first = speech_frames + int(0.16 * FPS)
            loop = self.timeline.loop("front")
            targets = loop.frames if loop.ready and loop.finalized else None
            extra = 0
            emitted = 0
            if targets is not None:
                end, distance = await asyncio.to_thread(closest_loop_end, frames, targets, first)
                # If silence has not returned to a compatible pose, continue the
                # same model state. Never manufacture a dissolve or repeat a frame.
                while distance > 6.0 and extra < 2 and generation == self.timeline.generation:
                    if publish is not None:
                        # Do not withhold ready speech while finding its ending.
                        # Commit continuous real motion before requesting more;
                        # subsequent endpoint search cannot rewind published frames.
                        length = len(frames) * 48000 // FPS
                        ready_audio = np.pad(audio48, (0, max(0, length-len(audio48))))
                        publish(frames[emitted:], ready_audio[emitted*48000//FPS:length])
                        emitted = len(frames)
                        first = max(first, emitted)
                    continuation, _ = await self.renderer.render(
                        np.zeros(self.renderer.samples, np.int16), False, generation, "reply:front")
                    parts.append(continuation)
                    frames = await asyncio.to_thread(np.concatenate, (frames, continuation))
                    extra += 1
                    end, distance = await asyncio.to_thread(closest_loop_end, frames, targets, first)
                self.metrics.setdefault("reply_endings", []).append(
                    {"cut_delta": round(distance, 3), "extra_chunks": extra,
                     "silent_seconds": round(max(0,end-speech_frames)/FPS, 3)})
                self.metrics["reply_endings"] = self.metrics["reply_endings"][-100:]
            else:
                end = await asyncio.to_thread(closest_anchor_end, frames, self.anchor("front"), first)
            duration_samples = end * 48000 // FPS
            audio48 = np.pad(audio48[:duration_samples], (0, max(0, duration_samples - len(audio48))))
            frames, audio48 = frames[emitted:end], audio48[emitted*48000//FPS:]
        else:
            audio48 = audio48[:int(round(len(frames) / FPS * 48000))]
        return frames, audio48, len(parts)

    # ------------------------------------------------------------------- cache
    def _cache_dir(self) -> Path | None:
        if not self.persona_id:
            return None
        return CACHE_DIR / self.persona_id / "assistant-cache"

    def _fingerprint(self, **extra) -> str:
        """Cached footage is only valid for the exact inputs that produced it: the
        portrait as uploaded, the restoration settings, the renderer model and chunk
        spec, the frame rate, plus whatever the caller adds (voice, pose, phrases)."""
        parts = {"v": CACHE_VERSION, "portrait": self.portrait_digest, "enhance": self.enhance,
                 "renderer": self.renderer.fingerprint(), "fps": FPS, **extra}
        return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]

    def _idle_file(self, pose: str) -> Path | None:
        directory = self._cache_dir()
        if directory is None:
            return None
        seconds = IDLE_SECONDS if pose == "front" else WORKING_IDLE_SECONDS
        posed = {"working": WORKING_POSE, "thinking": THINKING_POSE}.get(pose)
        loop_frames = {"working": READING_FRAMES, "thinking": THINKING_FRAMES}.get(pose)
        return directory / f"idle-{pose}-{self._fingerprint(kind='idle', pose=pose, seconds=seconds, posed=posed, loop=loop_frames)}.npz"

    def _clip_prefix(self) -> str:
        engine = {} if self.engine == "xtts" else {"engine": self.engine}       # XTTS keeps its existing cache keys
        if engine and not (self.voice_digest or "").startswith("stock:"):
            engine["reference"] = RECORDED_REFERENCE       # cloning engines copy the person's own recording
        if CLIP_TAKES > 1:
            engine["takes"] = CLIP_TAKES                   # calmest of several renders: re-render single takes
        return self._fingerprint(kind="clip", speech_policy=SPEECH_POLICY, **engine, language=self.language, voice=self.voice or "", voice_digest=self.voice_digest,
                                 posed=WORKING_POSE if self.working_pose else None, tail_seconds=CLIP_TAIL_SECONDS)

    def _clips_subdir(self) -> str:
        """One directory per engine: saving a clip prunes other prefixes in its directory."""
        return "clips" if self.engine == "xtts" else f"clips-{self.engine}"

    def _clip_file(self, kind: str, text: str) -> Path | None:
        directory = self._cache_dir()
        if directory is None:
            return None
        return directory / self._clips_subdir() / f"{self._clip_prefix()}-{hashlib.sha256(f'{kind}|{text}'.encode()).hexdigest()[:10]}.npz"

    def _working_portrait_file(self) -> Path | None:
        directory = self._cache_dir()
        if directory is None:
            return None
        return directory / f"portrait-working-{self._fingerprint(kind='portrait', posed=WORKING_POSE)}.png"

    def _turn_file(self) -> Path | None:
        directory = self._cache_dir()
        if directory is None:
            return None
        return directory / f"turn-{self._fingerprint(kind='turn', posed=WORKING_POSE, steps=TURN_FRAMES)}.npz"

    async def load_turn(self) -> bool:
        path = self._turn_file()
        if path is None or not path.exists():
            return False
        try:
            data = await asyncio.to_thread(np.load, str(path))
            self.turn_down = data["down"]
            self.turn_up = self.turn_down[::-1].copy()
            return True
        except Exception:
            return False

    async def make_turn(self) -> bool:
        """Frames of the head turning from the camera to the tablet (LivePortrait), sized
        like the renderer's frames; played forward to look down and backward to look up."""
        if not self.working_pose:
            return False
        try:
            response = await self.client.post(f"{RENDERER}/portrait/pose", json={
                "image_b64": base64.b64encode((self.directory / "image.png").read_bytes()).decode(), **WORKING_POSE,
                "steps": TURN_FRAMES, "size": int(self.renderer.spec.get("height") or 512)}, timeout=120)
            if response.status_code != 200:
                return False
            count, height, width = (int(response.headers[k]) for k in ("X-Frames", "X-Height", "X-Width"))
            self.turn_down = np.frombuffer(response.content, dtype=np.uint8).reshape(count, height, width, 3).copy()
            self.turn_up = self.turn_down[::-1].copy()
            path = self._turn_file()
            if path is not None:
                await self._save_npz(path, down=self.turn_down)
                for stale in path.parent.glob("turn-*.npz"):
                    if stale != path:
                        stale.unlink(missing_ok=True)
            return True
        except (httpx.HTTPError, ValueError, OSError) as exc:
            self.metrics["prepare"]["turn_error"] = f"{type(exc).__name__}: {exc}"
            return False

    async def make_reading_loop(self) -> bool:
        """The working idle: LivePortrait animates the posed portrait reading (eyes
        scanning, slight head drift, blinks) as a periodic loop; frame 0 is the pose the
        turn footage arrives at."""
        if not self.working_pose:
            return False
        try:
            response = await self.client.post(f"{RENDERER}/portrait/pose", json={
                "image_b64": base64.b64encode((self.directory / "image.png").read_bytes()).decode(), **WORKING_POSE,
                "motion": "reading", "frames": READING_FRAMES, "size": int(self.renderer.spec.get("height") or 512)}, timeout=300)
            if response.status_code != 200:
                self.metrics["prepare"]["reading_error"] = response.status_code
                return False
            count, height, width = (int(response.headers[k]) for k in ("X-Frames", "X-Height", "X-Width"))
            loop = self.timeline.loop("working")
            loop.frames = np.frombuffer(response.content, dtype=np.uint8).reshape(count, height, width, 3).copy()
            loop.finalized, loop.wrap_blend, loop.cursor = True, 0, 0
            self.metrics["prepare"]["reading_seconds"] = float(response.headers.get("X-Seconds", 0))
            await self._save_idle("working")
            return True
        except (httpx.HTTPError, ValueError, OSError) as exc:
            self.metrics["prepare"]["reading_error"] = f"{type(exc).__name__}: {exc}"
            return False

    async def make_thinking_loop(self) -> bool:
        """The thinking idle: LivePortrait animates the front portrait glancing up and to
        the side, wandering there, and coming back to the camera with a small nod. It
        starts and ends at rest, so it joins the front footage with a cut."""
        try:
            response = await self.client.post(f"{RENDERER}/portrait/pose", json={
                "image_b64": base64.b64encode((self.directory / "image.png").read_bytes()).decode(), **THINKING_POSE,
                "motion": "thinking", "frames": THINKING_FRAMES, "size": int(self.renderer.spec.get("height") or 512)}, timeout=300)
            if response.status_code != 200:
                self.metrics["prepare"]["thinking_error"] = response.status_code
                return False
            count, height, width = (int(response.headers[k]) for k in ("X-Frames", "X-Height", "X-Width"))
            loop = self.timeline.loop("thinking")
            loop.frames = np.frombuffer(response.content, dtype=np.uint8).reshape(count, height, width, 3).copy()
            loop.finalized, loop.wrap_blend, loop.cursor = True, 0, 0
            self.metrics["prepare"]["thinking_seconds"] = float(response.headers.get("X-Seconds", 0))
            await self._save_idle("thinking")
            return True
        except (httpx.HTTPError, ValueError, OSError) as exc:
            self.metrics["prepare"]["thinking_error"] = f"{type(exc).__name__}: {exc}"
            return False

    def turn_head(self, at: float, direction: str, generation: int) -> float:
        """Schedule the head turn starting at `at` and switch the idle loop with it.
        Returns when the turn ends (= `at` when no turn footage exists)."""
        frames = self.turn_down if direction == "down" else self.turn_up
        mode = "working" if direction == "down" else "front"
        if frames is None or not len(frames):
            self.timeline.set_mode(at, mode, generation)
            return at
        placed = self.timeline.schedule(at, np.zeros(int(len(frames) / FPS * 48000), np.int16), frames, generation, tag="turn")
        self.timeline.set_mode(at, mode, generation)
        return placed[1] if placed else at

    async def _save_npz(self, path: Path | None, **arrays) -> None:
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        await asyncio.to_thread(np.savez, str(tmp), **arrays)
        tmp.rename(path)

    async def _save_idle(self, pose: str) -> None:
        loop = self.timeline.loop(pose)
        path = self._idle_file(pose)
        if path is None or not loop.ready or not loop.finalized:
            return
        if pose == "front" and self.metrics.get("bounded_listening_idle"):
            # The loop is the reviewed listening take, not this cache's render: writing it
            # here would replace the render it is hash-bound to and disable it next session.
            return
        await self._save_npz(path, idle=loop.frames, finalized=np.array(True), wrap_blend=np.array(loop.wrap_blend))
        for stale in path.parent.glob(f"idle-{pose}-*.npz"):
            if stale != path:
                stale.unlink(missing_ok=True)
        if pose == "front":
            for legacy in path.parent.glob("idle-??-*.npz"):   # files from before per-pose naming
                legacy.unlink(missing_ok=True)

    async def _load_idle(self, pose: str) -> bool:
        path = self._idle_file(pose)
        if path is None or not path.exists():
            return False
        try:
            data = await asyncio.to_thread(np.load, str(path))
            loop = self.timeline.loop(pose)
            loop.frames = data["idle"]
            loop.finalized = bool(data["finalized"]) if "finalized" in data else True
            loop.wrap_blend = int(data["wrap_blend"]) if "wrap_blend" in data else 2
            if pose == "front":
                from .transition_cache import listening_frames
                loop.frames, refined = await asyncio.to_thread(listening_frames, path, loop.frames)
                if refined:
                    loop.finalized, loop.wrap_blend = True, 0
                    self.metrics["bounded_listening_idle"] = True
                    try:
                        manifest = json.loads((path.parent / "listening" / "manifest.json").read_text())
                        loop.joinable = blink_free(len(loop.frames), FPS, manifest.get("blink_times_seconds"))
                    except (OSError, ValueError):
                        loop.joinable = None
                else:
                    self.stabilize_front_idle()
            return True
        except Exception:
            return False

    async def _save_clip(self, clip: Clip) -> None:
        path = self._clip_file(clip.kind, clip.text)
        if path is None:
            return
        await self._save_npz(path, audio48=clip.audio48, frames=clip.frames, text=np.array(clip.text),
                             kind=np.array(clip.kind), pose=np.array(clip.pose))
        prefix = self._clip_prefix()
        for stale in path.parent.glob("*.npz"):
            if not stale.name.startswith(prefix):
                stale.unlink(missing_ok=True)
        for legacy in path.parent.parent.glob("ack-*.npz"):
            legacy.unlink(missing_ok=True)

    async def _load_clips(self) -> int:
        directory = self._cache_dir()
        if directory is None or not (directory / self._clips_subdir()).exists():
            return 0
        prefix = self._clip_prefix()
        anchor = self.timeline.loop("thinking").anchor
        loaded = 0
        for path in sorted((directory / self._clips_subdir()).glob(f"{prefix}-*.npz")):
            try:
                # Off the event loop: arrays are read lazily and the transition check hashes
                # whole files; either would hold up video when an engine is switched mid-call.
                clip, refined, error = await asyncio.to_thread(_read_clip, path, anchor)
            except Exception:
                continue
            if error:
                self.metrics["transition_cache_errors"] = self.metrics.get("transition_cache_errors", 0) + 1
            if refined:
                self.metrics["refined_transition_clips"] = self.metrics.get("refined_transition_clips", 0) + 1
            if clip.kind in self.clips:
                self.clips[clip.kind].append(clip)
                loaded += 1
        return loaded

    def has_clip(self, kind: str, text: str) -> bool:
        return any(c.text == text for c in self.clips[kind])

    def clip_count(self) -> int:
        return sum(len(v) for v in self.clips.values())

    def stabilize_front_idle(self) -> None:
        """Keep the listening loop close to the pose where spoken clips begin."""
        loop = self.timeline.loop("front")
        if not loop.finalized or not loop.ready or self.metrics.get("bounded_listening_idle"):
            return
        end = stable_idle_end(loop.frames, FPS, FRONT_IDLE_MAX_DELTA, min_seconds=FRONT_IDLE_MIN_SECONDS)
        if end < len(loop.frames) and loop.cursor < end:
            self.metrics["front_idle_trimmed_frames"] = len(loop.frames) - end
            loop.frames = loop.frames[:end]

    # --------------------------------------------------------------- preparing
    async def prepare(self) -> dict:
        """Open the renderer and get a face on screen fast: cached idle footage and clips
        when this persona has been used before, otherwise two chunks of idle motion now
        and the rest in the background."""
        started = time.monotonic()
        info = await self.renderer.open(self.directory / "image.png")
        t_open = time.monotonic()
        working_file = self._working_portrait_file()
        if PROGRESS_FILLERS and WORKING_POSE_ENABLED and working_file is not None and working_file.exists():
            # The posed portrait is cached: open it now so cached working clips match it.
            (self.directory / "image-working.png").write_bytes(working_file.read_bytes())
            try:
                await self.renderer.open(self.directory / "image-working.png", "working")
                self.working_pose = True
                await self.load_turn()
            except httpx.HTTPError:
                self.working_pose = False
        cached = {"idle": await self._load_idle("front"), "working_idle": self.working_pose and await self._load_idle("working"),
                  "thinking_idle": PROGRESS_FILLERS and await self._load_idle("thinking"), "clips": await self._load_clips()}
        if not cached["idle"]:
            self.timeline.add_idle(await self.render_all(np.zeros(self.renderer.samples * IDLE_CHUNKS, np.int16), "idle:front"), False)
        self.metrics["prepare"] = {
            "cached": cached, "renderer_open_seconds": round(t_open - started, 2),
            "idle_seconds_ready": round(self.timeline.idle_seconds(), 2), "idle_finalized": self.timeline.loop("front").finalized,
            "ack_ready": bool(self.clips["opener_think"] or self.clips["opener_lookup"]), "clips": self.clip_count(),
            "working_pose": self.working_pose,
            "chunk": {k: info[k] for k in ("frames_per_chunk", "samples_per_chunk", "seconds_per_chunk")},
            "total_seconds": round(time.monotonic() - started, 2)}
        self.background = asyncio.create_task(self.finish_prepare())
        return self.metrics["prepare"]

    def _plan_texts(self) -> list[tuple[str, str]]:
        """Clips in the order the user needs them: first opener, a few beats and closers so
        a working phase can happen, bridges, then the rest of the repertoire."""
        texts = {kind: filler_texts(self.language, kind) for kind in KIND_POSE}
        order = [("opener_lookup", 0), ("opener_think", 0), ("ack_quick", 0), ("ack_long", 0)]
        order += [("ack_quick", i) for i in range(1, 3)] + [("ack_long", i) for i in range(1, 3)]
        order += [("closer", i) for i in range(2)] + [("beat", i) for i in range(3)] + [("beat_front", i) for i in range(2)]
        order += [("bridge", i) for i in range(2)]
        order += [("opener_lookup", i) for i in range(1, 8)] + [("opener_think", i) for i in range(1, 8)]
        order += [("beat", i) for i in range(3, 8)] + [("beat_front", i) for i in range(2, 8)]
        order += [("bridge", i) for i in range(2, 8)] + [("closer", i) for i in range(2, 8)]
        plan, seen = [], set()
        for kind, index in order:
            if not WORKING_POSE_ENABLED and kind in {"opener_lookup", "beat", "bridge"}:
                continue
            if not CLOSERS_ENABLED and kind == "closer":
                continue
            if index < len(texts[kind]) and (kind, texts[kind][index]) not in seen:
                seen.add((kind, texts[kind][index]))
                plan.append((kind, texts[kind][index]))
        return plan

    async def make_clip(self, kind: str, text: str) -> None:
        """Synthesize and render one filler clip in the pose its kind calls for."""
        pose = KIND_POSE[kind] if (self.working_pose and self.renderer.has_pose("working")) else "front"
        pcm = await self.speak(text, pause=0.0)          # the silent tail below is the clip's only silence
        speech16 = resample(pcm, 24000, 16000)
        # Give the renderer real silent input to close the mouth and return toward
        # rest. A crossfade between face images duplicates eyes and mouth shapes.
        tail16 = np.zeros(int(CLIP_TAIL_SECONDS * 16000), np.int16)
        frames, best = None, None
        for take in range(CLIP_TAKES):
            candidate = await self.render_all(np.concatenate((speech16, tail16)), f"{kind}:{pose}", pose)
            if not len(candidate):
                continue
            score = await asyncio.to_thread(motion_spikes, candidate)
            if best is None or score < best:
                frames, best = candidate, score
            if score[0] == 0 or self.closed:
                break
        if frames is None:
            return
        self.metrics.setdefault("clip_takes", []).append({"kind": kind, "text": text[:40], "lurch_frames": best[0],
                                                         "max_change": round(best[1], 2), "takes": take + 1})
        audio48 = resample(pcm, 24000, 48000)
        speech_frames = (len(audio48) * FPS + 47999) // 48000
        earliest = speech_frames + int(0.16 * FPS)
        frames = frames[:await asyncio.to_thread(closest_anchor_end, frames, self.anchor(pose), earliest)]
        duration_samples = len(frames) * 48000 // FPS
        audio48 = np.pad(audio48[:duration_samples], (0, max(0, duration_samples - len(audio48))))
        clip = Clip(kind, text, audio48, frames, pose)
        self.clips[kind].append(clip)
        await self._save_clip(clip)
        self.notify("filler_ready", kind=kind, count=len(self.clips[kind]), clips=self.clip_count())

    def glance(self) -> tuple:
        """The thinking loop's rest frames and shortcuts (glance_profile), measured once per loop."""
        loop = self.timeline.loop("thinking")
        if getattr(self, "_glance", (None,))[0] is not loop.frames:
            self._glance = (loop.frames, glance_profile(loop.frames))
        return self._glance[1]

    def anchor(self, pose: str):
        """The rest frame of `pose`: the first idle frame, which every reset render starts from."""
        return self.timeline.loop(pose).anchor

    async def grow_idle(self, pose: str, target_seconds: float) -> None:
        """Grow the idle loop of `pose` as one continuous take to `target_seconds`, then
        cut it at its best loop point. A turn in between moves the renderer's motion
        state, so the take cannot continue: a take already longer than MIN_IDLE_SECONDS
        is finalized as it is, a shorter one starts over from the rest pose."""
        loop = self.timeline.loop(pose)
        target = int(target_seconds * FPS)
        motion = f"idle:{pose}"
        while not loop.finalized and not self.closed:
            if self.turn_active():
                await asyncio.sleep(0.5)
                continue
            async with self.renderer.lock:
                if self.turn_active():
                    continue
                continuous = self.renderer.motion == motion
                replace = False
                if not continuous and loop.ready:
                    if loop.finalize(MIN_IDLE_SECONDS, FPS):
                        break
                    replace = True                    # retain the old take while the replacement renders
                frames, _ = await self.renderer.render_locked(np.zeros(self.renderer.samples, np.int16), not continuous,
                                                              self.timeline.generation, motion, pose)
            if replace:
                loop.restart()                         # swap only after the new frames are available
            loop.add(frames)
            if loop.frame_count >= target:
                loop.finalize(min(MIN_IDLE_SECONDS, target_seconds / 2), FPS)
        if not self.closed and loop.finalized and loop.frame_count >= MIN_IDLE_SECONDS * FPS:
            await self._save_idle(pose)
        if pose == "front":
            self.stabilize_front_idle()

    async def open_working_pose(self) -> bool:
        """Make (or load) the portrait looking down at a tablet and open it on the renderer."""
        if not WORKING_POSE_ENABLED or self.working_pose:
            return self.working_pose
        target = self.directory / "image-working.png"
        cached = self._working_portrait_file()
        try:
            if cached is not None and cached.exists():
                target.write_bytes(cached.read_bytes())
            else:
                started = time.monotonic()
                response = await self.client.post(f"{RENDERER}/portrait/pose", json={
                    "image_b64": base64.b64encode((self.directory / "image.png").read_bytes()).decode(), **WORKING_POSE}, timeout=120)
                if response.status_code != 200:
                    self.metrics["prepare"]["working_pose_error"] = response.status_code
                    return False
                target.write_bytes(response.content)
                if cached is not None:
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    cached.write_bytes(response.content)
                self.metrics["prepare"]["working_pose_seconds"] = round(time.monotonic() - started, 2)
            await self.renderer.open(target, "working")
            self.working_pose = True
        except (httpx.HTTPError, OSError) as exc:
            self.metrics["prepare"]["working_pose_error"] = f"{type(exc).__name__}: {exc}"
            return False
        self.metrics["prepare"]["working_pose"] = True
        return True

    async def finish_prepare(self) -> None:
        """Background preparation, in the order the user needs it: the first opener (what
        they hear when they stop talking), the idle loop, the posed portrait and its idle
        loop, then the filler repertoire. Yields to turns; everything is cached."""
        try:
            if self.greeting and not self.has_clip("greeting", self.greeting):
                await self.make_clip("greeting", self.greeting)
            await self.greet()
            plan = self._plan_texts()
            opening = filler_texts(self.language, "opener_think")
            first = plan[:2] if PROGRESS_FILLERS else ([("opener_think", opening[0])] if opening else [])
            for kind, text in first:
                if not self.has_clip(kind, text):
                    await self.make_clip(kind, text)
            await self.grow_idle("front", IDLE_SECONDS)
            if not PROGRESS_FILLERS:
                self.notify("ready", idle_seconds=round(self.timeline.idle_seconds(), 1), clips=self.clip_count(),
                            working_pose=False, thinking=False)
                return
            if not self.timeline.loop("thinking").ready:
                await self.make_thinking_loop()
            self.metrics["prepare"].update(idle_seconds_final=round(self.timeline.idle_seconds(), 2),
                                           idle_finalized=self.timeline.loop("front").finalized)
            if await self.open_working_pose():
                if self.turn_down is None:
                    await self.make_turn()
                if not self.timeline.loop("working").ready and not await self.make_reading_loop():
                    await self.grow_idle("working", WORKING_IDLE_SECONDS)      # no LivePortrait loop: FlashHead idle at the pose
                self.metrics["prepare"]["working_idle_seconds"] = round(self.timeline.idle_seconds("working"), 2)
            for kind, text in plan:
                if self.closed:
                    return
                if not self.has_clip(kind, text):
                    await self.make_clip(kind, text)
            self.notify("ready", idle_seconds=round(self.timeline.idle_seconds(), 1), clips=self.clip_count(),
                        working_pose=self.working_pose, thinking=self.timeline.loop("thinking").ready)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.metrics["renderer_errors"] += 1
            self.metrics["prepare"]["error"] = f"{type(exc).__name__}: {exc}"
            print(json.dumps({"event": "assistant_prepare_failed", "session": self.id, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
            self.notify("error", message=f"background preparation failed: {exc}")

    # ------------------------------------------------------------------- turns
    def interrupt(self):
        self.metrics["interruptions"] += 1
        self.timeline.interrupt()
        if self.turn and not self.turn.done():
            self.turn.cancel()
        self.notify("listening")

    async def set_engine(self, engine: str) -> None:
        """Switch the speech engine for the following turns. Its cached fillers load at once;
        missing ones render in the background (until then turns go without an opener, so the
        voice never changes mid-turn)."""
        if engine not in VOICE_ENGINES or engine == self.engine or self.closed:
            return
        if self.voice_task and not self.voice_task.done():
            self.voice_task.cancel()
        self.engine = engine
        self.clips = {kind: [] for kind in KIND_POSE}
        self.last_used.clear()
        loaded = await self._load_clips()
        self.metrics.setdefault("engine_switches", []).append({"engine": engine, "cached_clips": loaded})
        self.notify("voice", engine=engine, clips=self.clip_count(), preparing=True)
        self.voice_task = asyncio.create_task(self.prepare_voice(engine))

    async def prepare_voice(self, engine: str) -> None:
        try:
            opening = filler_texts(self.language, "opener_think")
            plan = self._plan_texts() if PROGRESS_FILLERS else [("opener_think", t) for t in opening]
            for kind, text in plan:
                if self.closed or self.engine != engine:
                    return
                if not self.has_clip(kind, text):
                    await self.make_clip(kind, text)
            self.notify("voice", engine=engine, clips=self.clip_count(), preparing=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.notify("error", message=f"{VOICE_ENGINE_LABELS.get(engine, engine)} fillers failed: {exc}")

    async def greet(self) -> bool:
        """Say the greeting once, when the browser is connected and the clip is ready, unless
        the user has already started a turn. It joins the history so the model knows who it
        introduced itself as."""
        if self.greeted or not self.connected or self.closed or self.turn is not None:
            return False
        clip = next((c for c in self.clips["greeting"] if c.text == self.greeting), None)
        tl = self.timeline
        if clip is None or not tl.loop("front").ready or tl.active(tl.now()) is not None:
            return False
        self.greeted = True
        at = tl.match_idle_start(tl.now() + 0.1, clip.frames[0])
        placed = tl.schedule(at, clip.audio48, clip.frames, tl.generation, tag="filler")
        if not placed:
            return False
        self.last_playout_start = placed[0]
        self.history.append({"role": "assistant", "content": clip.text})
        self.metrics["greeting"] = {"text": clip.text, "at": round(placed[0], 2)}
        self.notify("greeting", text=clip.text, seconds=round(placed[1] - placed[0], 2))
        return True

    async def greet_after_connect(self) -> None:
        await asyncio.sleep(GREETING_DELAY)
        self.connected = True
        await self.greet()

    def pick(self, kind: str) -> Clip | None:
        """A prepared clip of `kind`, not the one used last time when there is a choice."""
        clips = self.clips.get(kind) or []
        if not clips:
            return None
        choices = [c for c in clips if c.text != self.last_used.get(kind)] or clips
        clip = random.choice(choices)
        self.last_used[kind] = clip.text
        return clip

    def predict_wait(self, text: str | None, now: float, timings: dict, t0: float) -> float | None:
        """Seconds from `now` until the answer can start: its first verified audio (this
        engine's measured delay after the text), a rendered chunk, the playback margin and a
        per-word cost, plus the median error of this engine's recent predictions in this
        session (self-correcting). None without the text."""
        spec = getattr(self.renderer, "spec", None)
        if not text or not spec:
            return None
        delays = [st["first_verified_audio"] - st["reply_text"] for st in self.metrics.get("turn_stages", [])
                  if st.get("engine") == self.engine and "first_verified_audio" in st and "reply_text" in st]
        tts_first = float(np.median(delays[-5:])) if delays else TTS_FIRST_DEFAULT.get(self.engine, 2.0)
        text_at = t0 + timings.get("reply_text", now - t0)
        ratio = max(0.3, self.renderer.ratio)
        words = len(text.split())
        predicted = (text_at + tts_first + float(spec["seconds_per_chunk"]) / ratio + 1.0
                     + WAIT_PER_WORD.get(self.engine, 0.05) * max(0, words - 15))
        errors = self.metrics.get("wait_errors", {}).get(self.engine, [])
        if errors:
            predicted += float(np.median(errors[-5:]))
        return max(0.0, predicted - now)

    def record_wait_error(self, predicted_start: float | None, actual_start: float) -> None:
        if predicted_start is None:
            return
        errors = self.metrics.setdefault("wait_errors", {}).setdefault(self.engine, [])
        errors.append(round(actual_start - predicted_start, 2))
        del errors[:-10]

    def pick_ack(self, wait: float | None, guess: float | None = None):
        """The acknowledgement for a predicted wait, varied between turns: the kind whose
        phrases are the longest that still end before the answer is ready (so he is not
        mid-phrase when it is, and needs no glance after a short one). Without a prediction
        (the answer text is not in yet): this session's recent actual waits, then `guess`
        (question or remark), then the medium phrase."""
        if wait is None:
            recent = [st["scheduled_playback"] - st.get("ack_at", 0.0) for st in self.metrics.get("turn_stages", [])[-6:]
                      if "scheduled_playback" in st and st.get("engine") == self.engine]
            wait = float(np.median(recent)) if recent else guess
        kinds = [k for k, _ in ACK_KINDS if self.clips.get(k)]
        kind = "opener_think" if "opener_think" in kinds or not kinds else kinds[0]
        if wait is not None and kinds:
            length = {k: float(np.median([c.seconds for c in self.clips[k]])) for k in kinds}
            fitting = [k for k in kinds if length[k] <= wait - 0.3]
            kind = max(fitting, key=length.get) if fitting else min(kinds, key=length.get)
        clip = self.pick(kind) if self.clips.get(kind) else None
        return clip or self.pick("opener_think"), kind

    def pick_opener(self):
        """An opener and the mode it announces: "think" (glance away, beats to camera) or
        "lookup" (turn to the notes card). Modes alternate when both are prepared."""
        kinds = ("opener_think", "opener_lookup") if PROGRESS_FILLERS and WORKING_POSE_ENABLED else ("opener_think",)
        modes = [kind for kind in kinds if self.clips.get(kind)]
        if not modes:
            return None, "think"
        last = self.last_used.get("opener_mode")
        kind = random.choice([m for m in modes if m != last] or modes)
        self.last_used["opener_mode"] = kind
        return self.pick(kind), OPENER_MODE[kind]

    async def fill_gap(self, plan: dict, state: dict, generation: int, t0: float) -> None:
        """Fill the wait between the opener and the reply the way a person looking
        something up would: turn to the tablet, say short progress utterances with
        pauses between them (beats and the occasional longer bridge), and when the
        reply is ready cut whatever is still being said, say a short closer facing the
        user, and hand over. Clips are scheduled just in time so the plan can adapt."""
        tl = self.timeline
        cursor = plan["opener_end"]
        lookup = plan["mode"] == "lookup"
        pattern = itertools.cycle(["beat", "bridge", "beat", "beat", "bridge"])
        away = False                                 # the persona has left the camera (card or thought)
        think = tl.loop("thinking")
        turn_budget = len(self.turn_up) / FPS if (lookup and self.turn_up is not None) else 0.0
        closer_budget = max((clip.seconds for clip in self.clips["closer"]), default=0.0) if CLOSERS_ENABLED else 0.0
        return_budget = turn_budget + closer_budget + 0.25

        def glance_skipped(now: float) -> bool:
            """Stay facing the user instead of glancing away when the answer is moments off:
            its audio is already arriving (or it is scheduled) within GLANCE_SKIP_SECONDS of
            the acknowledgement ending. A glance must play out before the answer, so it cost
            ~2.4 s on short answers. If the answer is not scheduled by then, glance after all."""
            if now > plan["opener_end"] + GLANCE_SKIP_SECONDS:
                return False
            if state["reply_start"] is not None:
                return state["reply_start"] - plan["opener_end"] <= GLANCE_SKIP_SECONDS
            if plan.get("predicted_start") is not None:
                return plan["predicted_start"] - plan["opener_end"] <= GLANCE_SKIP_SECONDS
            return bool(state["total"])
        progress_deadline = t0 + PROGRESS_HORIZON_SECONDS
        try:
            while generation == tl.generation and not self.closed:
                start = state["reply_start"]
                if start is not None:
                    closer = self.pick("closer") if CLOSERS_ENABLED else None
                    closer_len = closer.seconds if closer else 0.0
                    turn_len = len(self.turn_up) / FPS if (away and lookup and self.turn_up is not None) else 0.0
                    closer_at = start - closer_len - 0.15 if closer else start
                    return_at = closer_at - turn_len - 0.02
                    if FILLER_CUTOFF:
                        # A filler still talking at the hand-back is cut off with a fade (one that
                        # barely started is dropped); later ones are dropped. The adaptive join
                        # covers the pose difference at the cut.
                        cut_at = max(plan["opener_end"], return_at)
                        cut, _ = tl.truncate(cut_at, "filler")
                        self.metrics["fillers"].append({"kind": "cut", "at": round(cut_at - t0, 2), "clips_cut": cut})
                    last_filler_end = max([plan["opener_end"]] + [clip[1] for clip in tl.clips_tagged("filler")])
                    # Keep the thinking/reading pose on screen until the return
                    # gesture is needed. Returning as soon as the reply is planned
                    # leaves the person staring at the camera for several seconds.
                    if away and lookup:
                        back = self.turn_head(max(last_filler_end + 0.02, return_at), "up", generation)
                    else:
                        back = max(last_filler_end, closer_at if closer else start)
                        tl.set_mode(back, "front", generation)
                    if closer and max(back, closer_at) + closer_len + 0.15 <= start:
                        at = max(back, closer_at)
                        tl.schedule(at, closer.audio48, closer.frames, generation, tag="filler")
                        self.notify("filler", kind="closer", text=closer.text)
                        self.metrics["fillers"].append({"kind": "closer", "text": closer.text, "at": round(at - t0, 2)})
                    self.metrics["fillers"].append({"kind": "handoff", "at": round(back - t0, 2), "mode": plan["mode"], "away": away})
                    return
                now = tl.now()
                if not away and now >= plan["opener_end"] - 0.5:
                    if lookup and tl.loop("working").ready:
                        cursor = max(cursor, self.turn_head(plan["opener_end"] + 0.1, "down", generation))
                        away = True
                        self.notify("working", mode="lookup")
                    elif not lookup and think.ready and not glance_skipped(now):
                        tl.set_mode(max(plan["opener_end"], now + 0.04), "thinking", generation)
                        away = True
                        self.notify("working", mode="think")
                if not away:
                    pass                                 # nothing is said between the opener and leaving the camera
                elif lookup:
                    if cursor - now < 3.2 and cursor < progress_deadline - 1.0 and not state["total"]:
                        kind = next(pattern)
                        clip = self.pick(kind) or self.pick("beat") or self.pick("bridge")
                        if clip is not None:
                            at = max(cursor + random.uniform(1.0, 3.0), now + 0.3)      # a person pauses between remarks
                            placed = (tl.schedule(at, clip.audio48, clip.frames, generation, tag="filler")
                                      if at + clip.seconds + return_budget <= progress_deadline else None)
                            if placed:
                                cursor = placed[1]
                                self.notify("filler", kind=clip.kind, text=clip.text)
                                self.metrics["fillers"].append({"kind": clip.kind, "text": clip.text, "at": round(at - t0, 2)})
                        else:
                            cursor = now + 1.0
                else:
                    # Thinking: a short beat to camera when the loop has brought the face back
                    # (after THINK_RETURN_AT of its cycle); the loop then restarts with a glance away.
                    at_camera = think.cursor >= int(THINK_RETURN_AT * len(think.frames))
                    # Once the answer's audio is arriving the reply is moments away: a new beat
                    # would only make it wait for "okay, one second" to finish.
                    if (at_camera and not state["total"] and now >= cursor + random.uniform(1.0, 2.0) and tl.active(now) is None
                            and now < progress_deadline - 1.0):
                        clip = self.pick("beat_front")
                        if clip is not None:
                            at = now + 0.15
                            placed = (tl.schedule(at, clip.audio48, clip.frames, generation, tag="filler")
                                      if at + clip.seconds + return_budget <= progress_deadline else None)
                            if placed:
                                cursor = placed[1]
                                self.notify("filler", kind=clip.kind, text=clip.text)
                                self.metrics["fillers"].append({"kind": clip.kind, "text": clip.text, "at": round(now + 0.15 - t0, 2)})
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            import traceback
            print(json.dumps({"event": "assistant_filler_failed", "session": self.id, "error": f"{type(exc).__name__}: {exc}",
                              "trace": traceback.format_exc()[-1500:]}), flush=True)
            self.metrics["renderer_errors"] += 1
            self.notify("error", message=f"filler plan failed: {exc}")

    async def reply(self, samples: np.ndarray, generation: int):
        tl = self.timeline
        t0 = tl.now()
        self.metrics["turns"] += 1
        timings = {"generation": generation, "t0": round(t0, 3), "engine": self.engine}
        self.metrics.setdefault("turn_stages", []).append(timings)
        self.metrics["turn_stages"] = self.metrics["turn_stages"][-12:]

        def mark_stage(name):
            if name not in timings:
                timings[name] = round(tl.now() - t0, 3)
                self.notify("pipeline_stage", stage=name, seconds=timings[name], generation=generation)

        turn_dir = self.directory / uuid.uuid4().hex
        turn_dir.mkdir()
        path = turn_dir / "input.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(samples.astype(np.int16).tobytes())
        self.notify("thinking")
        state = {"reply_start": None, "offset": 0.0, "total": 0, "tts_done": False, "chunks": 0}
        # 1. Plan then speak on the backend; audio arrives as PCM events.
        queue: asyncio.Queue = asyncio.Queue()
        reply_text = {"text": ""}
        heard_text = {"text": ""}
        text_ready = asyncio.Event()                     # the answer's text
        words_ready = asyncio.Event()                    # the user's words

        async def receive():
            try:
                async with self.client.stream(
                    "POST", f"{BACKEND}/assistant/respond",
                    json={"audio_path": str(path), "language": self.language, "voice": self.voice,
                          "persona_id": self.persona_id, "engine": self.engine,
                          "history": [m for m in self.history[-12:] if m.get("content")]},
                    headers={"x-owner-id": self.owner}, timeout=120,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line or generation != tl.generation:
                            continue
                        event = json.loads(line)
                        kind = event["type"]
                        if kind == "transcript":
                            mark_stage("transcript")
                            heard_text["text"] = event["text"]
                            words_ready.set()
                            self.notify("transcript", text=event["text"])
                            self.history += [{"role": "user", "content": event["text"]}]
                        elif kind == "reply":
                            mark_stage("reply_text")
                            reply_text["text"] = event["text"]
                            text_ready.set()
                            words_ready.set()
                            self.notify("reply", text=event["text"])
                        elif kind == "audio":
                            mark_stage("first_verified_audio")
                            await queue.put(np.frombuffer(base64.b64decode(event["pcm_b64"]), dtype=np.int16))
                            if "verified_match" in event and (event.get("fallback") or event["takes"] > 1):
                                check = {"text": event.get("text", "")[:80], "match": round(float(event["verified_match"]), 2),
                                         "takes": int(event["takes"]), "fallback": bool(event.get("fallback"))}
                                self.metrics.setdefault("speech_checks", []).append(check)
                                self.notify("speech_check", **check)
                        elif kind == "products":
                            # Recommended products and where they are; the page shows them as he speaks.
                            self.notify("products", items=event.get("items", []), aisles=event.get("aisles", []),
                                        notice=event.get("notice"))
                        elif kind == "facts":
                            # Products he is talking about, with their key specs (knowledge personas).
                            self.notify("facts", items=event.get("items", []))
                        elif kind == "error":
                            raise RuntimeError(event["message"])
                mark_stage("tts_complete")
                await queue.put(None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await queue.put(exc)

        producer = asyncio.create_task(receive())

        # 2. Acknowledge as soon as the user's words are known (~0.4 s), with a phrase sized
        #    to the predicted wait (pick_ack). The filler plan then takes over the gap in the
        #    mode the opener announced.
        try:
            await asyncio.wait_for(words_ready.wait(), ACK_WAIT_SECONDS)
        except asyncio.TimeoutError:
            pass
        if generation != tl.generation:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
            return
        predicted = self.predict_wait(reply_text["text"], tl.now(), timings, t0)
        guess = None
        if predicted is None and heard_text["text"]:
            guess = QUESTION_WAIT if looks_like_question(heard_text["text"]) else REMARK_WAIT
        if WORKING_POSE_ENABLED and PROGRESS_FILLERS:
            opener, mode = self.pick_opener()
            ack_kind = opener.kind if opener else "opener_think"
        else:
            opener, ack_kind = self.pick_ack(predicted, guess)
            mode = "think"
        plan = {"opener_end": tl.now() + 0.2, "mode": mode,
                "predicted_start": None if predicted is None else tl.now() + predicted}
        self.metrics.setdefault("ack_plans", []).append({"kind": ack_kind, "predicted_wait": None if predicted is None else round(predicted, 2),
                                                         "guess": guess, "text_known": bool(reply_text["text"])})
        self.metrics["ack_plans"] = self.metrics["ack_plans"][-20:]

        if opener is None:
            self.notify("acknowledging", seconds=0, pending=True, mode=mode)
        else:
            opener_at = tl.match_idle_start(tl.now() + 0.1, opener.frames[0])
            placed = tl.schedule(opener_at, opener.audio48, opener.frames, generation, tag="filler")
            if placed:
                plan["opener_end"] = placed[1]
                self.last_playout_start = placed[0]
                self.metrics["ack_start_seconds"].append(round(placed[0] - t0, 2))
                timings["ack_at"] = round(placed[0] - t0, 3)
                self.metrics["fillers"].append({"kind": opener.kind, "text": opener.text, "at": round(placed[0] - t0, 2), "mode": mode})
                self.notify("acknowledging", seconds=round(placed[1] - placed[0], 2), text=opener.text, mode=mode)
        filler = asyncio.create_task(self.fill_gap(plan, state, generation, t0)) if PROGRESS_FILLERS else None

        to16, to48 = StreamResampler(24000, 16000), StreamResampler(24000, 48000)
        pending16, pending48 = PcmQueue(), PcmQueue()     # TTS audio not yet rendered (renderer / playback rates)
        rendered: list = []                      # (frames, audio48k) waiting for a start time
        need = self.renderer.samples             # 16 kHz samples per renderer chunk
        skipped_at_start = tl.frames_skipped
        tts_started = None

        def take(item):
            nonlocal tts_started
            if item is None:
                state["tts_done"] = True
                pending16.push(to16.flush())
                pending48.push(to48.flush())
            elif isinstance(item, Exception):
                raise item
            else:
                tts_started = tts_started or time.monotonic()
                pending16.push(to16.push(item))
                pending48.push(to48.push(item))
                state["total"] += len(item)

        def early_start_ready() -> bool:
            """A renderer measured faster than real time (and TTS keeping ahead of
            playback) can start the reply before TTS has finished the last sentence."""
            if state["tts_done"] or not reply_text["text"] or len(self.renderer.chunk_seconds) < 3:
                return False
            if self.renderer.ratio < EARLY_START_RATIO or tts_started is None:
                return False
            produced = state["total"] / 24000
            return produced / max(1e-3, time.monotonic() - tts_started) >= EARLY_START_RATIO

        def decide_start():
            """Pick the reply start once: the earliest moment the reply can play without
            stalling given the renderer's measured rate, but not before the opener and the
            minimum head start, extending beyond the target cap when needed to avoid underruns. The filler
            plan sees it and wraps up."""
            total_seconds = state["total"] / 24000
            words = len(reply_text["text"].split())
            reply_seconds = total_seconds if state["tts_done"] else max(total_seconds, words / 2.5)
            required = head_start_required(reply_seconds, self.renderer.ratio, self.renderer.first_chunk_seconds or 1.5)
            buffered = sum(len(audio) / 48000 for _, audio in rendered)
            wait = playback_wait(reply_seconds, buffered, self.renderer.ratio, self.renderer.seconds, tail_seconds=CLIP_TAIL_SECONDS)
            start = max(plan["opener_end"] + 0.3, t0 + HEAD_START, tl.now() + wait)
            # A late decision (slow transcript or first chunk) must not schedule into the
            # past, or the opening of the reply would be skipped.
            start = max(start, tl.now() + 0.15)
            if PROGRESS_FILLERS and not FILLER_CUTOFF:
                # Without cut-off, a progress phrase already committed to the timeline
                # must finish before the head turns back and the answer begins.
                filler_end = max((clip[1] for clip in tl.clips_tagged("filler")), default=plan["opener_end"])
                turn_len = len(self.turn_up) / FPS if (mode == "lookup" and self.turn_up is not None) else 0.0
                closer_len = max((clip.seconds for clip in self.clips["closer"]), default=0.0) if CLOSERS_ENABLED else 0.0
                start = max(start, filler_end + turn_len + closer_len + 0.25)
            elif PROGRESS_FILLERS:
                # With cut-off, only the opener is never interrupted.
                start = max(start, plan["opener_end"] + 0.3)
            thinking = tl.loop("thinking")
            glance_rest = None                               # rest frames of a glance this reply hands over from
            if mode == "think" and thinking.ready:
                # Hand over on a rest frame of the glance (glance_handoff), returning early
                # along its own path when it is still on the way out. The glance shows its
                # frame `cursor` now, or (re)starts from its first frame when it next comes
                # on screen: after the filler that is playing, or after the acknowledgement.
                now = tl.now()
                cursor, glance_at = None, None
                if tl.mode_at(now) == "thinking" and tl.active(now) is None:
                    cursor, glance_at = thinking.cursor, now
                else:
                    filler_end = max((c[1] for c in tl.clips_tagged("filler") if c[1] > now), default=None)
                    if filler_end is not None and tl.mode_at(filler_end) == "thinking":
                        cursor, glance_at = 0, filler_end
                    elif start - plan["opener_end"] > GLANCE_SKIP_SECONDS and plan["opener_end"] >= now:
                        # A reply planned before the acknowledgement finishes used to cancel
                        # the upcoming glance, leaving a long stare: play it.
                        tl.set_mode(plan["opener_end"], "thinking", generation)
                        cursor, glance_at = 0, plan["opener_end"]
                if glance_at is not None and start > glance_at:
                    rest, shortcuts = self.glance()
                    glance_rest = rest
                    delay, jump = glance_handoff(cursor, start - glance_at, FPS, rest, shortcuts)
                    if jump:
                        tl.jump_loop(glance_at + jump[0] / FPS, "thinking", jump[1], generation)
                        self.metrics.setdefault("glance_shortcuts", []).append(jump[1])
                    start += delay
            # Refine the settled handoff against the actual first reply frame.
            # The glance keeps moving normally; audio and video start together.
            if rendered:
                start = tl.match_idle_start(start, rendered[0][0][0], max_wait=JOIN_SEARCH_SECONDS,
                                            allowed=glance_rest)
            mark_stage("schedule_decision")
            timings["scheduled_playback"] = round(start - t0, 3)
            timings["early_start"] = not state["tts_done"]
            state["reply_start"] = start
            self.record_wait_error(plan.get("predicted_start"), start)
            state["promised_seconds"] = reply_seconds
            tl.promise(start, start + reply_seconds, generation)
            self.metrics["reply_start_seconds"].append(round(start - t0, 2))
            self.metrics["head_start_seconds"].append(round(required, 2))
            self.metrics["render_ratio"].append(round(self.renderer.ratio, 3))
            self.notify("reply_scheduled", start_in=round(start - tl.now(), 2), head_start=round(start - t0, 2),
                        required=round(required, 2), render_ratio=round(self.renderer.ratio, 3),
                        reply_seconds=round(reply_seconds, 2), buffered_seconds=round(buffered, 2),
                        extended_wait=start - t0 > MAX_HEAD_START)

            async def announce():
                await asyncio.sleep(max(0.0, start - tl.now()))
                if generation == tl.generation:
                    self.last_playout_start = tl.now()
                    self.unanswered = None                      # the answer is audible: new speech is a new turn
                    self.notify("speaking")
            asyncio.create_task(announce())

        def place_rendered():
            while rendered:
                frames, audio48 = rendered.pop(0)
                tl.schedule(state["reply_start"] + state["offset"], audio48, frames, generation)
                state["offset"] += len(audio48) / 48000

        def publish_final_prefix(frames, audio48):
            if generation != tl.generation:
                return
            mark_stage("first_rendered_chunk")
            rendered.append((frames, audio48))
            if state["reply_start"] is None and state["tts_done"]:
                decide_start()
            if state["reply_start"] is not None:
                place_rendered()

        last_piece = False
        try:
            while True:
                while not state["tts_done"]:
                    try:
                        take(queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                if len(pending16) < need and not (state["tts_done"] and len(pending16)):
                    if state["tts_done"]:
                        break
                    take(await queue.get())
                    continue
                piece16 = pending16.pop(need)
                last_piece = state["tts_done"] and not len(pending16)
                audio48 = pending48.pop(len(pending48) if last_piece else len(piece16) * 3)
                frames, audio48, chunks = await self.render_reply_piece(
                    piece16, audio48, last_piece, generation, state["chunks"] == 0,
                    lookahead16=pending16.peek(self.renderer.lookahead_samples), publish=publish_final_prefix)
                if generation != tl.generation:
                    return
                mark_stage("first_rendered_chunk")
                state["chunks"] += chunks
                rendered.append((frames, audio48))
                # TTS can finish while the GPU renders this chunk. Observe that
                # completion now, before spending another chunk's render time.
                # The same known-duration buffer and settled-motion gates apply.
                while not state["tts_done"]:
                    try:
                        take(queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                if state["reply_start"] is None and (state["tts_done"] or early_start_ready()):
                    decide_start()
                if state["reply_start"] is not None:
                    place_rendered()
            if state["chunks"] and not last_piece:
                # A reply ending exactly on a renderer chunk has no partial final
                # piece. Render the silent continuation before returning to idle.
                frames, audio48, _ = await self.render_reply_piece(
                    np.zeros(0, np.int16), pending48.pop(len(pending48)), True, generation, False, publish=publish_final_prefix)
                if generation != tl.generation:
                    return
                rendered.append((frames, audio48))
            if rendered:
                if state["reply_start"] is None:
                    decide_start()
                place_rendered()
            if reply_text["text"]:
                self.history += [{"role": "assistant", "content": reply_text["text"]}]
                self.history = self.history[-12:]
            self.metrics["reply_seconds"].append(round(state["total"] / 24000, 2))
            actual = state["total"] / 24000
            if state["reply_start"] is not None and actual > state.get("promised_seconds", actual):
                # An early start promised an estimate; hold the rest of the reply to it too.
                tl.promise(state["reply_start"] + state["promised_seconds"], state["reply_start"] + actual, generation)
            elif state["reply_start"] is not None:
                tl.release_promises(tl.last_end(), generation)
            end = tl.last_end()
            while tl.now() < end and generation == tl.generation:
                await asyncio.sleep(0.1)
            if generation == tl.generation:
                self.metrics["stalls"] = tl.stalls
                timings["frames_skipped"] = tl.frames_skipped - skipped_at_start
                self.notify("listening", stalls=tl.stalls, frames_sent=tl.frames_sent)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.metrics["renderer_errors"] += 1
            if generation == tl.generation:
                tl.interrupt()  # discard queued partial speech and invalidate announcements
                self.notify("error", message=str(exc))
                self.notify("listening", stalls=tl.stalls, frames_sent=tl.frames_sent)
        finally:
            if filler is not None:
                filler.cancel()
            producer.cancel()
            await asyncio.gather(*(task for task in (filler, producer) if task is not None), return_exceptions=True)

    async def consume(self, track):
        from .vad import Detector
        from .noise_gate import NoiseGate, BargeInGate, update_echo_floor
        gate = NoiseGate(window=float(os.getenv("ASSISTANT_NOISE_WINDOW", "5")),
                         snr_db=float(os.getenv("ASSISTANT_NOISE_SNR_DB", "8")),
                         minimum_rms=float(os.getenv("ASSISTANT_NOISE_MIN_RMS", "150")))

        try:
            detector = Detector()
        except Exception:
            self.notify("error", message="VAD configuration unavailable; check server readiness.")
            await self.close()
            return
        endpoint = float(os.getenv("AVATAR_ENDPOINT_SECONDS", "0.6"))
        # Echo guard: while the assistant is audible, the microphone also hears it
        # through the speakers. Speech then has to be sustained (and louder than the
        # recent echo level) before it counts as the user talking over the reply.
        barge_in = float(os.getenv("ASSISTANT_BARGE_IN_SECONDS", "0.6"))
        barge_in_gain = float(os.getenv("ASSISTANT_BARGE_IN_GAIN", "2.0"))
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        preroll = deque(maxlen=100)  # retain the complete onset across the bounded 1.5 s barge-in window
        utterance, silence, total, active = [], 0.0, 0.0, False
        barge_gate, echo_level = BargeInGate(barge_in), 0.0
        try:
            while True:
                frame = await track.recv()
                for audio_frame in resampler.resample(frame):
                    samples = audio_frame.to_ndarray().reshape(-1).copy()
                    duration = len(samples) / 16000
                    raw_voiced = detector.speech(samples)
                    level = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
                    self.mic.add(duration, level, raw_voiced)
                    speaking = self.timeline.active(self.timeline.now()) is not None
                    if not speaking:
                        barge_gate.reset()
                    voiced = gate.speech(level, duration, raw_voiced, active=active, pending=barge_gate.pending,
                                         playback=speaking, onset_required=not speaking)
                    self.metrics["noise_gate"] = gate.status()
                    if speaking and not active and self.timeline.now() - self.last_playout_start < 0.4:
                        preroll.append(samples)
                        continue
                    if speaking and not active:
                        # Track how loud the echo is; only sustained, clearly louder sound starts a turn.
                        if not voiced and not barge_gate.pending:
                            # Admission onset is not evidence of non-speech. Freeze
                            # the floor during a pending utterance and its word gaps.
                            echo_level = update_echo_floor(echo_level, level, raw_voiced)
                        qualified = voiced and level > barge_in_gain * max(echo_level, 50.0)
                        if not barge_gate.speech(qualified, duration):
                            preroll.append(samples)
                            continue
                        self.metrics["barge_ins"] = self.metrics.get("barge_ins", 0) + 1
                    if voiced and not active:
                        self.interrupt()
                        utterance = list(preroll)
                        if self.unanswered is not None and self.timeline.now() - self.unanswered[1] <= MERGE_SECONDS:
                            # No answer has started yet, so the user is still asking: a pause
                            # mid-question, or an addition to it. Answer the whole thing.
                            utterance = [self.unanswered[0], np.zeros(4800, np.int16)] + utterance
                            if self.history and self.history[-1].get("role") == "user":
                                self.history.pop()             # the cancelled turn's partial question
                            self.metrics["merged_utterances"] = self.metrics.get("merged_utterances", 0) + 1
                        self.unanswered = None
                        total = sum(len(x) for x in utterance) / 16000
                        active = True
                        barge_gate.reset()
                    if active:
                        utterance.append(samples)
                        total += duration
                        silence = 0 if voiced else silence + duration
                        if silence >= endpoint or total >= 15:
                            if total - silence >= 0.2:
                                said = np.concatenate(utterance)
                                self.unanswered = (said, self.timeline.now())
                                self.turn = asyncio.create_task(self.reply(said, self.timeline.generation))
                            active, utterance, total, silence = False, [], 0.0, 0.0
                            preroll.clear()
                    else:
                        preroll.append(samples)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(json.dumps({"event": "assistant_mic_ended", "session": self.id, "error": f"{type(exc).__name__}: {exc}",
                              "mic": self.mic.take()}), flush=True)
            self.notify("error", message="microphone stream ended")

    async def close(self):
        if self.closed:
            return
        self.closed = True
        self.timeline.interrupt()
        current = asyncio.current_task()
        tasks = [t for t in (self.consumer, self.turn, self.expiry, self.background, self.monitor_task, self.lag_task, self.greet_task,
                             self.voice_task)
                 if t and t is not current]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.renderer.close()
        await self.client.aclose()
        if self.pc:
            await self.pc.close()
        _sessions.pop(self.id, None)

    async def rtc_stats(self) -> dict:
        """Sender-side view of the video path: what we sent and what the browser reported back."""
        out: dict = {}
        if not self.pc:
            return out
        for sender in self.pc.getSenders():
            if sender.track is None:
                continue
            try:
                report = await sender.getStats()
            except Exception:
                continue
            entry: dict = {}
            clock = 90000 if sender.track.kind == "video" else 48000     # RTCP jitter is in RTP clock ticks
            for stat in report.values():
                if stat.type == "outbound-rtp":
                    entry.update(packets_sent=stat.packetsSent, bytes_sent=stat.bytesSent)
                elif stat.type == "remote-inbound-rtp":
                    entry.update(packets_lost=stat.packetsLost, fraction_lost=round(float(stat.fractionLost), 4),
                                 jitter_ms=round(float(stat.jitter) / clock * 1000, 1), rtt_ms=round(float(stat.roundTripTime) * 1000, 1))
            out[sender.track.kind] = entry
        return out

    async def monitor(self) -> None:
        """Log the transport and timeline every 10 s while connected (operators read docker logs)."""
        try:
            while not self.closed and self.pc and self.pc.connectionState != "closed":
                await asyncio.sleep(10)
                stats = await self.rtc_stats()
                tl = self.timeline
                print(json.dumps({"event": "assistant_rtc", "session": self.id, "connection": self.pc.connectionState if self.pc else None,
                                  "rtc": stats, "frames_sent": tl.frames_sent, "frames_skipped": tl.frames_skipped,
                                  "stalls": tl.stalls, "loop_lag": self.loop_lag.status(), "now": round(tl.now(), 1),
                                  "mic": self.mic.take(), "noise_gate": self.metrics.get("noise_gate"),
                                  "encoder": self.encoder_status()}), flush=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    def encoder_status(self) -> dict | None:
        """The video encoder's current target and its keyframe causes (bitrate reconfigures
        and keyframes forced by the browser's PLI/FIR), for diagnosing bursts."""
        for sender in (self.pc.getSenders() if self.pc else []):
            if sender.track is None or sender.track.kind != "video":
                continue
            encoder = getattr(sender, "_RTCRtpSender__encoder", None)
            codec = getattr(encoder, "codec", None)
            if encoder is None:
                return None
            return {"target_kbps": round(getattr(encoder, "target_bitrate", 0) / 1000),
                    "codec_kbps": round(codec.bit_rate / 1000) if codec else None,
                    "reconfigured": getattr(encoder, "reconfigured", 0), "forced_keyframes": getattr(encoder, "forced_keyframes", 0)}
        return None

    def sync_probe(self, count: int, interval: float, lead: float = 1.0) -> dict:
        """Schedule `count` markers: a dark corner for 3 frames, then a white corner for 3
        frames with a 60 ms 1 kHz tone starting on the same timeline sample as the first
        white frame. The browser measures tone onset minus flash presentation: the whole
        server -> network -> jitter buffer -> playout path, including ASSISTANT_AV_OFFSET_MS."""
        tl = self.timeline
        base = self.anchor("front") if self.timeline.loop("front").ready else tl.still
        base = np.asarray(base)
        corner = max(16, base.shape[0] // 8)
        dark, white = base.copy(), base.copy()
        dark[:corner, :corner] = 0
        white[:corner, :corner] = 255
        frames = np.stack([dark] * 3 + [white] * 3 + [dark] * 3)
        audio = np.zeros(len(frames) * 48000 // FPS, np.int16)
        onset = 3 * 48000 // FPS
        tone = np.arange(int(0.06 * 48000))
        audio[onset:onset + len(tone)] = (12000 * np.sin(2 * np.pi * 1000 * tone / 48000)).astype(np.int16)
        start, markers = tl.now() + lead, []
        for index in range(count):
            placed = tl.schedule(start + index * interval, audio, frames, tl.generation, tag="probe")
            if placed:
                markers.append(round(placed[0] + 3 / FPS, 4))
        self.metrics.setdefault("sync_probes", []).append({"markers": markers, "av_offset_ms": round(getattr(tl, "audio_offset", 0.0) * 1000, 1)})
        return {"markers": markers, "corner_pixels": corner, "tone_hz": 1000, "now": round(tl.now(), 4)}

    def status(self) -> dict:
        tl = self.timeline
        return {"metrics": {**self.metrics, "stalls": tl.stalls}, "history": self.history, "generation": tl.generation,
                "engine": self.engine,
                "timeline": {"frames_sent": tl.frames_sent, "frames_skipped": tl.frames_skipped,
                             "idle_frames_sent": tl.idle_frames_sent,
                             "stall_events": tl.stall_events, "join_events": tl.join_events, "join_count": tl.join_count, "join_delta_max": round(tl.join_delta_max, 3),
                             "join_delta_mean": round(tl.join_delta_total / max(1, tl.join_count), 3),
                             "scheduled_seconds": round(tl.scheduled_seconds, 2),
                             "loop_lag": self.loop_lag.status(tl.epoch), "av_offset_ms": round(tl.audio_offset * 1000, 1),
                             "now": round(tl.now(), 2)},
                "idle": {"seconds": round(tl.idle_seconds(), 2), "finalized": tl.loop("front").finalized,
                         "working_seconds": round(tl.idle_seconds("working"), 2), "working_finalized": tl.loop("working").finalized,
                         "thinking_seconds": round(tl.idle_seconds("thinking"), 2)},
                "clips": {kind: [c.text for c in clips] for kind, clips in self.clips.items()}, "working_pose": self.working_pose,
                "renderer": {"sessions": self.renderer.sessions, "ratio": round(self.renderer.ratio, 3), "motion": self.renderer.motion,
                             "first_chunk_seconds": self.renderer.first_chunk_seconds,
                             "chunk_seconds": [round(s, 3) for s in self.renderer.chunk_seconds],
                             "overhead_ms": round(1000 * sum(self.renderer.overhead_seconds) / len(self.renderer.overhead_seconds), 1)
                             if self.renderer.overhead_seconds else None,
                             "lookahead_samples": self.renderer.lookahead_samples,
                             "world_size": (self.renderer.spec or {}).get("world_size", 1)}}


# ------------------------------------------------------------------- endpoints
async def require_warm():
    if os.getenv("ASSISTANT_REQUIRE_WARM", "1") != "1":
        return
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            health = await client.get(f"{RENDERER}/health")
            health.raise_for_status()
            if health.json().get("status") == "ok":
                return
    except (httpx.HTTPError, ValueError):
        pass
    raise HTTPException(503, "The renderer is not ready yet; retry shortly.", headers={"Retry-After": "5"})


async def _persona_portrait(persona_id: str, owner_id: str) -> tuple[bytes, dict]:
    """The persona's portrait as the backend recorded it (same /jobs volume), and the record."""
    async with httpx.AsyncClient(timeout=10, headers={"x-internal-key": os.getenv("INTERNAL_API_KEY", ""),
                                                      "x-owner-id": owner_id}) as client:
        response = await client.get(f"{BACKEND}/personas/{persona_id}")
        if response.status_code == 404:
            raise HTTPException(404, "persona not found")
        response.raise_for_status()
        record = response.json()
    if record.get("status") != "ready":
        raise HTTPException(409, "persona is not ready")
    portrait = Path(record["files"].get("portrait_render") or record["files"]["portrait"])
    if not portrait.is_relative_to(ROOT.parent) or not portrait.exists():
        raise HTTPException(502, "persona portrait is not visible to the media service")
    return portrait.read_bytes(), record


def _voice_digest(record: dict) -> str:
    """What the acknowledgement's voice depends on: the stock voice name, or the content
    of the cloned conditioning file."""
    if record.get("voice_mode") == "stock" or not (record.get("files") or {}).get("conditioning"):
        return f"stock:{record.get('stock_voice') or ''}"
    path = Path(record["files"]["conditioning"])
    if path.is_relative_to(ROOT.parent) and path.exists():
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return f"file:{path.name}"


def _dead(session) -> bool:
    """A session whose browser connection is gone (closed or failed) but was never ended."""
    pc = getattr(session, "pc", None)
    return bool(getattr(session, "closed", False) or (pc is not None and pc.connectionState in ("closed", "failed")))


@router.post("/sessions")
async def create(image: UploadFile | None = File(None), language: str = Form("en"), voice: str | None = Form(None),
                 persona_id: str | None = Form(None), voice_engine: str | None = Form(None)):
    for stale in [s for s in list(_sessions.values()) if _dead(s)]:
        await stale.close()                         # left behind by a browser that never said goodbye
    if len(_sessions) >= MAX_SESSIONS:
        raise HTTPException(429, "assistant capacity reached")
    await require_warm()
    if language not in {"en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "hu", "ko", "ja", "hi", "zh"}:
        raise HTTPException(400, "unsupported language")
    if persona_id and not __import__("re").fullmatch(r"[0-9a-f]{32}", persona_id):
        raise HTTPException(400, "invalid persona id")
    record: dict = {}
    if persona_id:
        payload, record = await _persona_portrait(persona_id, owner.get())
    elif image is not None:
        payload = await image.read(5 * 1024 * 1024 + 1)
        if len(payload) > 5 * 1024 * 1024:
            raise HTTPException(413, "image exceeds 5 MB")
    else:
        raise HTTPException(400, "upload a portrait or choose a persona")
    original = payload
    portrait_digest = hashlib.sha256(original).hexdigest()[:16]
    enhanced = False
    enhance = {"fidelity": float(os.getenv("ASSISTANT_ENHANCE_FIDELITY", "0.7")),
               "blend": float(os.getenv("ASSISTANT_ENHANCE_BLEND", "0.85"))}
    if os.getenv("ASSISTANT_ENHANCE_PORTRAIT", "1") == "1":
        # Restore the still once before it conditions the renderer (see /portrait/enhance).
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(f"{RENDERER}/portrait/enhance", json={"image_b64": base64.b64encode(payload).decode(), **enhance})
            if response.status_code == 200 and response.content:
                payload = response.content
                enhanced = True
        except httpx.HTTPError:
            pass
    try:
        picture = Image.open(BytesIO(payload))
        if picture.width * picture.height > 20_000_000:
            raise ValueError("image too large")
        picture = picture.convert("RGB")
        picture.thumbnail((1024, 1024))
    except Exception as exc:
        raise HTTPException(422, "upload a valid portrait image") from exc
    identifier = uuid.uuid4().hex
    directory = ROOT / identifier
    directory.mkdir(parents=True)
    picture.save(directory / "image.png")
    if enhanced:
        (directory / "image-original.png").write_bytes(original)
    still = np.asarray(picture.resize((512, 512))).copy()
    session = Assistant(identifier, directory, still, language, voice if isinstance(voice, str) and voice else None,
                        persona_id or None, portrait_digest=portrait_digest,
                        voice_digest=_voice_digest(record) if record else "", enhance={**enhance, "applied": enhanced})
    session.greeting = greeting_text(language, record.get("greeting"))
    if voice_engine in VOICE_ENGINES:
        session.engine = voice_engine
    session.owner = owner.get()
    (directory / "owner.json").write_text(json.dumps({"owner_id": session.owner}))
    _sessions[identifier] = session
    session.metrics["portrait_enhanced"] = enhanced
    try:
        prepared = await session.prepare()
    except Exception as exc:
        await session.close()
        raise HTTPException(502, f"could not prepare the assistant: {type(exc).__name__}: {exc}")

    async def expire():
        await asyncio.sleep(1800)
        await session.close()

    session.expiry = asyncio.create_task(expire())
    return {"session_id": identifier, "prepare": prepared}


class Offer(BaseModel):
    sdp: str = Field(..., max_length=65536)
    type: str = Field("offer", pattern="^offer$")


@router.post("/sessions/{identifier}/offer")
async def offer(identifier: str, body: Offer):
    from .main import rtc_configuration
    from .gpu_media import prefer_h264

    session = _sessions.get(identifier)
    require(session)
    if session.pc:
        raise HTTPException(409, "assistant already connected")
    pc = session.pc = RTCPeerConnection(rtc_configuration())
    pc.addTrack(AudioOut(session.timeline))
    pc.addTrack(VideoOut(session.timeline))
    prefer_h264(pc)

    @pc.on("track")
    def on_track(track):
        print(json.dumps({"event": "assistant_track", "session": session.id, "kind": track.kind}), flush=True)
        if track.kind == "audio":
            session.consumer = asyncio.create_task(session.consume(track))

    @pc.on("datachannel")
    def on_channel(channel):
        session.channel = channel
        if (session.clips["opener_think"] or session.clips["opener_lookup"]) and (session.background is None or session.background.done()):
            # Everything was cached: tell the client now that the channel exists.
            session.notify("ready", idle_seconds=round(session.timeline.idle_seconds(), 1), clips=session.clip_count(),
                           working_pose=session.working_pose, cached=True)

        @channel.on("message")
        def message(value):
            if value == "interrupt":
                session.interrupt()
            elif isinstance(value, str) and value.startswith("voice:"):
                asyncio.create_task(session.set_engine(value[len("voice:"):]))

    @pc.on("connectionstatechange")
    async def changed():
        if pc.connectionState == "connected" and session.monitor_task is None:
            session.monitor_task = asyncio.create_task(session.monitor())
            session.lag_task = asyncio.create_task(session.loop_lag.run())
            session.greet_task = asyncio.create_task(session.greet_after_connect())
            print(json.dumps({"event": "assistant_connected", "session": session.id,
                              "video_codec": next((t.sender._rtp_codec.mimeType if getattr(t.sender, "_rtp_codec", None) else None
                                                   for t in pc.getTransceivers() if t.kind == "video"), None)}), flush=True)
        if pc.connectionState in ("failed", "closed"):
            # A tab closed or reloaded without ending the session leaves the connection
            # "closed": free the slot, or every new session is refused at capacity.
            await session.close()

    from . import gpu_media
    if gpu_media.enabled():
        try:
            # Before any media flows: the NVENC open would otherwise freeze the first second of video.
            height, width = session.timeline.still.shape[:2]
            await asyncio.to_thread(gpu_media.prewarm, width, height)
        except Exception:
            pass                                       # the first frame opens it instead
    try:
        await pc.setRemoteDescription(RTCSessionDescription(body.sdp, body.type))
        await asyncio.wait_for(pc.setLocalDescription(await pc.createAnswer()), 15)
    except BaseException:
        await session.close()
        raise
    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


class SyncProbe(BaseModel):
    count: int = Field(8, ge=1, le=30)
    interval: float = Field(1.2, ge=0.5, le=5.0)


@router.post("/sessions/{identifier}/sync-probe")
async def sync_probe(identifier: str, body: SyncProbe):
    if not SYNC_PROBE:
        raise HTTPException(404, "sync probe disabled (ASSISTANT_SYNC_PROBE=1)")
    session = require(_sessions.get(identifier))
    if session.turn_active():
        raise HTTPException(409, "a turn is in progress")
    return session.sync_probe(body.count, body.interval)


@router.delete("/sessions/{identifier}")
async def delete(identifier: str):
    session = _sessions.get(identifier)
    if session:
        require(session)
        await session.close()
    return {"status": "closed"}


@router.get("/sessions/{identifier}")
async def status(identifier: str):
    session = require(_sessions.get(identifier))
    return {**session.status(), "rtc": await session.rtc_stats()}


@router.on_event("shutdown")
async def shutdown():
    await asyncio.gather(*(s.close() for s in list(_sessions.values())))
