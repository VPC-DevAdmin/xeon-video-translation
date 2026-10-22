"""One clock for the assistant's audio and video, with clips scheduled at future times.

The old `Playback` admitted at most two seconds of media and showed a frozen portrait
when nothing was queued. The assistant plays a prepared acknowledgement right away,
then idle motion, then a reply whose chunks are scheduled on a deadline chosen from
the renderer's measured rate. So this timeline accepts clips with explicit start
times far ahead, loops idle footage when nothing is active, and counts stalls
(video frames due inside a promised reply window whose chunk has not landed).

Idle footage is a list of segments, each a continuous recording of the renderer's
motion. Growth appends to the last segment while the renderer still continues it and
starts a new one after a reply moved the motion state. Finalized loops cut at a
naturally matching frame. The loop
position is a cursor that advances with the frames shown, so appending footage never
moves the frame on screen. Prepared face clips use direct joins instead of dissolves.

There can be several idle loops ("front": listening; "working": looking down at a
tablet) and the active one is switched at scheduled times, so the filler plan of a
turn can send the persona to its tablet and back. Filler clips carry a tag so the
plan can cut them off (with a short fade) the moment the reply is ready.

Anchors: every clip starts from the renderer's rest pose (it is rendered from a reset)
and ends after naturally rendered trailing silence, and every idle loop starts from
that same rest pose. The idle loop is one continuous take cut at the frame that best
matches its start. Whole-face dissolves remain available only as an explicit legacy
option for comparison."""

from __future__ import annotations

import bisect
import math
import time

import numpy as np


def settle_frames(last_frame, anchor, count: int):
    """`count` frames dissolving from `last_frame` into `anchor`, the last one the anchor
    itself: appended to footage so it ends in the common rest pose."""
    last = np.asarray(last_frame).astype(np.float32)
    target = np.asarray(anchor).astype(np.float32)
    out = []
    for i in range(count):
        w = (i + 1) / count
        out.append(((1.0 - w) * last + w * target).astype(np.asarray(anchor).dtype))
    return np.stack(out) if out else np.zeros((0,) + np.asarray(anchor).shape, np.asarray(anchor).dtype)


def best_loop_end(frames, start: int, step: int = 4) -> int:
    """Index j >= start whose frame is closest to frame 0, so frames[0:j+1] loops back to
    its start through a naturally similar pose instead of a cut or a dissolve."""
    frames = np.asarray(frames)
    head = frames[0, ::step, ::step].astype(np.float32)
    best, best_diff = len(frames), None
    for j in range(start, len(frames)):
        diff = float(np.abs(frames[j, ::step, ::step].astype(np.float32) - head).mean())
        if best_diff is None or diff < best_diff:
            best, best_diff = j, diff
    return best


def join_difference(a, b, step: int = 4) -> float:
    """Sampled mean absolute difference between two frames (0-255): how visible a cut
    between them would be."""
    return float(np.abs(np.asarray(a)[::step, ::step].astype(np.int16) - np.asarray(b)[::step, ::step].astype(np.int16)).mean())


def closest_anchor_end(frames, anchor, first: int, step: int = 6) -> int:
    """Exclusive end index in a silent tail, favoring a rest-like, low-motion frame.

    This selects an actual rendered frame. Pixel dissolves of a moving face create
    two sets of facial features, so a prepared clip should finish on natural output.
    """
    frames = np.asarray(frames)
    target = np.asarray(anchor) if anchor is not None else None
    if not len(frames) or target is None or target.shape != frames.shape[1:]:
        return len(frames)
    first = min(max(0, int(first)), len(frames) - 1)
    sampled_target = target[::step, ::step].astype(np.int16)
    best, best_score = len(frames) - 1, float("inf")
    for index in range(first, len(frames)):
        frame = frames[index, ::step, ::step].astype(np.int16)
        pose = np.abs(frame - sampled_target).mean()
        motion = np.abs(frame - frames[index - 1, ::step, ::step].astype(np.int16)).mean() if index else 0.0
        score = float(pose + 0.2 * motion)
        if score < best_score:
            best, best_score = index, score
    return best + 1


def closest_loop_end(frames, loop_frames, first: int, step: int = 8):
    """Choose a real silent endpoint against all real listening poses.

    Score both the cut and motion on either side. Return an exclusive endpoint
    and raw cut distance. No interpolation, retiming, or alteration of speech.
    """
    frames = np.asarray(frames)
    if loop_frames is None or not len(frames):
        return len(frames), float("inf")
    targets = np.asarray(loop_frames)
    if not len(targets) or targets.shape[1:] != frames.shape[1:]:
        return len(frames), float("inf")
    targets = targets[:, ::step, ::step].astype(np.int16)
    incoming = np.abs(np.roll(targets, -1, axis=0) - targets).mean(axis=(1, 2, 3))
    best, score, distance = len(frames), float("inf"), float("inf")
    for index in range(max(0, first), len(frames)):
        frame = frames[index, ::step, ::step].astype(np.int16)
        cuts = np.abs(targets - frame).mean(axis=(1, 2, 3))
        entry = int(np.argmin(cuts + 0.2 * incoming))
        outgoing = np.abs(frame - frames[max(0,index-1), ::step, ::step].astype(np.int16)).mean()
        cost = float(cuts[entry] + 0.2 * (incoming[entry] + outgoing))
        if cost < score:
            best, score, distance = index + 1, cost, float(cuts[entry])
    return best, distance


def blink_free(frame_count: int, fps: int, blink_seconds, before: int = 2, length: int = 11) -> np.ndarray:
    """Per-frame mask of a listening loop: False from `before` frames ahead of each blink
    to the end of the blink (closure in 2, held 1, reopened over 4, plus margin)."""
    mask = np.ones(frame_count, bool)
    for at in blink_seconds or []:
        start = int(round(float(at) * fps)) - before
        mask[max(0, start): max(0, start + length)] = False
    return mask


def motion_spikes(frames, threshold: float = 4.0, step: int = 4) -> tuple[int, float]:
    """(frames whose sampled change from the previous frame exceeds `threshold`, largest
    change). FlashHead's speech takes sometimes lurch: the head jerks and the face smears
    for a few frames (changes of 5-9 against ~2 for ordinary talking). Lower is calmer."""
    frames = np.asarray(frames)
    if len(frames) < 2:
        return 0, 0.0
    sampled = frames[:, ::step, ::step].astype(np.int16)
    change = np.abs(np.diff(sampled, axis=0)).mean(axis=(1, 2, 3))
    return int((change > threshold).sum()), float(change.max())


def stable_idle_end(frames, fps: int, max_delta: float = 6.0, min_seconds: float = 2.0,
                    step: int = 4) -> int:
    """Keep the neutral listening take before its face drifts far from rest.

    A spoken clip starts from the neutral render state. If a long idle take moves
    the whole head substantially, that reset looks like a dropped frame. The
    separate thinking/working loops provide expressive motion while waiting.
    """
    frames = np.asarray(frames)
    minimum = max(2, int(min_seconds * fps))
    if len(frames) <= minimum + 1:
        return len(frames)
    anchor = frames[0, ::step, ::step].astype(np.int16)
    changes = [float(np.abs(frame[::step, ::step].astype(np.int16) - anchor).mean()) for frame in frames]
    first_far = next((index for index, value in enumerate(changes) if value > max_delta), len(frames))
    if first_far <= minimum or first_far == len(frames):
        return len(frames)
    best = min(range(minimum, first_far), key=lambda index: changes[index])
    return best + 1


class IdleLoop:
    """One continuous take of idle footage played as a loop.

    An optional legacy crossfade can hide a growing take's wrap. Once the take is
    finalized it is cut at the frame that best matches its first frame (`best_loop_end`),
    so the wrap is a natural continuation without blended facial features. Frame 0 is the renderer's rest
    pose (every take starts from a reset), which is also where clips start and end."""

    def __init__(self, crossfade: int, frames=None):
        self.crossfade = int(crossfade)
        self.frames = np.asarray(frames) if frames is not None and len(frames) else None
        self.pending: list = []         # footage waiting until the loop is outside its wrap blend
        self.cursor = 0
        self.finalized = False
        self.wrap_blend = 2
        self.joinable = None            # per frame: may a clip start here (False mid-blink)

    @property
    def ready(self) -> bool:
        return self.frames is not None

    @property
    def frame_count(self) -> int:
        return (len(self.frames) if self.frames is not None else 0) + sum(len(f) for f in self.pending)

    @property
    def anchor(self):
        """The rest pose the take starts from."""
        return self.frames[0] if self.frames is not None else None

    @property
    def segments(self) -> list:
        return [self.frames] if self.frames is not None else []

    def effective_crossfade(self) -> int:
        return self.wrap_blend if self.finalized else self.crossfade

    def add(self, frames, continuous: bool = True) -> None:
        """Append footage that continues the take."""
        frames = np.asarray(frames)
        if not len(frames) or self.finalized:
            return
        self.pending.append(frames)
        self.publish()

    def publish(self) -> None:
        if not self.pending:
            return
        if self.frames is not None:
            segment, j, k = idle_loop_locate([self.frames], self.cursor, self.effective_crossfade())
            if j < k:
                return                                   # the wrap blend is on screen; its tail must not change now
            self.frames = np.concatenate([self.frames] + self.pending)
        else:
            self.frames = np.concatenate(self.pending)
        self.pending.clear()

    def finalize(self, min_seconds: float, fps: int) -> bool:
        """Cut the take at its best loop point (at least `min_seconds` in) and stop growing."""
        if self.finalized:
            return True
        self.publish()
        if self.frames is None or len(self.frames) < int(min_seconds * fps) + 2:
            return False
        # Do not choose an endpoint before the frame currently being displayed.
        # Shortening the loop past the cursor would remap it and create a visible jump.
        first = max(int(min_seconds * fps), min(self.cursor + 1, len(self.frames) - 1))
        j = best_loop_end(self.frames, first)
        # frames[j] is the frame most like frame 0, so the loop plays up to j - 1 and wraps
        # to 0 in its place: the motion continues. Including j would show two near-identical
        # frames in a row, a 40 ms hold at every wrap.
        self.frames = self.frames[:j]
        self.pending.clear()
        self.finalized = True
        self.wrap_blend = 0
        self.cursor %= idle_loop_length([self.frames], self.effective_crossfade())
        return True

    def sampled(self, step: int = 8):
        """Spatially subsampled int16 copy of the loop, computed once per take.

        Entry searches run inside the video tick; scanning every full frame there
        delayed the frame on screen exactly at the join it was choosing."""
        key = (id(self.frames), len(self.frames) if self.frames is not None else 0, step)
        if getattr(self, "_sampled_key", None) != key:
            self._sampled = None if self.frames is None else self.frames[:, ::step, ::step].astype(np.int16)
            self._sampled_key = key
        return self._sampled

    def enter_from(self, previous) -> None:
        """Enter at the nearest real pose, then continue forward at normal speed.

        Only search finalized, unblended loops; growing loops retain their anchor.
        Subsample spatially to keep this one-time join search off the model path.
        """
        self.cursor = 0
        if not self.finalized or self.frames is None or previous is None:
            return
        if np.asarray(previous).shape != self.frames.shape[1:]:
            return
        target = np.asarray(previous)[::8, ::8].astype(np.int16)
        samples = self.sampled(8)
        pose = np.abs(samples - target).mean(axis=(1, 2, 3))
        motion = np.abs(np.roll(samples, -1, axis=0) - samples).mean(axis=(1, 2, 3))
        self.cursor = int(np.argmin(pose + 0.2 * motion))

    def restart(self) -> None:
        """Drop the take (used when the renderer's motion no longer continues it)."""
        self.frames, self.pending, self.cursor, self.finalized = None, [], 0, False

    def advance(self, delta: int) -> None:
        """Move the cursor by `delta` frames, kept inside the loop as it is now; footage
        published afterwards only extends the loop beyond it."""
        if self.frames is not None:
            self.cursor = (self.cursor + max(0, delta)) % idle_loop_length([self.frames], self.effective_crossfade())
        self.publish()

    def frame(self):
        return idle_loop_frame([self.frames], self.cursor, self.effective_crossfade())


class Timeline:
    def __init__(self, fps: int = 25, still=None, idle_frames=None, audio_rate: int = 48000,
                 transition_seconds: float = 0.0, idle_crossfade_seconds: float = 0.0,
                 join_blend_frames: int = 0, join_threshold: float = 4.0, audio_offset_seconds: float = 0.0):
        self.epoch = time.monotonic()
        # Positive: audio plays this much later than the video it was scheduled with.
        # Only for a calibrated renderer lag (see docs/testing/assistant-benchmark.md).
        self.audio_offset = float(audio_offset_seconds)
        self.fps = int(fps)
        self.audio_rate = int(audio_rate)
        self.still = still
        self.idle_crossfade = int(round(idle_crossfade_seconds * self.fps))  # legacy wrap dissolve; off for faces
        self.loops: dict = {"front": IdleLoop(self.idle_crossfade, idle_frames)}
        self.mode_switches: list = []   # (seconds, loop name), sorted; "front" before the first
        self.loop_jumps: list = []      # (frame index, loop name, target frame): see jump_loop
        self.transition_frames = int(round(transition_seconds * self.fps))   # optional legacy dissolve; off for face clips
        # Face joins use actual rendered poses. Pixel blends create double facial
        # features, even over three frames. Retain the opt-in legacy blend only
        # for controlled comparisons; production schedules pose-matched cuts.
        self.join_blend_frames = int(join_blend_frames)
        self.join_threshold = float(join_threshold)
        self.generation = 0
        self.clips: list = []           # (start, end, audio48k, frames, tag), sorted by start
        self.promises: list = []        # (start, end) windows a reply has committed to
        self.first_audio_seconds = None
        self.stalls = 0
        self.stall_events = []
        self.frames_sent = 0
        self.frames_skipped = 0
        self.idle_frames_sent = 0
        self.scheduled_seconds = 0.0
        self.join_events = []
        self.join_count = 0
        self.join_delta_max = 0.0
        self.join_delta_total = 0.0
        self._last_clip_start = None
        self._last_index = None
        self._last = None               # (unblended image, source) shown at the previous frame
        self._blend = None              # (image to dissolve from, frame index of the switch)

    def now(self) -> float:
        return time.monotonic() - self.epoch

    # ------------------------------------------------------------------ idle
    def loop(self, name: str) -> IdleLoop:
        if name not in self.loops:
            self.loops[name] = IdleLoop(self.idle_crossfade)
        return self.loops[name]

    @property
    def idle_segments(self) -> list:
        return self.loops["front"].segments

    @idle_segments.setter
    def idle_segments(self, segments) -> None:
        segments = [np.asarray(x) for x in segments if len(x)]
        self.loops["front"].frames = np.concatenate(segments) if segments else None

    def add_idle(self, frames, continuous: bool = True, name: str = "front") -> None:
        self.loop(name).add(frames, continuous)

    @property
    def idle_frame_count(self) -> int:
        return self.loops["front"].frame_count

    def idle_seconds(self, name: str = "front") -> float:
        return self.loop(name).frame_count / self.fps

    def jump_loop(self, seconds: float, name: str, target: int, generation: int) -> None:
        """At `seconds`, continue idle loop `name` from frame `target` (a shortcut between
        two frames that look the same; see glance_profile)."""
        if generation == self.generation:
            self.loop_jumps.append((int(round(seconds * self.fps)), name, target))

    def set_mode(self, seconds: float, name: str, generation: int) -> None:
        """From `seconds` on, show the idle loop `name` whenever no clip is active."""
        if generation != self.generation:
            return
        self.mode_switches = sorted([(t, m) for t, m in self.mode_switches if t < seconds] + [(seconds, name)])

    def mode_at(self, seconds: float) -> str:
        name = "front"
        for t, m in self.mode_switches:
            if t <= seconds:
                name = m
            else:
                break
        return name

    # ------------------------------------------------------------------ clips
    def interrupt(self) -> int:
        self.generation += 1
        self.clips.clear()
        self.promises.clear()
        self.mode_switches.clear()
        self.loop_jumps.clear()
        self._blend = None
        # Keep the last displayed pose so cancellation can enter a matching idle
        # frame instead of snapping to an unrelated phase. No old audio survives.
        self._last_clip_start = None
        return self.generation

    def match_idle_start(self, earliest: float, target, max_wait: float = 0.2, allowed=None,
                         blink_wait: float = 0.5) -> float:
        """Choose a nearby join while the existing loop continues at normal speed.

        Never skip/retime speech, seek the active loop, or hold a frame. Search
        only a bounded future window; if another clip/mode intervenes, keep the
        requested start. Predict from the last video tick, not the wall clock.
        """
        if self._last_index is None or target is None:
            return earliest
        name = self.mode_at(earliest)
        loop = self.loops.get(name)
        if self._last is None or self._last[1] != f"idle:{name}":
            return earliest
        if loop is None or not loop.finalized or not loop.ready or loop.effective_crossfade():
            return earliest
        if any(jump[1] == name for jump in self.loop_jumps):
            return earliest                              # the planned start already lands on the jump's rest frame
        if loop.frames.shape[1:] != np.asarray(target).shape:
            return earliest
        if allowed is None and loop.joinable is not None and len(loop.joinable) == len(loop.frames):
            # Never cut into a clip mid-blink: half-closed lids snap open with the clip's
            # first frame. The masked stretch is 0.44 s, so look a little further ahead.
            allowed, max_wait = loop.joinable, max(max_wait, blink_wait)
        first = max(self._last_index + 1, math.ceil(earliest * self.fps))
        last = math.floor((earliest + max_wait) * self.fps)
        best, score = None, float("inf")
        for tick in range(first, last + 1):
            at = tick / self.fps
            if self.mode_at(at) != name or any(a <= at - 1 / self.fps < b for a, b, *_ in self.clips):
                return earliest
            index = (loop.cursor + tick - 1 - self._last_index) % len(loop.frames)
            if allowed is not None and not allowed[index]:
                continue                                 # e.g. the thinking glance mid-nod: only its rest frames
            cost = join_difference(loop.frames[index], target)
            if cost < score:
                best, score = at, cost
        return best if best is not None else earliest

    def schedule(self, start: float, audio, frames, generation: int, tag: str = "reply"):
        """Place a clip at `start` (timeline seconds). Returns (start, end) or None when stale."""
        if generation != self.generation or not len(frames):
            return None
        audio = np.asarray(audio)
        # Shared integer sample boundaries prevent a one-frame idle flash from
        # floating-point gaps between adjacent rendered chunks (e.g. 36.76 vs
        # 36.760000000000005). Audio/video placement changes by <= half a sample.
        first_sample = round(start * self.audio_rate)
        duration_samples = max(len(audio), round(len(frames) * self.audio_rate / self.fps))
        start = first_sample / self.audio_rate
        end = (first_sample + duration_samples) / self.audio_rate
        duration = duration_samples / self.audio_rate
        starts = [c[0] for c in self.clips]
        self.clips.insert(bisect.bisect_right(starts, start), (start, end, audio, frames, tag))
        self.scheduled_seconds += duration
        # A chunk fulfills only its own part of a promised reply, not the entire
        # window. Keep the gaps so stalls later in the reply remain observable.
        remaining = []
        for a, b in self.promises:
            if end <= a or start >= b:
                remaining.append((a, b))
            else:
                if a < start:
                    remaining.append((a, start))
                if end < b:
                    remaining.append((end, b))
        self.promises = remaining
        return start, end

    def truncate(self, seconds: float, tag: str, fade_seconds: float = 0.08, settle_to=None, settle_count: int = 6,
                 min_keep_seconds: float = 0.5):
        """Cut clips carrying `tag` at `seconds`: later ones are dropped, the one playing
        across it ends there with a short audio fade and, when `settle_to` is given, a
        few frames settling into that anchor frame. A clip that would have played for
        less than `min_keep_seconds` is dropped rather than cut (a syllable and a fade
        would sound like a stutter). Returns (affected, end) where `end` is when the cut
        footage finishes (`seconds` when nothing was playing)."""
        kept, affected, end_at = [], 0, seconds
        for start, end, audio, frames, clip_tag in self.clips:
            if clip_tag != tag or end <= seconds:
                kept.append((start, end, audio, frames, clip_tag))
                continue
            affected += 1
            if start >= seconds or seconds - start < min_keep_seconds:
                continue
            samples = int((seconds - start) * self.audio_rate)
            audio = np.array(audio[:samples], copy=True)
            fade = min(len(audio), int(fade_seconds * self.audio_rate))
            if fade:
                audio[-fade:] = (audio[-fade:].astype(np.float32) * np.linspace(1.0, 0.0, fade, dtype=np.float32)).astype(audio.dtype)
            frames = frames[:max(1, int(round((seconds - start) * self.fps)))]
            end_at = seconds
            if settle_to is not None and settle_count and frames.shape[1:] == np.asarray(settle_to).shape:
                frames = np.concatenate([frames, settle_frames(frames[-1], settle_to, settle_count)])
                end_at = seconds + settle_count / self.fps
            kept.append((start, end_at, audio, frames, clip_tag))
        self.clips = kept
        return affected, end_at

    def clips_tagged(self, tag: str) -> list:
        return [c for c in self.clips if c[4] == tag]

    def promise(self, start: float, end: float, generation: int) -> None:
        if generation == self.generation:
            self.promises.append((start, end))

    def release_promises(self, after: float, generation: int) -> None:
        """A reply turned out shorter than its early-start estimate: time after its real end
        was never owed, and idle footage there is not a stall."""
        if generation == self.generation:
            self.promises = [(a, min(b, after)) for a, b in self.promises if a < after]

    def last_end(self) -> float:
        return max((c[1] for c in self.clips), default=self.now())

    def active(self, seconds: float):
        while self.clips and self.clips[0][1] < seconds - 0.5:
            self.clips.pop(0)
        active = None
        for clip in self.clips:
            if clip[0] <= seconds < clip[1]:
                # A reply supersedes a filler at its scheduled start. Audio packets
                # already use this later-clip priority; video must do the same.
                active = clip
            if clip[0] > seconds:
                break
        return active

    def promised(self, seconds: float) -> bool:
        return any(a <= seconds < b for a, b in self.promises)

    # ----------------------------------------------------------------- output
    def frame_at(self, seconds: float):
        """The frame to show at `seconds` and its source ("clip", "idle" or "still")."""
        index = int(seconds * self.fps + 1e-6)          # seconds come from index / fps; floor must not lose a frame
        delta = index - self._last_index if self._last_index is not None else 0
        self._last_index = index
        for loop in self.loops.values():
            loop.advance(delta)
        for jump in [j for j in self.loop_jumps if j[0] <= index]:
            self.loop_jumps.remove(jump)
            loop = self.loops.get(jump[1])
            if loop is not None and loop.ready:
                loop.cursor = (jump[2] + index - jump[0]) % len(loop.frames)
        clip = self.active(seconds)
        if clip is not None:
            frames = clip[3]
            image, source = frames[min(len(frames) - 1, int((seconds - clip[0]) * self.fps + 1e-6))], "clip:turn" if clip[4] == "turn" else "clip"
        else:
            if self.promised(seconds):
                self.stalls += 1
                self.stall_events.append(round(seconds, 3))
                self.stall_events = self.stall_events[-100:]
            name = self.mode_at(seconds)
            loop = self.loops.get(name) if self.loops.get(name) is not None and self.loops[name].ready else self.loops["front"]
            if loop.ready:
                image, source = loop.frame(), f"idle:{name if loop is self.loops.get(name) else 'front'}"
            else:
                image, source = self.still, "still"
        if self._last is not None and source != self._last[1] and image is not None:
            if source.startswith("idle"):
                # Match the actual clip endpoint to a real idle pose. This avoids
                # snapping back to frame zero when the rendered tail missed rest.
                for name, loop in self.loops.items():
                    if source == f"idle:{name}":
                        if name == "thinking":
                            loop.cursor = 0  # play the complete glance, not a matching mid-gesture pose
                        else:
                            loop.enter_from(self._last[0])
                        image = loop.frame()
            if self.transition_frames:
                frames_for_switch = min(self.transition_frames, 4) if any("turn" in name for name in (self._last[1], source)) else self.transition_frames
                self._blend = (self._last[0], index, frames_for_switch)
            elif self.join_blend_frames and self._last[0] is not None and self._last[0].shape == image.shape \
                    and join_difference(self._last[0], image) > self.join_threshold:
                self._blend = (self._last[0], index, self.join_blend_frames)
        clip_start = clip[0] if clip is not None else None
        changed = self._last is not None and (source != self._last[1] or clip_start != self._last_clip_start)
        if changed and image is not None and self._last[0] is not None and image.shape == self._last[0].shape:
            difference = join_difference(self._last[0], image)
            self.join_count += 1
            self.join_delta_total += difference
            self.join_delta_max = max(self.join_delta_max, difference)
            self.join_events.append({"at": round(seconds, 3), "from": self._last[1], "to": source,
                                     "delta": round(difference, 3), "blend": bool(self._blend)})
            self.join_events = self.join_events[-100:]
        self._last_clip_start = clip_start
        self._last = (image, source)
        if self._blend is not None and image is not None:
            since = index - self._blend[1]
            length = self._blend[2]
            if 0 <= since < length and self._blend[0] is not None and self._blend[0].shape == image.shape:
                weight = 1.0 - (since + 1) / (length + 1)
                image = (weight * self._blend[0].astype(np.float32) + (1.0 - weight) * image.astype(np.float32)).astype(image.dtype)
            else:
                self._blend = None
        return image, source

    def audio_packet(self, seconds: float, samples: int):
        out = np.zeros(samples, dtype=np.int16)
        self.active(seconds)
        seconds -= self.audio_offset
        for start, end, audio, _, _ in self.clips:
            lo = max(0, round((start - seconds) * self.audio_rate))
            hi = min(samples, round((end - seconds) * self.audio_rate))
            if hi > lo:
                offset = max(0, round((seconds + lo / self.audio_rate - start) * self.audio_rate))
                portion = audio[offset: offset + hi - lo]
                # Video selects the later clip even during its silent tail.
                # Erase the earlier clip's audio over that same interval.
                out[lo:hi] = 0
                out[lo: lo + len(portion)] = portion
        return out


def _held(segments, crossfade: int) -> list[int]:
    return [max(0, min(int(crossfade), len(s) // 2 - 1)) for s in segments]


def idle_loop_length(segments, crossfade: int) -> int:
    """Frames in one pass of the loop (each segment minus the frames held for its dissolve)."""
    return sum(len(s) - k for s, k in zip(segments, _held(segments, crossfade)))


def idle_loop_locate(segments, position: int, crossfade: int):
    """(segment index, frame within its play region, frames of the previous segment's
    continuation that dissolve into this one) for a loop position."""
    held = _held(segments, crossfade)
    lengths = [len(s) - k for s, k in zip(segments, held)]
    j = position % sum(lengths)
    index = 0
    for index, length in enumerate(lengths):
        if j < length:
            break
        j -= length
    return index, j, held[index - 1]                             # index 0 wraps to the last segment


def idle_loop_frame(segments, position: int, crossfade: int):
    """Frame at `position` of a forward loop over continuous `segments`.

    Each segment plays its first n-K frames. The K frames that follow (its natural
    continuation) are dissolved into the first K frames of the next segment, and the
    last segment dissolves into the first, so every boundary is a half-second
    crossfade instead of a jump or a reversed motion. Appending frames to the last
    segment or adding a segment only lengthens the loop; earlier positions keep
    their frames, which is what lets the loop grow while it plays."""
    segments = [s for s in segments if len(s)]
    if not segments:
        return None
    index, j, k = idle_loop_locate(segments, position, crossfade)
    frame = segments[index][j]
    previous = segments[index - 1]
    if j >= k:
        return frame
    weight = 1.0 - (j + 1) / (k + 1)                            # 1 -> continuation, 0 -> head
    tail = previous[len(previous) - k + j].astype(np.float32)
    return (weight * tail + (1.0 - weight) * frame.astype(np.float32)).astype(frame.dtype)


def idle_frame(frames, index: int, crossfade: int):
    """Single-segment loop (kept for callers and tests of the one-recording case)."""
    return idle_loop_frame([np.asarray(frames)], index, crossfade)


def head_start_required(reply_seconds: float, render_ratio: float, first_chunk_seconds: float,
                        margin: float = 1.0) -> float:
    """Smallest head start that keeps a reply of `reply_seconds` from stalling when the
    renderer produces `render_ratio` seconds of video per second (r) and the first chunk
    takes `first_chunk_seconds`. r >= 1 needs only the first chunk and the margin."""
    if not math.isfinite(render_ratio) or render_ratio <= 0:
        raise ValueError("render_ratio must be finite and positive")
    deficit = max(0.0, reply_seconds * (1.0 / render_ratio - 1.0))
    return first_chunk_seconds + deficit + margin


def playback_wait(reply_seconds: float, buffered_seconds: float, render_ratio: float,
                  chunk_seconds: float, margin: float = 1.0, tail_seconds: float = 0.0) -> float:
    """Wait from now for a known-duration reply, crediting already rendered media.

    A chunk is unavailable until its render completes, so include a chunk of
    production time. Fully rendered replies need no speculative safety delay.
    """
    if not math.isfinite(render_ratio) or render_ratio <= 0:
        raise ValueError("render_ratio must be finite and positive")
    remaining = max(0.0, reply_seconds - buffered_seconds)
    if remaining <= 1e-6:
        return 0.0
    # The last speech piece is returned only after its natural silent tail has
    # rendered too. Crossing a chunk boundary adds a whole GPU call, not merely
    # tail_seconds of work. Credit existing buffer before adding safety margin.
    remainder = reply_seconds % chunk_seconds
    if math.isclose(remainder, chunk_seconds, abs_tol=1e-6) or remainder < 1e-6:
        remainder = 0.0
    speech_chunks = math.ceil(remainder / chunk_seconds)
    final_chunks = math.ceil((remainder + max(0.0, tail_seconds)) / chunk_seconds - 1e-9)
    extra_chunks = max(0, final_chunks - speech_chunks)
    production = remaining / render_ratio + (1 + extra_chunks) * chunk_seconds / render_ratio
    return max(0.0, production - reply_seconds) + margin


def glance_profile(frames, step: int = 8, rest_eps: float = 0.05, cut_max: float = 1.0,
                   back: tuple = (0.6, 0.7)) -> tuple[np.ndarray, dict]:
    """Where the thinking glance can hand over to a reply without a visible cut.

    rest[i]: frame i is the rest pose (the glance is back at the camera and not nodding
    or blinking), so the reply's first frame (also the rest pose) follows it seamlessly.
    shortcuts[i] = j: frame i, on the way out, looks the same as return frame j (the
    script returns along the path it left by, so these are exact); jumping there
    returns at once instead of finishing the glance. Measured, not assumed: a pair
    farther apart than `cut_max` (sampled mean pixel change) is not a shortcut."""
    frames = np.asarray(frames)
    count = len(frames)
    sampled = frames[:, ::step, ::step].astype(np.int16)
    to_rest = np.abs(sampled - sampled[0]).mean(axis=(1, 2, 3))
    rest = to_rest <= rest_eps
    first, last = round(back[0] * count), round(back[1] * count)
    shortcuts = {}
    for i in range(1, first):
        if rest[i]:
            continue
        distance = np.abs(sampled[first:last + 1] - sampled[i]).mean(axis=(1, 2, 3))
        j = int(np.argmin(distance))
        if distance[j] <= cut_max:
            shortcuts[i] = first + j
    return rest, shortcuts


def glance_handoff(cursor: int, wait: float, fps: int, rest, shortcuts: dict) -> tuple[float, tuple | None]:
    """(extra delay, jump) for a reply that could start `wait` seconds from now while the
    glance shows frame `cursor`: the earliest start on a rest frame, either by letting the
    glance play on or by jumping (jump = (frames from now, target frame)) to the matching
    return frame and starting when it reaches rest."""
    count = len(rest)
    start = cursor + max(0.0, wait) * fps
    best: tuple[float, tuple | None] | None = None
    for k in range(int(np.ceil(start - 1e-6)), int(np.ceil(start - 1e-6)) + count + 1):
        position = k % count
        if rest[position]:
            if best is None or k - start < best[0]:
                best = (k - start, None)
            break                                          # later natural starts only wait longer
        if position in shortcuts:
            target = shortcuts[position]
            back_at = next((r for r in range(target, count) if rest[r]), None)
            if back_at is not None:
                total = (k - start) + (back_at - target)
                if best is None or total < best[0]:
                    best = (total, (k - cursor, target))
    if best is None:
        return 0.0, None
    return max(0.0, best[0]) / fps, best[1]


def thinking_handoff_delay(cursor: int, count: int, fps: int, wait: float) -> float:
    """Wait for the settled final part of the actual glance; no retiming/blending."""
    position = (cursor + max(0.0, wait) * fps) % count
    settled = 0.94 * count  # after return, small nod and blink have completed
    return max(0.0, (settled - position) / fps)
