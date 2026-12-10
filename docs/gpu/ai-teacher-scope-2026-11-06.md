# AI teacher: scripted lessons from Chris's recorded face and voice — scope

Date: 6 November 2026 (revised the same day: the presenter is Chris, from a dedicated
recording, not AI Seamus). Scoping only; no code has changed. Branch state at
writing: `feature/assistant-quality-oct17` at `75ff51a`.

Recording instructions: [ai-teacher-recording-guide.md](ai-teacher-recording-guide.md).

## What it is

You give it a lesson script. It produces a finished, high-quality video of AI Chris
teaching that script to camera. Chris's face, body and voice are learned from a
dedicated recording session.

- **Phase 1 (this scope):** the talking head alone. It must be good enough that a
  viewer watches a five-minute lesson without noticing the mouth, the voice or the
  joins.
- **Phase 2 (later):** graphics. A panel opens on the right while Chris slides left
  and keeps talking, and an animation explains the topic beside him. Phase 1 has to
  produce its outputs in a form phase 2 can compose without re-rendering anything
  (see [Output contract](#output-contract)).

## Where it sits

This is **Product 3 (script-to-video)** from
[plan-2026-10-04-use-cases.md](plan-2026-10-04-use-cases.md), specialised to one
presenter and one genre. It is **not** a fork of the video assistant.

The assistant chose its renderer under the real-time head-start rule
(`r >= L/(L+H)`, [assistant-architecture-review-2026-10-04.md](assistant-architecture-review-2026-10-04.md)).
That rule is why FlashHead Pro won there. A lesson is rendered offline, so that rule
no longer applies. Slower renderers, more sampling steps, best-of-N takes and
several GPUs per section all become available. What carries over from the
assistant is the speech, persona and continuity work, not the renderer choice.

It runs as a job on the existing backend job system (SQLite state, checkpoints,
recovery, studio). It does not run as a WebRTC session. Chris becomes a persona
record built from the recording session (face footage, voice reference, consent),
reusable by the assistant too.

## Why a dedicated recording

The existing footage of Chris is the two-presenter lightboard material:

- Seamus shares the frame.
- Chris writes on the board, turns away and talks to Seamus.
- His tracked face in the two-minute recording is only about 388 px across
  ([V8 manifest](../../experiments/detail_candidates/evidence/v8-detail-oct10-manifest.json)),
  upscaled to the 512 px the mouth models use.

A session recorded for this purpose fixes all of that at once:

- Chris alone, to camera, in the final framing.
- 4K, so the face is larger than 512 px and the regenerated mouth is downscaled
  rather than upscaled.
- A plain background that mattes cleanly for phase 2.
- Enough to-camera speech to build lessons from without visible loops.
- Rest poses for section joins.
- Clean read speech for the voice clone.

The existing lightboard footage of Chris stays useful for a dry run of the bake-off
before the session.

## Lessons carried over

Each lesson below was learned the hard way on this project, so each becomes a
default in the teacher pipeline.

| Lesson | Where it was learned | Teacher default |
| --- | --- | --- |
| Watch the video; sync scores and stills miss amplitude and jerk | LatentSync vs FlashHead A/B, 4 Oct ([assistant-ab-2026-10-04.md](assistant-ab-2026-10-04.md)) | Every renderer and setting decision is made by Chris watching full-motion clips. Metrics go in a scorecard as evidence only. |
| SyncNet offsets are advisory and biased by head motion | LongCat trial ([experiments/longcat_studio](../../experiments/longcat_studio/README.md)) | Global A/V shift only when every section agrees; never per-sentence nudging. |
| Every take is checked word for word | Assistant speech gate, Oct 17–22 | Whisper-verify each sentence against the script. Acronyms count letter by letter and digits as words for the time limit. On a hint-list loop, re-hear without hints. |
| Voice must be verified, not just the words | Accent drift, Oct 18 | Best-of-N takes per sentence, ranked by speaker similarity to Chris's real speech; outliers re-synthesised. |
| Clone from the person's own speech | Persona engine reference, Oct 21 (similarity 0.552 → 0.667) | MOSS-TTS cloned from the cleanest continuous span of the session's read speech (`personas.engine_reference`), never from an XTTS render. |
| Names and model codes are respelled for the voice, not the page | Seamus persona pronunciations; Dell model codes ("X E ninety-six eighty") | Script pronunciations merge with a persona pronunciation map. The check accepts either spelling. Captions show the real spelling. |
| Never stretch or truncate speech to fit a clock | LongCat and TAVR trials | Video follows the audio; no length is fixed in advance. |
| Breaths after the last word render as a wide-open mouth | Oct 21–22 | Trim post-final breaths. Shorten mid-phrase silences over 0.25 s (0.6 s after punctuation) in place. |
| Sentences butted together sound like clips | Assistant pauses, 4 Oct | 0.45 s between sentences, 0.65 s after `?`/`!`, a longer section break, and explicit `[pause]` overrides. |
| Native-rate master plus a separate 16 kHz conditioning copy | Translation and LongCat | Conditioning never replaces the playback master. |
| A rest expression that differs from the talking face snaps at reply ends | Seamus's smiling photo, Oct 21 | Rest footage is recorded with a relaxed, neutral mouth (see the guide). For any still-driven path, use a neutral base frame. |
| Teeth too white | `app/teeth.py`, Oct 19 | Teeth toning on speech and rest frames, re-reviewed per renderer (may be unnecessary on reference-driven output). |
| Joins need a common anchor pose | Assistant anchors, 4–5 Oct | Each section starts and ends on Chris's recorded rest pose, so sections render independently and join with a hard cut. |
| Chunk seams and lurches are renderer properties | FlashHead lurch, frames ~20–35 (Oct 18); LatentSync 16-frame seams | Join and lurch metrics on every render; best-of-N per section when a renderer shows them. |
| Real footage beats clean fixtures | User-clip lessons, 5 Oct (occluders, long sentences) | The bake-off and acceptance run on Chris's actual session footage and real lesson scripts. |
| Consent and disclosure | Persona consent record; Product 3 provenance item | Chris records his own consent in the persona record. Lessons carry an on-screen AI disclosure, the watermark and C2PA provenance before any external showing. |

## The input: a lesson script

Plain text, so it is easy to write and to diff. Headings are sections, which are the
unit of rendering and re-rendering. The cue markers that phase 2 needs are part of
the format now, so lessons never need re-authoring.

```text
# Why agents need CPUs too

An AI agent is more than a model answering a question. [pause 0.6]
It plans, calls tools, reads the results, and decides what to do next.

[[show agent-loop]]
Each trip around that loop runs the model on the GPU, but the tool calls,
the database lookups and the orchestration run on the CPU.
[[hide]]

# What that means for a server

So when people deploy agents, they size the CPU side as carefully as the GPU side.
```

- `# heading`: a section. Each section is rendered separately, starts from the rest
  pose, and gets its own checkpoint.
- `[pause N]`: an explicit pause in seconds. It overrides the default rules.
- `{written|spoken}`: a one-off pronunciation, e.g. `{XE9680|X E ninety-six eighty}`.
- `[[show name]]` / `[[hide]]`: graphics cues (phase 2). In phase 1 they are parsed,
  validated against the graphics library, and resolved to word timestamps in
  `cues.json`, but nothing is drawn.
- An optional LLM "spoken style" pass (vLLM endpoint) rewrites written prose into
  how Chris says it. Its output is shown as a diff to approve and never applied
  silently.

## Pipeline

1. **Lint.** Parse the script. Flag numbers, units, acronyms and model codes without
   a spoken form. Estimate the duration at Chris's measured speaking rate.
2. **Speech.** For each sentence: MOSS clone, N takes, Whisper word check,
   speaker-similarity ranking, breath and silence trims. Assemble each section onto
   a 48 kHz master with the pause rules.
3. **Audio approval gate.** Chris listens per section in the studio and can
   regenerate any sentence. Audio is cheap and video is expensive, so **no video is
   rendered from unapproved audio.**
4. **Motion plan.** Reference-driven path: pick to-camera footage spans for each
   section, so that span lengths cover the section audio. Prefer spans whose pauses
   line up with the script's pauses, and never reuse a span within one lesson unless
   the footage runs out. Each section starts and ends on recorded rest footage.
5. **Render.** For each section, on the renderer chosen in milestone 0, with
   sections running in parallel across GPUs.
6. **Finishing.** Colour consistency and the join between sections. No generative
   upscaling or restoration that can change identity unless Chris approves it by
   watching. NVENC high-quality master plus a delivery encode.
7. **QA scorecard.** Word match of the final encoded audio against the script, A/V
   offset per section, lurch and per-frame change, join deltas, blink rate, decode
   and duration checks. Evidence for review, not a pass or fail.
8. **Review.** Studio player with sections clickable and per-section "re-render
   video" and "re-do sentence". An edit re-renders only the sections it touches,
   which the anchor-pose rule makes safe.

## Motion source and milestone 0

**Reference-driven (primary bet).** The recorded to-camera footage drives head and
body, and a dubbing model regenerates the mouth for the new audio.

- TBDub is the current default (`lipsync_backend: tbdub`). The accepted V8 export
  of the two-minute lightboard recording was audited through the TBDub service (the
  V8 replay gate in [experiments/detail_candidates](../../experiments/detail_candidates/README.md)).
  That makes it the only renderer the user has accepted on real footage of this
  project's presenters.
- LipForcing 14B is the alternate; its adapter exists from the translation trials.
- Every non-mouth pixel is real.
- The open risks:
  - whether a regenerated mouth holds up at 4K face size;
  - whether gestures recorded for one passage look right under different words.
    Neutral teaching gestures in the session reduce this risk.

**Generated motion (control).** A still or short clip from the session, with
audio-driven motion. It is clean and unlimited, but every candidate tried so far has
recorded defects:

| Candidate | Recorded result | Cost |
| --- | --- | --- |
| FlashHead Pro | Assistant renderer. Lurch and smear around frames 20–35 of every cached speech clip (51 lurch frames over six clips; a best-of-6-takes test went from 56 to 47); soft mouth at 512 px | ~22 fps on 1 GPU, 1.29× real time on 2 |
| LongCat-Video-Avatar 1.5 | Seamus/Chris lightboard trial, 12 Oct: some mouth shapes and eye expressions exaggerated in sampled frames; not reviewed in motion | 43.5 min per 30 s on 1 GPU, 1312×704 |
| TAVR | 12 Oct: Chris's expressions looked more restrained than Seamus's; tighter framing and clothing details drift; YOLO detector is AGPL | ~52 min per 10 s on 1 GPU, 480×896 |
| InfiniteTalk (Wan 2.1 14B) | No full render yet. The masked single-GPU run took 167 s for its first diffusion step and was stopped; the revised unmasked path has not been rendered end to end. 4-GPU FSDP stalled in NCCL init; the 19 Oct NCCL 2.32.3 preload may fix that but is untested here | Unknown; slow on 1 GPU |
| Ditto | Rejected by the user 19 Oct (mouth); not pursued | — |

### Milestone 0: bake-off (first deliverable)

1. **Test take first.** Chris records the guide's two-minute test take. We check
   framing, light, audio and frame rate with the persona grader and a TBDub render
   of one sentence, before the full session is recorded on a setup that fails.
2. **Full session**, per the recording guide.
3. **One fixed 45–60 s lesson**, two sections. Speech made once through the full
   speech pipeline in the cloned voice, approved, and frozen for all candidates.
4. **Render it with:**
   - TBDub over session spans;
   - LipForcing over the same spans;
   - FlashHead Pro (multi-take) from a session still;
   - LongCat 1.5 from a session still.
5. **Review.** Same audio, same scorecard, side-by-side and individual full-motion
   players.
6. **Chris watches and picks.** The winner decides delivery resolution, the GPU
   layout and the build of item 4 below.

A dry run of steps 3–5 can use Chris's existing lightboard footage while the session
is being arranged. It tests the pipeline, not the final quality.

## Output contract

Phase 2 composes; it does not re-render. So each lesson job writes separate layers:

| File | Content |
| --- | --- |
| `lesson.txt` | The approved script, including cues |
| `audio/master.wav`, `audio/cond16k.wav` | 48 kHz playback master; 16 kHz conditioning copy |
| `words.json` | Word timestamps aligned on the final master |
| `cues.json` | Phase 2 cues resolved to times |
| `sections/NN/presenter.mov` | Silent presenter plate, high-quality intermediate, at session resolution |
| `presenter_alpha.mov` | Person matte from a GPU video matter (BiSeNet is face-only). The plain backdrop in the guide makes this reliable |
| `lesson.mp4` | Phase 1 delivery: presenter full frame, master audio |
| `qa.json` | Scorecard |

- The session is framed with room on both sides so that sliding Chris left never
  reveals a frame edge or cuts off an arm.
- With an alpha matte and a separate background layer, the slide becomes a plain
  translation.
- Composition reuses the LongCat `composite.py` / `lightboard.py` pattern:
  code-rendered graphics, word-timed fades, CUDA blending, faces kept clear of
  graphics.

## Phase 2 preview (not scoped in detail)

- **Layout timeline:** full frame → split (presenter left, panel right) → full
  frame, driven by `[[show]]`/`[[hide]]`. Eased slide-and-scale of about 0.6 s,
  with the panel opening from the right.
- **Graphics:** a code-rendered library (SVG/HTML rendered to frames), animated in
  sync with word timestamps. Text and diagrams are never diffusion-generated.
- **Glances:** the guide asks for real glances toward screen right, where the panel
  will be. A cue can then start on recorded footage of Chris looking at the panel,
  instead of a synthesised head turn.

## Build list (phase 1)

| # | Item | Size |
| --- | --- | --- |
| 0 | Bake-off: test-take check, fixed script, frozen audio, 3–4 candidate renders, side-by-side review page | Medium |
| 1 | Session ingest: label to-camera, rest, glance and read spans; build the Chris persona (voice reference, rest pose, consent) | Medium |
| 2 | Lesson script parser and linter, `cues.json`, pronunciation map | Small |
| 3 | Speech stage as a job: per-sentence takes, word check, similarity ranking, trims, pause rules, section masters; reuses the assistant speech code | Medium |
| 4 | Studio audio approval and per-sentence regenerate | Medium |
| 5 | Motion plan (span selection, rest-pose joins) and the renderer adapter for the bake-off winner, section-parallel across GPUs | Large |
| 6 | Finishing, encode, QA scorecard | Medium |
| 7 | `/teacher` page: script editor, lint, audio review, render, review player, section re-render | Medium |
| 8 | Presenter matte and the output contract (needed by phase 2; can trail phase 1 acceptance) | Medium |
| 9 | Disclosure: on-screen AI label, watermark, C2PA | Small |

## Acceptance for phase 1

- A five-minute lesson that Chris watches start to finish and judges ready to
  show, with no visible joins, lurches or mouth artefacts and his own voice
  throughout.
- Zero missing or wrong words against the approved script.
- An edit to one section re-renders only that section.
- Runtime within the agreed budget. The planning default is "minutes per minute of
  video is fine, hours is not". The reference-driven path is the cheapest of the
  candidates: the two-minute Quality translation ran in 12.4 min wall on the box.
  LongCat at today's speed would be about 87 GPU-minutes per lesson minute.

## Out of scope for phase 1

Graphics and layout (phase 2), real-time or interactive use, other presenters (the
pipeline is persona-generic, but only Chris is tuned and reviewed), automatic lesson
writing from a topic, and other languages. The translate button from Product 3 can
come later.

## Open decisions

1. **Delivery resolution:** record in 4K regardless, and choose 1080p or 4K
   delivery after the bake-off shows how the mouth holds up.
2. **Framing:** chest-up (recommended for a teacher) or waist-up with more gesture.
3. **Backdrop and look:** plain mid-grey (recommended) or a dark studio. The
   wardrobe recorded becomes the lessons' look.
4. **Lesson length and budget:** typical lesson length, and the acceptable render
   time per lesson.
5. **Who writes scripts:** Chris, or an LLM draft from a topic plus the Dell
   knowledge base for Chris to edit.
