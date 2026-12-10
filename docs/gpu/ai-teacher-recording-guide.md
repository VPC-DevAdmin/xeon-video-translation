# AI teacher: recording guide for Chris

What to record so the AI teacher can make lessons from your face and voice. Scope
and reasons: [ai-teacher-scope-2026-11-06.md](ai-teacher-scope-2026-11-06.md).

Everything recorded becomes the look of every lesson. The outfit, the backdrop, the
light and the framing can't be changed later without recording again. Pick them as
you'd want the lessons to look.

## 1. Test take first (about 2 minutes)

Set up as below. Then record:

- 20 s standing still at rest;
- about 60 s talking to camera about anything;
- 30 s reading a paragraph aloud.

Send it before the full session. It gets checked for:

- framing and face size;
- focus, exposure and flicker;
- backdrop matting;
- audio noise and level;
- frame rate;
- one test sentence rendered with your cloned voice and a regenerated mouth.

This catches a bad setup before an hour of footage is shot on it.

### First test take, 9 November 2026 (`Training video - chris.mov`)

The clip was 48.6 s, Mac webcam, home office, ProRes 422 1080p at 24 fps.

**Usable as it is:**
- Centred head-and-shoulders framing at eye level.
- Mostly looking at the lens.
- Neutral expression.
- Even front light: face exposure is steady, with no clipped highlights.
- Room on both sides for the phase 2 slide.

**Not usable as the source:**
- **The audio track is digital silence.** Every sample is zero; the microphone
  wasn't captured. The voice clone and the speech-span planning both need it.
- **The real frame rate is about 22.8 fps.** 57 duplicated frames were inserted to
  fill 24 fps, one every 19–22 frames, which shows as a small hitch every
  ~0.85 s. Webcams drop frames when the light is too low for their exposure.
- **The face is small and processed.** At 1080p it is about 315 px cheek to cheek.
  That is the same as the lightboard footage, and it gets upscaled to the 512 px the
  mouth models use. Webcam noise reduction and sharpening smear the stubble and skin.
- **The backdrop is busy and personal.** Family photos fill the shelves, so they
  would appear in every published lesson, and the busy shelves make the phase 2
  matte harder.

**Fixes for the next take:**
- Record on a phone or camera at 4K 25 fps with exposure locked (for example the
  Blackmagic Camera app on an iPhone, which also records ProRes), not the laptop
  webcam.
- Add a key light.
- Record from the lav mic and confirm the level meter moves.
- Hang a plain backdrop, or at least clear the shelves behind the head.

## 2. Camera

| Setting | Use | Why |
| --- | --- | --- |
| Resolution | 3840×2160 (4K UHD) | Keeps your face well above the 512 px the mouth models work at |
| Frame rate | 25p. If unavailable, 50p. Avoid 29.97/59.94 if the camera allows | The renderers run at 25 fps; other rates force resampling |
| Shutter | 1/50 s (1/100 at 50p) | Natural motion blur, no strobing |
| Focus, exposure, white balance, ISO | All manual and locked | Auto changes mid-take show up as flicker between sections |
| Picture profile | Standard (not log, not HDR) | No grading step to match |
| Codec | Highest quality the camera offers (ProRes 422 HQ, or H.265 10-bit at the top bitrate) | Compression blocks become mouth artefacts |
| Mount | Tripod, lens at eye height, no movement, no zoom | The output is a locked-off shot |
| Stabilisation | Off | Stabiliser drift moves the frame |

A recent phone in its pro video mode, on a tripod with settings locked, is
acceptable if no camera is available. Run the test take on it first.

## 3. Framing

- **Chest-up** (top of the shirt pocket to just above the head) is recommended for
  teaching. Your face should fill roughly a quarter of the frame height.
- Centre yourself, with clear space on both sides. In phase 2 you slide left for a
  panel on the right, so nothing important (hands, shoulders) should touch the
  frame edges.
- Leave a little headroom; don't crop the top of the head.
- Mark your floor position and stand on the mark for every part of the session.

## 4. Backdrop and light

- **Backdrop:** a plain, matte, evenly lit mid-grey (recommended), about 1.5–2 m
  behind you. No green screen: green spill on skin and hair costs more than it
  helps with modern matting. No windows, patterns or objects behind you.
- **Light:** a soft key light at about 45° in front, a fill on the other side, and a
  rim or hair light from behind to separate you from the backdrop.
- **Lamps:** use LED panels rated flicker-free. Check them through the camera at
  your shutter speed.
- **No daylight:** it changes over the session.
- **Eyes:** no glare in your eyes. If you wear glasses, decide now whether lessons
  have them, and angle the lights to keep reflections off the lenses.

## 5. Wardrobe and appearance

- Solid, mid-tone colours, not grey (it would merge with the backdrop), not pure
  white and not black.
- No fine stripes, checks or small patterns (they shimmer), and no large logos.
- No shiny jewellery or anything that swings.
- Same outfit, hair and grooming for the whole session. Facial hair should be the
  same as it will be in future lessons. If you re-record later, match it.
- Keep hair off the face, and nothing in front of the mouth.

## 6. Audio

- A lavalier mic clipped mid-chest, out of shot or neatly hidden, or a shotgun mic
  just above the frame.
- 48 kHz, 24-bit. Peaks around −12 dBFS, never clipping.
- A quiet room: HVAC off, phones silent, soft furnishings to cut echo.
- If audio goes to a separate recorder, clap once on camera at the start of each
  take for sync.
- 10 s of room silence at the start of the session, without talking.

## 7. What to record (about 20 minutes of usable footage)

Do these in order. Short breaks between parts are fine; stay on your mark. Retakes
are cheap, so redo anything that felt off.

### A. Rest pose (2 minutes, in four 30 s takes)

Look at the lens, relaxed and present, mouth closed and relaxed. No smile, no
tension. Breathe, blink naturally, allow small natural movement.

This is the pose every lesson section starts and ends on. It is also what plays
during pauses, so it matters more than it looks.

### B. Anchors (about 3 minutes)

Twenty short repetitions of:

1. start at rest;
2. say one teaching sentence to camera (any sentence);
3. return to the same rest pose and hold for 2 s.

Sections are joined on these, so the return to the same rest pose is the important
part.

### C. Teaching to camera (8–10 minutes)

Explain topics you know well, as you would to one student across the table. Natural
pace, eye contact with the lens. Mix in:

- short and long sentences;
- questions;
- numbers and product names;
- an occasional pause to think.

Keep gestures moderate: hands mostly at chest height, never in front of the face or
mouth. Avoid turning more than about 30° away.

This is the main motion source. The lessons reuse its head and body movement under
new words, so neutral, all-purpose teaching movement works better than gestures
tied to specific words ("this big", pointing at things).

### D. Glances toward the panel (about 2 minutes)

Ten times:

1. from rest, glance toward **your left** (screen right, where the phase 2 panel
   will be);
2. hold a second as if reading something there;
3. come back to the lens.

Do some of them while talking ("as you can see here…"). Phase 2 uses these when a
graphic opens.

### E. Read speech for the voice (5 minutes)

Read aloud from a prompter or a sheet held just under the lens, in your normal
teaching voice. Include sentences with:

- numbers, dates and units;
- acronyms and Dell product names;
- questions and lists.

This is the source of your cloned voice, so the sound matters more than the picture
here.

### F. Room tone (30 s)

Silence, mic live, nobody moving.

## 8. Things that spoil footage

- A hand, mic, pen or cup in front of the mouth.
- Touching the face.
- Hair falling over the face.
- Chewing, drinking, or licking lips while speaking.
- Moving off the floor mark.
- Lights or camera settings changed between parts.
- Someone else speaking or entering the frame.
- Laughing mid-sentence. Fine in conversation, hard to reuse under new words.

## 9. Hand-off

- Copy the original camera files and audio files unchanged (no editing, no
  transcoding, no export from an editor).
- Name each file by part (A–F) and take number.
- Copy them to the box under `/data` (keep them off the small root filesystem).
- Add one note listing which takes you think are best.
- Record your consent in the persona record when the Chris persona is built from
  the session.
