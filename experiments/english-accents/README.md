# English accent change (parked 30 Dec 2026)

Goal: keep a speaker in English but change their regional accent (Southern, Texan, Boston),
still sounding like themselves. Parked: after five listening rounds (19-20 Dec 2026) no open,
commercially usable method gave a convincing accent that still sounded like the speaker.

## What is here

- `accent-pipeline.patch`: the pipeline changes, removed from the box working copy when this was
  parked. Two settings, both off by default:
  - `TTS_ACCENT_REFERENCE_PATH`: the MOSS voice speaks each line from another speaker's recording,
    then the line is revoiced as the job's speaker (needs `VOICE_CONVERT_URL`).
  - `SAME_LANGUAGE_WORDING`: a same-language job has each line reworded by the LLM into a named
    way of speaking.

  The patch was cut against the box's uncommitted working copy of 30 Dec 2026, not against this
  branch's commit: `tts_moss.py` is not tracked here, and `tts_moss._own_voice` calls
  `tts_maya._revoiced` from the Gujarati work, which stays on the box. Apply with `patch -p1`.
- `first-tests/`: accent by written instruction and by reference clip (19 Dec).
- `video-test/`: compose overlays and the runner for the two Southern test videos.
- `rounds/`: scripts for the method comparison (rounds 1-5), run from `/data/accent-dec20/sota`
  on the box in per-model environments. File names say `speaker` where the box files carry the
  test speaker's name.

## Findings, by ear unless a number is given

| Tried | Result |
|---|---|
| Written accent instructions (MOSS, CosyVoice3) | No real accent |
| VCTK regional speaker as reference, revoiced | "A British person pretending to be Southern" |
| Reworded lines ("y'all", "shindig") | Caricature |
| Hurston-1 demo voices as reference | Not usable for a conference audience |
| Seed-VC v2 accent conversion | Garbles words (word match 0.71-0.77) |
| MOSS cloned from a public-domain speaker excerpt | Accent voice good, but it is a different voice |
| The same, revoiced as the speaker (Seed-VC, CosyVoice, Chatterbox VC, OpenVoice) | Accent flattened, or voice not the speaker's; delivery changes too |
| kNN-VC frame matching on the speaker's own recording | Voice kept (0.82-0.85), accent not right |
| Respelled lines in the speaker's cloned voice | Not right |
| MOSS fine-tune, 43 min of tagged clips, uncleaned | Room sound learned; strong run loses the speaker's voice |
| MOSS fine-tune, cleaned clips, reference-only rows, lr 3e-5 x 4 | Voice kept (0.79-0.84); accent unjudged at parking |

Accent sources were public-domain US government recordings from Wikimedia Commons, listed in
`rounds/accent-sources*.json`. No audio is kept in this repository.

Non-commercial or unreleased at the time, so not tested: Vevo (Amphion), OpenAccent, PACE.
