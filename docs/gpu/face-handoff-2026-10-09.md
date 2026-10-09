# Smooth outgoing-face handoffs

## Finding

The generated settling tail ends 0.36 seconds after a speaker's span. The old
layering service copied the already-composited whole-head ROI until that point,
then returned to the source in one frame. Frame 53 to 54 at 2.16 seconds is one
example. The earlier accepted master already exhibits the same jump. Its fixed
face detail proxy increases 37.6%, versus 30.5% in V7. This does not support
attributing the issue to the latest exterior matte stabilization. Broad-head
compositing changes the region affected, but the hard-stop behavior predates it.

## Change

The `cuda-aligned-face-settle-v2` policy restores source appearance over the
silent tail, ending on the source before the following frame. It aligns the
same-time generated/source crops with pinned CUDA RAFT Small bidirectional
flow, morphs their geometry toward each other, and uses a smoothstep appearance
transition. It does not mix neighboring video frames. Speech core generation,
audio, frame ordering and the opaque speech mouth mask remain unchanged.
This does blend aligned same-time images during silence; visual approval is
still necessary to assess subtle ghosting or anatomy changes.

Alignment checks include head and lip correspondence. Unreliable alignment
fails instead of reverting to an unaligned dissolve. The broad head union and
exterior feather keep the surrounding source intact. Global tail progress is
preserved when the tail crosses a gap or another output piece. Tails stop at
shot cuts; fewer than two tail frames are omitted.

Final decoded export checks now inspect outgoing faces during another person's
speech. Nose/eye anchors support closed-mouth and profile heads. The upper-head
texture transition proxy uses provisional thresholds; it cannot certify facial
anatomy, realism or generalization to unseen clips. Review regions are bounded
to 42 frames, share the existing decoder pass, and support at most 16 simultaneous
outgoing faces. Raw frame buffers do not grow with video duration.

Existing content-addressed identity geometry can now be read directly from the
model cache. Host work only reads geometry metadata; no neural inference runs
on CPU. This avoids loading the legacy renderer just to reuse a reviewed face
track. Cache misses still require the CUDA identity-tracking service. The
legacy service remains stopped while GPU 2 is reserved for the user's test.

## Validation

V8 (`visual-v8-aligned-handoff`) is 3001 frames at 25 FPS, 120.04 seconds. All 18
raw generation hashes match V7. Speech core lip alpha minima remain 1.0. Decoded
24 kHz mono audio matches the accepted master exactly. Audio content, timing,
clause timing and automatic screening have no failures. Full generation and
delivery checks took 328.58 seconds with shared demo load on GPUs 3, 4 and 5.
GPU 2 was not allocated to any trial service.

The final encoded intro's fixed-face detail change at frame 53 to 54 is 1.77%.
The outgoing-face proxy flags four of five old handoffs and none in V8. All 65
reviewed handoff/context frames are assessed. All five shadow tail probes pass
the additional lip-alignment guard; intermediate assessed lip consistency is
at least 0.9999999. The guard was added after the full render; it changes rejection
behavior and telemetry, and the five tail probes validate it separately.

Local checks: 112 backend tests, 26 tensor/diagnostic tests and 6 service API
tests pass. The stale service readiness test fixture was updated to include the
already-required cache and face-parser audits. Full unrelated backend tests
were not repeated; their previously documented dependency/fixture failures
remain outside this focused validation.

The review artifact is under `outputs/aligned-handoff-oct9/` in the Codex work
folder. The evidence JSON beside this document records hashes and measurements.
This branch remains unmerged pending viewing approval. Production code and
current TBDub services were not replaced; owned trial containers were removed.
Backend and renderers must be upgraded together: readiness advertises both
aligned settling and outgoing-face review, and the client rejects old workers.
Tail cache identities and incoming-tail dependencies include the new policy.
