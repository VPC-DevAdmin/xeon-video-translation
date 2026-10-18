Assistant delivered-video diagnostics

1. Run the browser suite with --record true. A failed transport run is useful
   evidence but must not qualify a renderer or alignment change.
2. Prepare speaking windows:
   python prepare.py --run label=/absolute/run-directory --out /absolute/output
   Each window keeps the delivered audio/video relationship. Legacy recordings
   without recordingAt have only approximate event cropping; this is recorded.
3. Copy output files + manifest into an isolated server directory. Mount it at
   /eval, this script directory at /bench, scripts/ab/configs at /bench/configs,
   and the existing models/jobs volumes read-only at /models and /jobs.
4. Use the existing LatentSync image, one explicitly available GPU and a CPU
   limit, e.g. --gpus device=7 --cpus=4 -e OMP_NUM_THREADS=2. Run:
   python /bench/run.py --manifest /eval/manifest.json --out /eval/scores.json
     --config /bench/configs/syncnet_16_pixel_attn.yaml
   Do not overlap offline model initialization with latency qualification.
5. Compare matched-content scores:
   python compare.py --baseline baseline.json --candidate candidate.json
     --out comparison.json

The script uses the configured persona portrait and an explicit different-person
control in the manifest; replace these paths when testing another persona. The
manifest's video/audio paths must be the prepared, delivered recordings, not
uncompressed renderer output. Checksums identify exact models and inputs.

Identity: ArcFace cosine is a diagnostic, not percent similarity. Coverage and
lower-tail scores expose missing faces and inconsistent identity. Inspect visual
artifacts as well. voice.py adds CUDA XTTS speaker consistency against the configured voice
preview and a different-voice control using the same prepared manifest. Run
it separately in the existing backend GPU image with the same read-only models
and jobs mounts, --manifest /eval/manifest.json --out /eval/voice.json. It does
not certify an original-person voice clone; this persona uses a stock voice.
Voice likeness and naturalness still need listening review.

Sync: all offsets and the deliberately advanced audio control use the same
speech windows. Recovery of the injected shift checks sensitivity. It does not
prove a model's preferred absolute offset equals human-perceived synchronization.
Per-window spread exposes instability. An unreliable or unassessed result must
not be treated as passing, and must not drive automatic audio delay changes.

replay_vad.py is an offline diagnostic run in the ingest image with its deployed
VAD configuration. It bypasses Chromium's capture processing and network, so
passing here does not certify the live path.

Transition review: motion.py --video received.webm --out motion.json reports
head-crop frame differences and peak timestamps on a fixed 25 fps review grid.
Inspect those timestamps and timeline.join_events; high differences can also
be normal expression or head motion. Use --natural-transitions true in the live
runner to require no blended joins and an observed thinking-loop entry.

Reviewed silent-tail assets
bridge_ack_tail.py uses pinned RAFT-small on CUDA to align four silent end frames
with the thinking-loop entry. This is offline preprocessing, not extra live GPU
work. It refuses nonzero tail audio, leaves all spoken frames/audio and duration
unchanged, and writes candidates separately with source/target/content hashes.
Run export_ack_comparison.py for synchronized before/after clips, and run.py
--bridges /bridges for matched-frame identity diagnostics. Inspect all transitions
for occlusion/eye artifacts; higher identity scores alone cannot authorize them.
The manifest starts reviewed=false. After visual and objective validation, install
only the reviewed candidates plus manifest under assistant-cache/transitions.
The loader requires hashes of the exact source, candidate and current thinking
anchor, unchanged audio/text/pose, unchanged preceding frames and digital silence.
Unknown, modified or unreviewed assets fall back to the canonical cache. Removing
the transitions directory rolls back these refinements without regenerating clips.
Repeat this process for another persona; the Home Depot assets do not generalize
automatically. Keep the live no-blend gate: it refers to timeline dissolves, not
the offline motion-aligned interpolation in these reviewed silent frames.
