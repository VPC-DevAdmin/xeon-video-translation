# Ditto trial (October 19)

Ditto (Ant Group, ACM MM 2025, Apache-2.0; github.com/antgroup/ditto-talkinghead,
HF digital-avatar/ditto-talkinghead) generates *motion* with a small diffusion model and
renders by warping the portrait's own pixels (LivePortrait-style). Trialled against the
shipped FlashHead Pro on the same portrait (persona 2e53e791 session image) and the same
audio: the six cached acknowledgement clips and a 12.9 s two-sentence reply in the
persona voice. Isolated containers on GPUs 5-7; live services untouched.

Setup on the XE7740: code /home/user/ditto-trial/ditto-talkinghead (c3e47ee), weights
/data/ditto-trial/checkpoints (PyTorch path only, 2.2 GB), venv /data/ditto-trial/venv on
the FlashHead image's torch 2.7.1+cu128 (onnxruntime-gpu 1.22). The published TensorRT
engines target Ampere and TRT 8.6, which does not support Blackwell; not used.
Streaming config = the PyTorch config with online_mode, overlap_v2=70, 10 steps
(the values of the published TRT online config).

| | Ditto (streaming, 10 steps) | FlashHead Pro |
|---|---|---|
| Speed, one GPU | 1.0x real time, first frame 0.64 s (PyTorch, unoptimized) | 0.87x |
| Output | 768x768, original framing | 512x512 crop |
| Lurch frames (7 videos) | 0 (largest change 2.2 mean) | 66 (6.9 mean) |
| Identity vs portrait, mean / lower tail (6 clips) | 0.91-0.95 / 0.85-0.92 | 0.90-0.92 / 0.78-0.86 |
| SyncNet reply offset / peak cosine | 0 ms steady / 0.58 | 40 -> 80 ms drifting / 0.80 |
| Mouth-audio correlation (7 videos) | 0.55 | 0.57 |
| Articulation range (reply) | 0.035; 0.048 at exp x1.3; 0.060 at x1.5 | 0.071 |
| Blinks | none in short clips by default; 13/min with a blink schedule | 19-66/min |

Speed profile (per frame, threaded stages): motion diffusion 40 ms (the limit at 25 fps),
decode 29 ms, warp 21 ms. fp16 autocast did not help; 5 steps gave 1.25x (30 ms): the
stage is launch/Python bound. TensorRT 10 or CUDA graphs are the likely route to headroom.

Visual review (artifacts/review/ditto-oct19): Ditto is sharp and stable with no smear and
holds identity, but during speech the mouth is often closed or pursed in a slight smile even
at exp x1.5; FlashHead visibly talks (open vowels, teeth) but smears and jerks.
Watch side-by-side-reply-ditto-vs-flashhead.mp4 (left Ditto x1.5, right FlashHead).

Scripts: experiments/assistant_quality/ditto_bench.py (timing, stage profile, settings),
compare_renderers.py (lurch, blinks, mouth-audio, articulation), run.py (ArcFace, SyncNet).

Mouth follow-up: emotion class 5 nearly froze the mouth (articulation 0.002-0.007), so the
default 4 stays. Scaling only the six lip keypoints raised the metric (x1.8: 0.066,
x2.2: 0.100 vs FlashHead 0.071, still 0 lurch), but visually it exaggerates a closed-lip
pucker rather than opening the mouth: on this closed-mouth smiling portrait Ditto's motion
opens the mouth less than FlashHead on vowels. Candidate fixes not yet tried: a portrait with
lips slightly parted; the 50-step offline sampler for cached clips.
Videos: ditto-x1.5-vs-ditto-lips1.8-vs-flashhead.mp4 (reply), ack-hmm-ditto-vs-flashhead.mp4
("Hmm, let me think that through", the clip with the visible FlashHead lurch).

Mouth fix attempts after review ("popeye" lower lip, closed mouth), October 19:
- Parted-lips source portrait (LivePortrait lip retargeting of the same portrait,
  experiments/ditto/parted_portrait.py; source lip ratio 0.0 -> 0.15 / 0.30). With 0.15 the
  mouth opens with real-looking teeth on vowels; 0.30 looks like a fixed toothy grin.
- Ditto's 50-step offline sampler (first frame ~8 s, 0.79x; usable for cached clips only)
  also opens the mouth on the original portrait.
| reply (same audio) | lurch | mouth-audio corr | articulation |
|---|---|---|---|
| Ditto streaming, original portrait | 0 | 0.31 | 0.035 |
| Ditto streaming, lips 0.15 | 0 | 0.41 | 0.069 |
| Ditto streaming, lips 0.30 | 0 | 0.44 | 0.102 |
| Ditto offline 50 steps, original | 0 | 0.26 | 0.077 |
| Ditto offline 50 steps, lips 0.15 | 0 | 0.33 | 0.078 |
| FlashHead Pro | 18 | 0.39 | 0.071 |
Videos for review: reply-2x2-ditto-variants-vs-flashhead.mp4, ack-hmm-ditto-parted-vs-flashhead.mp4.

Verdict (user review, October 19): FlashHead Pro is the clear winner over every Ditto
variant, including the parted-lips portrait and the 50-step sampler. Ditto is not pursued.
