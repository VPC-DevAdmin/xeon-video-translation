# Complete video dubbing / video speech translation systems: open-source pipelines, commercial feature benchmark, evaluation, latency (as of 10 December 2026)

Provenance key used below: **[fetched]** = I opened the page itself; **[snippet]** = taken from a search-result summary only, page not opened, treat as lower confidence. Dates are the date of the source or the date the source reports.

## 1. Open-source end-to-end dubbing projects and their architecture

### Takeaway
The open-source field is dominated by cascade "ASR -> LLM translate -> TTS -> mux" tools (pyVideoTrans, VideoLingo, KrillinAI/OpenCreator, YouDub, SoniTranslate, open-dubbing); almost none of them modify video frames, so an integrated lip-sync + face-restore + HLS delivery pipeline is ahead of them on the visual side. Where they are ahead is on text and workflow: NLP/LLM subtitle segmentation, terminology glossaries, reflect-and-rewrite translation, per-speaker voices via diarization, background-audio preservation, pause-and-proofread at every stage, and JSON/SRT edit-and-rebuild.

### Cited Findings

**Roundup with stars / licence / last push (third-party, as of 24 Oct 2026) [fetched]**
- A March 2026 roundup (updated 24 Oct 2026) lists: Voice-Pro 13.3k stars, GPL-3.0, last push 13 Jul 2026 (Whisper, F5-TTS, CosyVoice, Kokoro, Edge-TTS, vocal separation, Gradio); pyVideoTrans 19.5k, GPL-3.0, 23 Oct 2026; VideoLingo 18.9k, Apache-2.0, 30 Sep 2026; OpenCreator (formerly KrillinAI) 13.9k, Apache-2.0, 24 Oct 2026; SoniTranslate 1.4k, Apache-2.0, 29 Aug 2026; YouDub 5.7k, Apache-2.0, 24 Oct 2026 (sentence-level voice references, optional background-audio preservation); Linly-Dubbing 3.4k, Apache-2.0, last push 5 Mar 2025; OpenDub 11 stars, MIT, 10 Oct 2026 (about 8 GiB of local weights, segment editing, duration fitting); Softcatala/open-dubbing 436, Apache-2.0, 8 Jul 2025; Chenyme-AAVT about 3.1k, archived. The article states it ran no benchmarks and that model weights may carry their own terms. — [videodubbing.com roundup](https://videodubbing.com/blog/post/best-open-source-video-dubbing-tools-2026/)
- The same roundup says pyVideoTrans fits audio to existing video timing but does not modify frames for lip movement, and that Linly-Dubbing's lip-sync is separate Linly-Talker work, not automatic. — [videodubbing.com roundup](https://videodubbing.com/blog/post/best-open-source-video-dubbing-tools-2026/)

**pyVideoTrans [fetched, Dec 2026]**
- Code is GPL-3.0; the README disclaimer says the licence does not cover bundled local models, third-party APIs or their outputs. About 20.0k stars, 2,109 commits. — [pyvideotrans repo](https://github.com/jianchang512/pyvideotrans)
- Pipeline: "ASR -> Subtitle Translation -> TTS -> Video Synthesis", with optional manual-proofreading pauses after recognition, translation and dubbing. ASR options include faster-whisper, WhisperX, Parakeet, Qwen3-ASR and cloud APIs; translation via DeepSeek/ChatGPT/Claude/Gemini/Ollama or offline HY-MT2 / M2M100; TTS via Edge-TTS, ChatTTS, Chatterbox, ElevenLabs and cloning engines F5-TTS, OmniVoice, Qwen3-TTS, GPT-SoVITS, Index-TTS, CosyVoice. — [pyvideotrans repo](https://github.com/jianchang512/pyvideotrans)
- Speaker diarization feeds "multi-role dubbing" (different voice per speaker); vocal separation and audio-video alignment are offered as utilities; CLI, WebUI, Docker and Windows exe are provided. — [pyvideotrans repo](https://github.com/jianchang512/pyvideotrans)

**VideoLingo [fetched, Dec 2026]**
- Apache-2.0. Stages: yt-dlp download; word-level ASR + alignment; NLP + LLM subtitle segmentation; custom and AI-generated terminology; translation with optional reflection and natural rewriting; length-limited subtitle splitting; dubbing; resumable progress with pause/stop at any step. — [VideoLingo README](https://raw.githubusercontent.com/Huanshere/VideoLingo/main/README.md)
- Default ASR is now local Qwen3-ASR with Qwen3-ForcedAligner (WhisperX is a manual install); TTS adapters: OpenAI, Fish Audio, SiliconFlow Fish/CosyVoice2, GPT-SoVITS, Edge TTS, F5-TTS, custom. — [VideoLingo README](https://raw.githubusercontent.com/Huanshere/VideoLingo/main/README.md)
- Stated limitations: no automatic per-speaker voices; one primary language per audio segment; numbers and symbols may lack reliable word timings; LLM must return valid structured JSON; dub timing depends on translation length, TTS and speech rate. — [VideoLingo README](https://raw.githubusercontent.com/Huanshere/VideoLingo/main/README.md)

**KrillinAI, now OpenCreator [fetched, Dec 2026]**
- Apache-2.0 badge. Video-translation flow: import, transcribe (cloud or local Whisper / faster-whisper / WhisperKit / whisper.cpp), LLM-context subtitle segmentation and alignment, translate, dub with optional custom voice sample, export SRT/audio/video in landscape or portrait. Claims 123 source / 124 target language options; coverage depends on the configured provider. The project has broadened into a general creator tool (image/video generation "skills"). — [KrillinAI README](https://raw.githubusercontent.com/krillinai/KrillinAI/master/README.md)

**Linly-Dubbing [fetched]**
- Apache-2.0; derived from YouDub-webui. Stages: yt-dlp, Demucs separation (UVR5 is an unchecked to-do), WhisperX or FunASR (with speaker recognition), translation via OpenAI / Qwen / Google Translate, TTS via Edge TTS / XTTS / CosyVoice / GPT-SoVITS, then subtitles + background music + speed adjustment. Lip-sync is an unchecked to-do item. — [Linly-Dubbing README](https://raw.githubusercontent.com/Kedreamix/Linly-Dubbing/main/README.md)
- Note: XTTS weights are under a non-commercial licence (Coqui CPML); that is my prior knowledge, not confirmed in this pass — see Gaps.

**Softcatala open-dubbing [fetched]**
- Apache-2.0, 443 stars, "experimental" CLI. Demucs separation; pyannote segmentation-3.0 / speaker-diarization-3.1 (gated on Hugging Face); faster-whisper (source language detected from the first 30 s); NLLB-200 or Apertium; Coqui TTS / Meta MMS / Edge TTS / OpenAI TTS or a custom TTS via API/CLI. Gender detection picks the synthetic voice. Post-editing: edit `utterance_metadata_XXX.json` (translated text, gender, speed) and rebuild with `--update`. No formal quality metrics published. — [open-dubbing repo](https://github.com/Softcatala/open-dubbing)

**SoniTranslate [fetched]**
- Code Apache-2.0; README warns model weights (e.g. pyannote) may carry commercial restrictions. Components: vocal separation, optional pyannote diarization, Whisper large-v3 (or variants), deep-translator or GPT, TTS (edge-tts, BARK, Coqui XTTS, Piper, MMS), then voice conversion (RVC, FreeVC, OpenVoiceV2). Features: up to 12 speakers, "Overlap Reduction", acceleration-rate regulation, SRT/ASS/soft/burned/per-speaker subtitles, batch and playlist processing. Last README changelog entry is May 2024. — [SoniTranslate README](https://raw.githubusercontent.com/R3gm/SoniTranslate/main/README.md)

**Newer 2026 projects [snippet only]**
- "VoiceStudio" describes itself as a fully local ElevenLabs alternative with cloning and dubbing across 646 languages (docs updated 23 Nov 2026); "OpenDub" dubs into 17 languages in the speaker's cloned voice, timed line by line, with burned-in subtitles. Neither was opened or verified. — [voicestudio docs](https://www.greptile.com/grepository/debpalash/voicestudio/docs/media-localization); [videodubbing.com roundup](https://videodubbing.com/blog/post/best-open-source-video-dubbing-tools-2026/)

**Research systems (video-conditioned dubbing TTS, 2025-2026) [snippet only]**
- Recent academic "automated video dubbing" work is mostly same-language, lip-conditioned TTS: VoiceCraft-Dub (Apr 2025, neural codec LM), DeepDubber-V1 (Mar 2025), SyncVoice (Dec 2025, vision-augmented TTS), DiFlowDubber (Mar 2026, discrete flow matching), PS-TTS (Apr 2026, phonetic synchronisation), and the VoxDub bilingual lip-synchronised dataset (Oct 2026). — [VoiceCraft-Dub](https://arxiv.org/html/2504.02386); [DiFlowDubber](https://arxiv.org/pdf/2603.14267); [PS-TTS](https://arxiv.org/pdf/2604.09111); [SyncVoice](https://arxiv.org/pdf/2512.05126); [VoxDub](https://arxiv.org/html/2610.25259v1)

### Inferences
- No surveyed open project combines voice cloning, generative lip-sync, face restoration and segment-streamed delivery; the benchmark pipeline's visual stack and HLS delivery are differentiators. Its automatic re-recognition screen of each synthesized line also has no documented equivalent in these READMEs (they rely on human proofreading pauses instead).
- Features that recur in open projects and are cheap to add to a span-by-span pipeline: (1) terminology glossary injected into the LLM prompt; (2) translate -> reflect -> rewrite pass with a duration/length budget; (3) diarization-driven per-speaker voice references; (4) background-stem preservation and remix; (5) edit one line and rebuild only that span; (6) SRT/ASS export of source and target; (7) pause/resume checkpoints.
- Licence pattern: application code is mostly Apache-2.0 (pyVideoTrans and Voice-Pro are GPL-3.0), but the binding constraint is model weights (pyannote gating, XTTS/F5/Fish non-commercial terms, separation checkpoints — see section 2).

### Gaps
- ViDubb and Auto-Synced-Translated-Dubs were not examined in this pass; no licence or activity data collected.
- YouDub's 2026 architecture (desktop packaging, sentence-level voice references) is known only through the third-party roundup.
- pyVideoTrans's audio/video alignment algorithm (speed up audio vs. slow video) lives in a linked `Synchronize.md` that I did not read.
- VideoLingo's README no longer spells out the individual "translate-reflect-adapt" steps; the three-step description commonly attributed to it could not be re-verified from the current README.
- I did not open the LICENSE files directly; licences are from READMEs/badges and one third-party roundup. Star counts differ slightly between sources (e.g. open-dubbing 436 vs 443) because of capture dates.
- The non-commercial status of XTTS (CPML), F5-TTS and Fish weights was not re-checked here.

## 2. Commercial feature benchmark (features only)

### Takeaway
The recurring commercial feature set is: voice-preserving dub, optional lip-sync toggle, automatic multi-speaker detection, background audio retention, an editable transcript with per-line regeneration, glossary and pronunciation control, SRT export/import, shareable proofreading, and visible "AI-translated" labelling with viewer-side language switching. Live translation exists commercially for audio (Google Meet at about 2-3 s lag) but not for lip-synced video; ElevenLabs explicitly says realtime dubbing is not available.

### Cited Findings

**HeyGen Video Translate**
- Proofread workflow: translated script beside the video; edit text; change or clone the voice; highlight a word to see and adjust its phonetic spelling; apply a brand glossary in Advanced settings; "dynamic duration" lets timing flex across languages; lip-sync is an on/off choice (audio-only translation if off); download script as Excel, translation SRT or original SRT, edit offline and re-upload; upload SRT/ASS; invite proofreaders by email or share link. [fetched, Dec 2026] — [HeyGen Academy: proofread](https://www.heygen.com/academy/Localization/how-to-proofread-your-video)
- Marketing pages claim 175+ languages with voice and mouth-movement preservation and multi-speaker detection; the brand glossary supports forced translations, protected terms and pronunciation guidance; one secondary source describes "Speed" and "Precision" lip-sync tiers; a review reports weaker lip-sync at side angles and in low light. [snippet] — [HeyGen translate](https://www.heygen.com/translate); [perso.ai review](https://perso.ai/blog/heygen-ai-dubbing-review-2026)
- Consent: HeyGen blocks a digital twin until the subject records an on-camera consent statement ("I, [Full Name], hereby allow HeyGen to use the footage of me to build a HeyGen avatar"); the check is semantic rather than word-for-word; enterprise can upload a pre-recorded consent video; voices may be cloned only with prior explicit permission and never for under-18s. [snippet] — [HeyGen avatar consent docs](https://www.heygen.com/docs/avatar-consent); [HeyGen blog](https://www.heygen.com/blog/ai-avatar-consent-brand-controls); [HeyGen moderation policy](https://www.heygen.com/moderation-policy)

**ElevenLabs Dubbing [fetched, Dec 2026]**
- 90+ languages; Dubbing v2 adds dialect targets (en-GB, es-MX, pt-BR); automatic detection of up to 32 speakers including overlapping speech; original music/effects/ambience retained; up to 180 min in-app, 3 GB via API, 4K source; transcript editing in the UI; per-segment regeneration (API transcript editing/regeneration is Enterprise-only); free-tier output is watermarked. — [ElevenLabs dubbing docs](https://elevenlabs.io/docs/overview/capabilities/dubbing.md)
- Stated limits: "Realtime or live dubbing isn't available"; Dubbing v2 is alpha; dubbed video is a preview, not a production master; no 5.1; Dubbing Studio (v1) is in maintenance mode; the document does not mention lip-sync. — [ElevenLabs dubbing docs](https://elevenlabs.io/docs/overview/capabilities/dubbing.md)
- Dubbing Studio lets users add speaker tracks, upload non-voiced tracks (sfx/music) and export SRT, CSV and WAV. [snippet] — [Dubbing Studio docs](https://elevenlabs.io/docs/eleven-creative/products/dubbing/dubbing-studio)

**YouTube auto-dubbing [fetched help page, Dec 2026]**
- Expressive speech "tries to match the original speaker's pitch and intonation" on flagged language pairs and is not always applied even when supported. Lip sync is experimental, for select channels and eligible videos/languages, enabled under "Allow experimental features"; lip-sync previews can take up to several days. — [YouTube Help](https://support.google.com/youtube/answer/15569972?hl=en)
- Creator controls: on/off, "Publish manually" to review first, preview dub and transcript, publish/unpublish/delete; automatic dubs cannot be edited. Viewers can switch between original and dubbed tracks and set preferred languages. Dubs are labelled "auto-dubbed" in the description. Ineligible: over 120 min, little speech, undetectable language, speech too fast for a listenable dub, copyrighted content. — [YouTube Help](https://support.google.com/youtube/answer/15569972?hl=en)
- Press coverage: 27 languages generally available; Expressive Speech in 8 languages (English, French, German, Hindi, Indonesian, Italian, Portuguese, Spanish); lip-sync pilot initially for English, French, German, Spanish, Portuguese, optimised for 1080p, possibly a paid creator feature. [snippet, early 2026] — [YouTube blog](https://blog.youtube/news-and-events/youtube-auto-dubbing-expressive-speech/); [TechSpot](https://www.techspot.com/news/109532-youtube-introduces-ai-lip-syncing-auto-dubbed-videos.html); [Tribune](https://tribune.com.pk/story/2573661/youtube-tests-ai-lip-syncing-feature-for-auto-dubs-with-potential-paid-access-for-creators)

**Meta AI translations for Reels [fetched]**
- Mimics the creator's voice and tone; optional lip sync; reels carry a "Translated with Meta AI" label; viewers can turn translation off or choose the original language; free for Facebook creators with 1,000+ followers and all public Instagram accounts where Meta AI is available. Languages: English, Spanish, Hindi, Portuguese, then Bengali, Tamil, Telugu, Marathi, Kannada, and (Instagram, as of 14 Jul 2026) French, German, Italian, Japanese, Korean. — [Meta Newsroom](https://about.fb.com/news/2025/10/discover-reels-around-world-meta-ai-translation/)

**Live meeting translation**
- Google Meet speech translation: earlier cascaded pipelines gave 10-20 s delay; the team found about 2-3 s to be the "sweet spot" (faster was hard to follow, slower disrupted conversation); uses a single audio-to-audio model; preserves the speaker's voice; translates idiom literally and handles tone/irony poorly (Sep 2025). [fetched] — [Google blog](https://blog.google/products/workspace/google-meet-langauge-translation-ai/)
- Meet speech translation went GA for business in Feb 2026, reached mobile in Apr 2026, and by Oct 2026 covered any combination of 63 languages with automatic language detection; a newer model is reported at about 2 s lag (press and Google name the model differently). [snippet] — [Workspace Updates Feb 2026](https://workspaceupdates.googleblog.com/2026/02/speech-translation-meet-ga.html); [Workspace Updates Oct 2026](https://workspaceupdates.googleblog.com/2026/10/real-time-speech-translation-in-google-Meet-expands-to-63-languages-with-automatic-language-detection.html); [Digital Trends](https://www.digitaltrends.com/computing/gemini-4-live-translate-cuts-the-awkward-lag-from-translated-google-meet-calls/)
- Microsoft Teams Interpreter: a vendor blog says GA in Feb 2025 with voice in 9 languages; no Microsoft-published latency figure found. [snippet, third-party] — [Fora Soft](https://www.forasoft.com/blog/article/ai-real-time-translation-for-remote-work)

**Rask AI, Synthesia, Deepdub, Sync Labs [snippet, comparison blogs, several written by competitors]**
- Rask: 130+ languages, team collaboration, lip-sync gated to a higher plan and criticised in reviews; Synthesia: lip-sync rated highly, API/bulk workflows, "Dubbing 2.0" reported 15 Jul 2026; Deepdub: "emotion-aware", broadcast-oriented; Sync Labs: API-first lip-sync that works on any supplied video (live action, animation, AI-generated). — [3Play Media](https://3playmedia.com/blog/8-best-ai-dubbing-tools/); [Synthesia roundup](https://www.synthesia.io/post/best-video-translator-apps); [dev.to buyer's guide](https://dev.to/jondavis/lip-sync-tools-in-2026-a-developers-buyers-guide-with-benchmarks-trade-offs-4e4h); [sync.so blog](https://sync.so/blog/best-synthesia-alternatives)

**Source separation for background preservation: licences**
- BS-RoFormer / Mel-Band RoFormer: licence is per checkpoint. Widely used community weights are labelled CC-BY-NC-SA-4.0 (non-commercial); some ZFTurbo-trained checkpoints are MIT, but one was trained on MUSDB18-HQ, itself a non-commercial research dataset. [snippet] — [unblend model card](https://huggingface.co/Ryan5453/unblend); [roformer-models README](https://huggingface.co/AEmotionStudio/roformer-models/blob/main/README.md)
- Demucs / HTDemucs: code is MIT, but whether MIT covers the released weights is disputed in an open Hugging Face discussion. [snippet] — [HTDemucs discussion](https://huggingface.co/adefossez/HTDemucs/discussions/1)
- SAM Audio (Meta, released 16 Dec 2025): weights under Meta's "SAM License"; a third-party mirror summarises it as permitting commercial use and derivatives with use restrictions (military etc.); text/visual/span-prompted separation, large/base and "-tv" variants. [snippet; licence summary is third-party] — [Meta SAM Audio](https://ai.meta.com/samaudio/); [The Register](https://www.theregister.com/2025/12/16/meta_sam_ai_audio/); [mirror README](https://huggingface.co/AEmotionStudio/sam-audio-models/blob/main/README.md)

### Inferences
Feature recurrence matrix (from the sources above; "?" = not established in this pass):

| Feature | HeyGen | ElevenLabs | YouTube | Meta Reels | Open pipelines |
|---|---|---|---|---|---|
| Voice preservation | yes | yes | expressive speech (pitch/intonation) | yes | via cloning TTS |
| Lip-sync toggle | yes | no (not documented) | pilot | optional | rare |
| Multi-speaker detection | yes | up to 32 | ? | ? | pyVideoTrans, SoniTranslate, open-dubbing |
| Background audio kept | ? | yes | ? | ? | Demucs-based in several |
| Edit transcript, re-dub line | yes | yes | no (regenerate whole) | ? | open-dubbing JSON, pyVideoTrans pauses |
| Glossary / pronunciation | both | ? | no | no | VideoLingo glossary |
| SRT export / import | both | SRT/CSV export | n/a | n/a | common |
| Shared review workflow | yes | ? | publish-manually gate | ? | no |
| AI label shown to viewer | ? | watermark on free tier | "auto-dubbed" | "Translated with Meta AI" | no |
| Live / streaming | captions only (unverified) | explicitly no | no | no | no |

- Reasonable additions for an open span-based pipeline, ordered by how often they recur commercially: per-line edit and regenerate (the span architecture already supports it), glossary + pronunciation overrides, background-stem preservation, multi-speaker voices, SRT export, lip-sync on/off (audio-first delivery), a visible "AI-translated" label plus original/translated toggle.
- For background preservation in a commercial setting, SAM Audio looks like the most permissive strong option, but only after reading Meta's licence text; RoFormer community weights and possibly Demucs weights are not clearly commercial-safe.

### Gaps
- Papercup, Captions, Deepdub and Sync Labs: no primary documentation was read; Papercup's current operating status was not verified.
- No primary source for emotion-transfer or accent-selection controls beyond ElevenLabs dialect targets and YouTube expressive speech.
- HeyGen's processing turnaround, its exact language count (175+ vs 130+ in different sources) and any true live video translation product were not verified.
- Microsoft Teams Interpreter details come from a single vendor blog.
- I did not read Meta's SAM License or the Demucs weight licence directly.

## 3. Evaluation of dubbed video

### Takeaway
There is no single accepted dubbing benchmark as of late 2026: IWSLT ran a dubbing track in 2023-2024 (isochrony-focused, human judgement primary) but the 2026 campaign has subtitling and no dubbing track. The best current guidance is the June 2026 Sony/CMU COMPASS study: use a compact multi-axis metric set, expect COMET-style translation metrics and timing/prosody metrics (delta duration, chars-per-second ratio, AutoPCP) to track human dubbing judgements, and do not use UTMOS/NISQA as a proxy for listener preference.

### Cited Findings
- IWSLT 2023 dubbing task: centred on isochrony (translated speech matching source speech/pause timing); automatic MT-quality and isochrony metrics reported, human judgement primary. IWSLT 2024 repeated automatic metrics with human evaluation "TBD". [snippet] — [IWSLT 2023 dubbing](https://iwslt.org/2023/dubbing); [IWSLT 2024 dubbing](https://iwslt.org/2024/dubbing)
- IWSLT 2026 findings cover ten shared tasks and 30+ teams; the track list has subtitling (reading speed, synchrony with voices, line and characters-per-line limits; ITV, Asharq-Bloomberg and YODAS domains) and no dubbing track. [snippet] — [IWSLT 2026 proceedings](https://aclanthology.org/volumes/2026.iwslt-1/); [IWSLT 2026 subtitling](https://iwslt.org/2026/subtitling)
- IsoChronoMeter (Oct 2024): reference-free isochrony metric that uses a TTS duration predictor to compare estimated source and target durations. [snippet] — [IsoChronoMeter](https://arxiv.org/html/2410.11127v1)
- COMPASS, "Benchmarking Speech-to-Speech Translation Models" (Sony + CMU, 2 Jun 2026) [fetched, first half of paper]: 1,248 model-language configurations across end-to-end, two-stage and three-stage systems; eight axes (text translation quality, ASR-based translation quality, naturalness, speaker consistency, prosody/emotion, isochrony, isometry, lip sync) with 46 metrics. — [COMPASS](https://arxiv.org/html/2606.03241v1)
  - Metrics: BLEU, ChrF++, TER, COMET-DA, COMET-Kiwi, BLASER, WER; isochrony via delta duration, relative duration error, speech overlap, duration ratio; isometry via character-length ratio and chars-per-second ratio; speaker-embedding cosine; UTMOS, NISQA; lip sync via viseme DTW and co-occurrence; prosody via AutoPCP, F0/energy similarity, emotion match.
  - Human protocol: three native annotators, 5-point Likert, on dubbing (MELD-ST EN<->JA, 50 clips), podcasts and medical. Krippendorff alpha for dubbing 0.68-0.85, lowest for lip sync (0.68) and timing (0.72).
  - Correlations: COMET-DA and Semantic Score most consistent across domains (|rho| >= 0.79); in dubbing, AutoPCP, CPS ratio and delta duration reach about rho 0.91; UTMOS and NISQA near zero or negative (NISQA rho = -0.90 against emotional preservation in dubbing).
  - Recommendations: about 10 metrics per direction preserve rankings (rho > 0.80) at about 2.5x less evaluation time; best-vs-worst gaps exceed 30% on naturalness and speaker preservation but only a few points on translation quality.
- VoxDub (Oct 2026): objective WER and SIM-o (speaker-embedding cosine), plus human CMOS, SMOS and a "Sync-MOS" for lip-speech synchrony; 10 samples per test set, 15 raters. [snippet] — [VoxDub](https://arxiv.org/html/2610.25259v1)
- VoiceCraft-Dub (Apr 2025): SyncNet LSE-D / LSE-C for lip sync, WavLM speaker similarity, human ratings of naturalness, intelligibility, expressiveness, lip sync and similarity. [snippet] — [VoiceCraft-Dub](https://arxiv.org/html/2504.02386)
- DiFlowDubber (Mar 2026) warns that using the same speaker-embedding extractor for generation and for SECS scoring biases the metric, and adds a listener study (20 listeners, 30 samples, 1-5 scale). [snippet] — [DiFlowDubber](https://arxiv.org/pdf/2603.14267)
- Hibiki human protocol (Feb 2025): MOS 1-5 for quality, speaker similarity and naturalness, 30 samples per model, 15 raters each. [fetched] — [Hibiki](https://arxiv.org/html/2502.03382v1)
- YouTube uses "speech too fast for a listenable dub" as an eligibility gate, i.e. a production speech-rate check. [fetched] — [YouTube Help](https://support.google.com/youtube/answer/15569972?hl=en)

### Inferences
- A low-cost automatic scorecard consistent with the literature: COMET-Kiwi (reference-free) on the translated text; ASR round-trip WER/CER on synthesized audio (the benchmark pipeline's existing screen is exactly this intelligibility proxy); speech-overlap / delta-duration / chars-per-second ratio per span for isochrony; speaker-embedding cosine using an extractor different from the one inside the TTS; LSE-C/LSE-D or viseme-based score for lip sync; treat UTMOS/NISQA as a defect detector only.
- Human evaluation should be small and comparative: 10-15 raters, 10-30 clips, MOS/CMOS/SMOS plus a sync rating, or side-by-side A/B preference. Because human agreement is weakest on lip sync and timing, those are better judged by whole-clip A/B viewing than by fine-grained Likert scales.
- ASR round-trip screening catches wrong or garbled words but not prosody, emotion, speaker drift or timing, so it should be paired with a duration check and a speaker-similarity check.

### Gaps
- No source found describing MUSHRA being used for dubbed video specifically; evidence found is MOS/CMOS/SMOS/Likert and A/B.
- I could not confirm whether IWSLT 2025 had a dubbing track; the 2026 list has none.
- The second half of the COMPASS paper (about 98k characters) was not read; its released metric subsets and code availability are unverified.
- No public leaderboard comparing commercial dubbing products on these axes was found.

## 4. Latency: reported turnaround and system-level techniques

### Takeaway
Published "real-time" numbers are for audio-only simultaneous translation (about 2-5 s lag) and for talking-head generation in isolation (tens to hundreds of ms per frame); nobody found here publishes a validated end-to-end figure for lip-synced video translation of arbitrary footage, and YouTube's lip-sync previews can take days. The documented architectural lever is asynchronous, queue-decoupled pipeline parallelism with compiled models (up to 3.1x reported), which maps directly onto span-level parallelism across multiple GPUs.

### Cited Findings
- Asynchronous pipeline parallelism (arXiv 2512.18318, 20 Dec 2025, IEEE Big Data 2025 workshop): translation, speech and lip-sync modules run concurrently, decoupled by message queues; context-adaptive silence detection cuts the stream at semantically coherent boundaries; graph compilation, mixed-precision quantisation and kernel fusion; "up to 3.1 times" lower end-to-end latency than sequential. No absolute latency, model names or hardware on the abstract page. [fetched abstract] — [arXiv 2512.18318](https://arxiv.org/abs/2512.18318v1)
- Companion paper on multilingual video conferencing (Dec 2025): names cumulative sequential inference latency and quadratic multi-user scaling as obstacles; uses turn-taking and a segmented processing protocol; reports real-time throughput (tau < 1.0) on modern hardware. [snippet] — [arXiv 2512.13904](https://arxiv.org/html/2512.13904v1)
- Google Meet: 10-20 s for the old cascade versus a 2-3 s target with an audio-to-audio model; about 2 s reported for the late-2026 model. — [Google blog](https://blog.google/products/workspace/google-meet-langauge-translation-ai/); [Digital Trends](https://www.digitaltrends.com/computing/gemini-4-live-translate-cuts-the-awkward-lag-from-translated-google-meet-calls/)
- Hibiki (Kyutai, Feb 2025; French->English only) [fetched]: end offset 2.8 s and LAAL 3.8 s short-form (Seamless 1.4 s / 2.8 s); long-form LAAL 5.6 s vs 4.2 s; faster than real time on one H100 with 320 parallel streams; distilled Hibiki-M runs on an iPhone 16 Pro; speaker similarity 0.52 vs 0.43 for Seamless long-form; human MOS naturalness 3.73 vs 2.18. — [Hibiki](https://arxiv.org/html/2502.03382v1)
- 2026 follow-ups [snippet]: Hibiki-Zero (Feb 2026) removes word-aligned training data and tunes latency with reinforcement learning over five X->English pairs; FAST-CAP reports about 39-41% lower latency than Hibiki-Zero at comparable speaker similarity; NaturalFlow reduces inter-chunk pauses; a long-form evaluation found the best-translating system (Seed LiveInterpret 2.0) more than 2 s slower than Hibiki-Zero and SeamlessStreaming. — [Hibiki-Zero](https://arxiv.org/html/2602.11072); [FAST-CAP](https://arxiv.org/pdf/2609.30416); [NaturalFlow](https://arxiv.org/pdf/2606.13121); [long-form evaluation](https://arxiv.org/pdf/2606.15059)
- Streaming talking-head / lip generation [snippet, different GPUs and resolutions, not comparable]: DyStream 34 ms per frame with 60 ms audio lookahead, system latency under 100 ms; Livatar-1 141 FPS and 0.17 s end-to-end on one A10; Decoupled Self-Forcing Distillation (Sep 2026) 15.4 FPS with about 1 s first-frame latency; Live Speech Portraits (2021) used TensorRT for over 30 FPS. — [DyStream](https://arxiv.org/html/2512.24408v1); [Livatar-1](https://arxiv.org/html/2507.18649v1); [DSFD](https://arxiv.org/pdf/2609.10317); [Live Speech Portraits](https://arxiv.org/pdf/2109.10595)
- Conversational latency budgets quoted by a vendor (not an independent benchmark): 300-500 ms for captions, 700-900 ms for voice, with about 900 ms as the point where speakers start talking over each other. [snippet] — [Fora Soft](https://www.forasoft.com/blog/article/real-time-video-translation-guide)
- Offline commercial reference points: YouTube lip-sync dub previews "can take up to several days"; an Adobe community thread reports more than 30 minutes for a 2-minute translate + lip-sync job. [fetched / snippet] — [YouTube Help](https://support.google.com/youtube/answer/15569972?hl=en); [Adobe community](https://community.adobe.com/questions-404/translate-lip-sync-to-slow-more-than-30mn-for-2mn-of-a-video-111-mo-in-only-one-language-1628594)
- ElevenLabs caps self-serve at 3 concurrent dubbing jobs and states live dubbing is unavailable. [fetched] — [ElevenLabs dubbing docs](https://elevenlabs.io/docs/overview/capabilities/dubbing.md)

### Inferences
- A 24 s clip in 150-420 s is roughly 6-18x real time. Against the evidence above this is slow relative to audio-only S2ST but not out of line with commercial lip-synced dubbing, where no vendor publishes sub-minute turnaround for arbitrary footage. The gap to "feels instant" is mostly architectural, not model-bound.
- Techniques supported by the sources: (1) queue-decoupled stage parallelism so TTS for span n+1 runs while lip-sync renders span n; (2) fan spans out across GPUs (Hibiki shows large per-GPU batching headroom for audio); (3) compile/quantise the hot models (graph compilation, mixed precision, TensorRT); (4) segment at silence/semantic boundaries so work can start before the clip ends.
- Techniques that are reasonable but for which I found no published measurement: speculative ASR/translation while the user is still recording; caching speaker embeddings/voice prompts per session; progressive delivery (translated audio over original video first, then swap in lip-synced HLS segments; low-resolution preview then final). HLS already allows segment-by-segment replacement, so audio-first delivery is a natural fit, and the commercial lip-sync on/off toggle (HeyGen, Meta) shows users accept audio-only as a valid tier.
- Simultaneous S2ST models (Hibiki family, SeamlessStreaming) could supply a 2-5 s "instant audio preview", but language coverage is narrow (Hibiki: French->English; Hibiki-Zero: five X->English pairs) versus about 37 targets in the benchmark pipeline.

### Gaps
- No verified end-to-end latency for any product doing live, lip-synced translation of real camera footage.
- No published numbers found for speculative-while-recording processing, speaker-embedding caching, or audio-first/video-later delivery in dubbing systems.
- MuseTalk / LatentSync real-time or TensorRT-compiled throughput and one-step distilled lip-sync models were searched for but not found in this pass.
- Licences of the Hibiki / Hibiki-Zero released weights were not verified.
- The 3.1x paper's absolute latencies, hardware and models were not available from the abstract.

## 5. Responsible-use features and regulation

### Takeaway
By December 2026 the EU AI Act Article 50 transparency duties are in application (2 August 2026), with machine-readable marking required of providers and deepfake labelling required of deployers; systems already on the market before that date had a grace period to 2 December 2026, which has now passed. Commercial practice has converged on recorded consent before cloning, visible "AI-translated" labels, and layered provenance (C2PA metadata plus an imperceptible watermark such as SynthID or AudioSeal).

### Cited Findings
- EU Code of Practice on transparency of AI-generated content: first draft 17 Dec 2025, second draft 3 Mar 2026, final after the 10 Jun 2026 closing plenary; about 190 signatories by end of July 2026; obligations apply from 2 Aug 2026. Providers: outputs (audio, image, video, text) must be marked in a machine-readable format and be detectable as artificially generated or manipulated, with solutions effective, interoperable, robust and reliable as far as technically feasible. Deployers: deepfakes must be labelled; an optional EU icon set is provided. [fetched] — [European Commission](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content)
- The code is voluntary and not a compliance safe harbour; Commission guidelines on Article 50 scope accompany it (reported dated 20 Jul 2026). [snippet] — [Commission FAQ](https://digital-strategy.ec.europa.eu/en/faqs/code-practice-transparency-ai-generated-content); [Orrick](https://www.orrick.com/en/Insights/2026/08/EU-AI-Act-Transparency-OBLIGATIONS-for-AI-Generated-Content-Article-50)
- Digital Omnibus on AI: reported as published 24 Jul 2026 as Regulation (EU) 2026/1744 and in force 27 Jul 2026; gives generative systems already on the market before 2 Aug 2026 until 2 Dec 2026 to meet the Article 50(2) marking obligation; newer systems get no extension. One source says Article 50 itself was not amended and the transition sits in Article 111. [snippet; verify against the Official Journal] — [White & Case](https://www.whitecase.com/insight-alert/eu-ai-omnibus-enters-force-amending-ai-act); [CMS](https://cms.law/en/gbr/publication/digital-omnibus-on-ai-adjusted-timelines-and-transitional-provisions-explained); [Usercentrics](https://usercentrics.com/knowledge-hub/eu-ai-act-high-risk-delay-article-50-transparency-consent/)
- Watermarking tools [snippet, mostly vendor or blog sources]: AudioSeal (Meta) is open source under MIT with sample-level localised detection; C2PA metadata can be stripped by re-encoding or screenshots whereas SynthID is designed to survive compression, so combining both is the usual recommendation; Google signed the EU code and extended SynthID to partners, with ElevenLabs reported to adopt it for audio; the Article 50 marking duty sits with the system provider. — [dev.to guide](https://dev.to/lukeocodes/eu-ai-act-voice-watermarking-what-tts-builders-must-know-5d1i); [GCN](https://gcn.com/synthid-watermarking-google-signs-act-transparency/20021/); [Resemble](https://www.resemble.ai/resources/best-voice-watermarking-tools-in-2026)
- Consent capture: HeyGen on-camera consent statement with semantic check (see section 2); ElevenLabs Professional Voice Clones must be created and verified by the voice owner (secondary source). Hugging Face published a "voice consent gate" pattern for open cloning demos. [snippet] — [HeyGen consent docs](https://www.heygen.com/docs/avatar-consent); [Hugging Face blog](https://huggingface.co/blog/voice-consent-gate)
- Platform disclosure labels: YouTube "auto-dubbed"; Meta "Translated with Meta AI"; both keep the original track selectable. [fetched] — [YouTube Help](https://support.google.com/youtube/answer/15569972?hl=en); [Meta Newsroom](https://about.fb.com/news/2025/10/discover-reels-around-world-meta-ai-translation/)
- US states [snippet, law-firm commentary]: California AB 2602 (digital replica contract terms) effective 1 Jan 2025 and AB 1836 (deceased performers); New York laws enacted 11 Dec 2025 requiring disclosure of synthetic performers in advertising and broadening post-mortem digital-replica rules; Washington 2026 amendments adding a "forged digital likeness" cause of action (effective June 2026); Montana digital-replica contract law effective 1 Jan 2026; a December 2025 federal executive order targeting state AI rules creates pre-emption uncertainty. — [WashU AI policy resource](https://law.washu.edu/ai-policy-and-regulation-resources/intellectual-property-publicity); [Skadden](https://www.skadden.com/insights/publications/2026/01/two-newly-enacted-new-york-laws-will-regulate); [Cooley](https://www.cooley.com/news/insight/2026/2026-04-06-washington-state-expands-personality-rights-law-to-cover-ai-generated-deepfakes); [MultiState](https://www.multistate.ai/updates/vol-89-state-digital-replica-laws-post-mortem-rights)

### Inferences
- A self-hosted record-yourself pipeline is in the easiest consent position (the subject is present and is the requester), but should still capture and store an explicit recorded or ticked consent tied to the clip, restrict cloning to the person in frame, and set a retention/deletion policy for voice and face data.
- Expected baseline in late 2026: a visible "AI-translated / AI-generated" label on the output (the EU icon is available), C2PA manifest on the muxed file, and an imperceptible audio watermark (AudioSeal is the open, MIT-licensed option). Note HLS segmenting/transcoding can strip container metadata, which is the argument for the watermark layer.
- An entity that builds and operates its own pipeline is plausibly both "provider" and "deployer" under Article 50; that needs legal confirmation, not an engineering assumption.

### Gaps
- The Article 50 text, the final code text, the guidelines and the Omnibus regulation were not read directly; the 2 Dec 2026 grace date and regulation number come from law-firm summaries.
- California AI Transparency Act (SB 942) operative date, Tennessee ELVIS Act terms, and federal TAKE IT DOWN / NO FAKES status were not sourced in this pass.
- C2PA specification version and its video/HLS (fragmented MP4) support were not checked; no primary C2PA or SynthID documentation was opened.
- No robust open invisible watermark for video frames was identified.
- ElevenLabs' own consent-verification documentation was not found.

## 6. Demo / booth context

### Takeaway
I found no published guidance specifically on "record yourself, see yourself speak another language" trade-show activations; the closest example is a vendor's own account of a 2025 booth, and the event-translation category otherwise demos live captions and audio. What makes these land therefore has to be inferred.

### Cited Findings
- Akool's account of its GenAI Week 2025 booth: visitors tried real-time face swap, voice cloning and "multilingual lip-sync on the fly", pitched as speaking English on camera and "within seconds" seeing a version of yourself speaking Mandarin or Spanish. Self-reported by the vendor. [snippet] — [Akool blog](https://akool.com/blog-posts/akool-at-genai-week-2025-holograms-keynotes-and-real-time-ai-video-in-action)
- Event-translation vendors (Wordly, AI-Media, KUDO, Interprefy, Maestra Live) demo live captions/audio at booths; the common pattern is a QR code so visitors use their own phone, pick from 100+ languages and follow along. [snippet] — [Wordly at IMEX](https://www.wordly.ai/blog/wordly-live-translation-imex-america-2024); [Nerdbot guide, 4 Dec 2026](https://nerdbot.com/2026/12/04/best-live-translation-for-trade-shows-and-exhibitions-2026/)
- A CapCut article on near-live dubbing argues the variables that matter to viewers are translation accuracy, voice naturalness, lip sync, tone preservation and trust, and recommends slower modes for cleaner lip sync when not strictly live. [snippet] — [CapCut](https://www.capcut.com/create/real-time-ai-dubbing-latency-vs-quality)
- Meta and YouTube both keep the original audio one tap away, which doubles as an instant before/after comparison. [fetched] — [Meta Newsroom](https://about.fb.com/news/2025/10/discover-reels-around-world-meta-ai-translation/); [YouTube Help](https://support.google.com/youtube/answer/15569972?hl=en)

### Inferences
- For a booth, perceived wait matters more than total time: something back within seconds (translated text, then cloned-voice audio over the original video), with the lip-synced video arriving progressively, fits the evidence in section 4 better than a single 150-420 s wait.
- Likely success factors, by analogy with the cited products: own-voice recognisability, a language the visitor or a companion can verify, original/translated toggle for before/after, a QR code to take the result away on their phone, an explicit consent step, and a visible AI label on the take-away clip. Known failure modes from reviews (side angles, low light) argue for controlled framing and lighting at the recording station.

### Gaps
- No independent write-up, metrics (dwell time, completion rate) or best-practice guide for self-recording translation kiosks was found.
- No source found for a hardware-vendor booth running this specific demo.
