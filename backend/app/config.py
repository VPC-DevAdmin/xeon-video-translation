from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Compute device for the in-process models (whisper, NLLB, TTS, Wav2Lip).
    #   cpu   — the original Xeon build. Default so the CPU images keep working.
    #   cuda  — one GPU; pick which with CUDA_VISIBLE_DEVICES on the container.
    #   auto  — cuda if torch can see one, else cpu.
    # The lipsync microservices have their own DEVICE env (see
    # docker-compose.gpu.yml). See docs/gpu/README.md for the GPU track.
    device: Literal["cpu", "cuda", "auto"] = "cpu"

    # Models
    whisper_model: str = "base"
    # float16 is the GPU default; int8 variants are the CPU defaults.
    whisper_compute_type: Literal["int8", "int8_float32", "float16", "float32"] = "int8"
    # CUDA only: faster-whisper's BatchedInferencePipeline decodes VAD-split
    # chunks as one batch instead of sequentially. 16 fits large-v3 fp16 in
    # a few GB; raise on 96 GB cards if transcribe shows up in profiles.
    whisper_batch_size: int = Field(16, ge=1, le=64)

    # `llm` is the GPU default: an OpenAI-compatible chat server (vLLM on the
    # XE7740). `nllb` is the self-contained seq2seq path kept for CPU hosts.
    translate_backend: Literal["nllb", "llm"] = "nllb"
    nllb_model: str = "facebook/nllb-200-distilled-600M"
    # OpenAI-compatible endpoint, e.g. http://host.docker.internal:2080/v1.
    # Empty disables every LLM feature (llm translation, rewrites, avatar).
    llm_base_url: str = ""
    llm_model: str = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    llm_api_key_file: str = ""
    llm_timeout_seconds: int = Field(120, ge=5)
    # Batch lane: translation and overrun rewrites.
    llm_max_concurrent: int = Field(2, ge=1, le=32)
    llm_max_pending: int = Field(8, ge=0, le=128)
    # Interactive lane: avatar reply streams. Separate so a couple of live
    # sessions cannot starve translation jobs into queue timeouts.
    llm_interactive_max_concurrent: int = Field(2, ge=1, le=32)
    llm_interactive_max_pending: int = Field(4, ge=0, le=128)
    llm_queue_timeout_seconds: float = Field(10, gt=0, le=120)
    llm_max_input_chars: int = Field(96000, ge=1024)
    llm_max_output_tokens: int = Field(4096, ge=160)
    llm_max_response_bytes: int = Field(262144, ge=4096)

    # Local ownership, scheduling and optional quality integrations.
    internal_api_key: str = ""
    auth_tokens_json: str = "{}"
    max_user_jobs: int = Field(8, ge=1)
    max_user_storage_mb: int = Field(10240, ge=1)
    min_free_disk_mb: int = Field(256, ge=0)
    retention_days: int = Field(0, ge=0)
    window_seconds: float = Field(8.0, ge=1, le=30)
    window_overlap_seconds: float = Field(0.4, ge=0, le=2)
    # Streaming translation (mode "stream"): render windows per speech span and
    # the pause that separates two spans; frames outside spans pass through.
    stream_window_seconds: float = Field(8.0, ge=2, le=30)
    # How far a span's last line may run into the next span (conversational overlap).
    stream_tail_overlap_seconds: float = Field(0.6, ge=0.0, le=2.0)
    stream_span_gap_seconds: float = Field(0.6, ge=0, le=5)
    stream_span_pad_seconds: float = Field(0.25, ge=0, le=2)
    windowed_lipsync: bool = False
    musetalk_frame_budget_mb: int = Field(4096, ge=64)
    latentsync_frame_budget_mb: int = Field(8192, ge=64)
    latentsync_realtime_factor: float = Field(5.0, gt=0)
    rewrite_overruns: bool = False
    tts_fit_retries: int = Field(2, ge=0, le=3)
    tts_duration_retries: int = Field(2, ge=0, le=3)
    tts_min_duration_ratio: float = Field(0.9, ge=0.7, le=1.0)
    # Slowest pace the voice may be asked to hold to fill a slot; below it the wording is lengthened.
    tts_min_syllables_per_second: float = Field(4.0, ge=2.0, le=7.0)
    tts_activity_timing_enabled: bool = False
    tts_spoken_timing_retries: int = Field(3, ge=0, le=5)
    # A line may finish this far from where the original speech stops. Was 0.5 until 30 Dec 2026:
    # a line 0.45 s short passed and left the original mouth moving in a silence. Applies to the
    # paced voice (MOSS); voices with no pace control are not held to this gate.
    tts_spoken_finish_tolerance_seconds: float = Field(.25, ge=.1, le=1.5)
    # Move each line's end to the measured end of its speech before fitting (duration_gate.extend_ends).
    tts_measured_line_ends: bool = True
    # A line that still ends early is slowed evenly, at constant pitch, by at most this fraction
    # (0.07 = 7% slower) to reach the end of the original speech. 0 turns it off.
    tts_slow_fill_max: float = Field(.07, ge=0, le=.15)
    # If that is not enough, one short opener of the language (duration_gate.CONNECTIVES) may lead the line.
    tts_fill_connectives: bool = True
    tts_pause_tolerance_seconds: float = Field(.6, ge=.1, le=2.)
    # The rendered face fades back to the original over this tail after a speaker stops.
    tbdub_settle_seconds: float = Field(.6, ge=0, le=1.5)
    # If the video ends this soon after the last speech, the rendered face stays to the
    # final frame instead of fading back just before the cut (38 frames is the limit).
    tbdub_hold_to_end_seconds: float = Field(1.5, ge=0, le=1.52)
    tbdub_fade_in_frames: int = Field(6, ge=0, le=25)
    # Consecutive render windows of one speaker cross-fade over this many frames.
    tbdub_seam_blend_frames: int = Field(8, ge=0, le=25)
    # Above the blend length: each window renders this many frames past its join, and the
    # change-over is put where the two renders' mouths agree best within them.
    tbdub_seam_search_frames: int = Field(0, ge=0, le=38)
    tbdub_continuity_gap_seconds: float = Field(3.0, ge=0, le=5)
    enable_diarization: bool = False
    # Per-speaker voices and faces (pipeline/speakers.py): runs after
    # transcription for LatentSync jobs unless the job sets speakers=one.
    speaker_analysis: bool = True
    enable_alignment: bool = False
    enable_background_audio: bool = False
    background_gain: float = Field(0.35, ge=0, le=1)
    audio_quality_url: str = "http://audio-quality:8000"
    # Voice isolator service (services/voice-isolator). When set, background audio splits the
    # source into the speaker and the room with it: the voice is cloned from the clean
    # speaker, and the room plays on under the translation at its own level.
    voice_isolator_url: str = ""
    model_revision: str | None = None

    # Limits
    max_video_duration_seconds: int = 60
    max_video_size_mb: int = 100
    max_concurrent_jobs: int = Field(1, ge=1)
    recover_jobs: bool = True
    max_pending_jobs: int = Field(32, ge=1)
    quality_translate_backend: Literal["nllb", "llm"] = "nllb"
    tts_segment_retries: int = Field(1, ge=0, le=3)
    tts_max_speed: float = Field(1.15, ge=1.0, le=1.3)
    # Ceiling when no shorter faithful translation exists: stretch this far
    # rather than fail the job. Speech is never discarded either way.
    tts_max_speed_hard: float = Field(1.3, ge=1.0, le=1.5)
    # Slots shorter than this (conversational turns) may go up to the short ceiling.
    tts_short_slot_seconds: float = Field(3.0, ge=0.0, le=10.0)
    tts_max_speed_short: float = Field(1.5, ge=1.0, le=1.8)
    # XTTS native speed for retries of a take that overran its slot.
    tts_retry_speed: float = Field(1.2, ge=1.0, le=1.5)
    # A line the timeline plan speeds up by at least this factor is re-spoken
    # by XTTS at that speed (up to `tts_native_speed_takes` takes) before any
    # waveform stretch; the stretch then only covers what is left.
    tts_native_speed_min: float = Field(1.05, ge=1.0, le=2.0)
    tts_native_speed_takes: int = Field(2, ge=0, le=4)
    # How far a line may start after its source onset when it absorbs the
    # overrun of the line before it (the lip sync follows the audio).
    tts_max_drift_seconds: float = Field(1.5, ge=0.0, le=5.0)
    # Rather than failing a long job, a span that cannot fit within the
    # ceilings may go this fast; such lines are marked last_resort in timing.
    tts_max_speed_last_resort: float = Field(1.7, ge=1.0, le=2.0)
    # Extra same-text takes when one overruns the preferred speed (XTTS
    # length variance; the shortest verified take is kept), each ~3 s on the box.
    tts_overrun_retries: int = Field(4, ge=0, le=8)
    # Pauses inside a synthesized segment are capped at this (0 disables).
    tts_max_pause_seconds: float = Field(0.35, ge=0.0, le=2.0)
    tts_timing_tolerance: float = Field(0.15, ge=0.0, le=1.0)

    # Paths (resolved to absolute on init)
    model_cache_dir: Path = Path("./models")
    job_artifacts_dir: Path = Path("./jobs")

    # Server
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:3030,http://localhost:3000"

    # Lipsync
    # Backends:
    #   none        — skip lipsync; mux dubs the new audio over the original video
    #   wav2lip     — Wav2Lip (2020); ~30-60s for a 3s clip on a 16-core Xeon
    #   musetalk    — microservice; minutes per clip on CPU (see docs/lipsync.md)
    #   latentsync  — microservice; hours per clip on CPU (see docs/lipsync.md)
    lipsync_backend: Literal["none", "wav2lip", "musetalk", "latentsync", "tbdub"] = "none"
    # GitHub release mirror of the Wav2Lip checkpoint (CC-BY-NC 4.0 weights).
    # Release assets are immutable, so this URL is stable. If it ever 404s,
    # see docs/lipsync.md for alternate HuggingFace mirrors.
    wav2lip_checkpoint_url: str = (
        "https://github.com/justinjohn0306/Wav2Lip/releases/download/models/wav2lip_gan.pth"
    )
    # MuseTalk lipsync microservice. Must be reachable from inside the backend
    # container — the docker-compose service name is the default.
    musetalk_service_url: str = "http://lipsync-musetalk:8000"
    # How long to wait for MuseTalk to finish a single request. Generous:
    # CPU inference for a 30s clip can run into tens of minutes.
    musetalk_timeout_seconds: int = 1800
    # LatentSync lipsync microservice. PR-LS-1a ships the scaffold only:
    # the service returns 501 until PR-LS-1c lands. The timeout is sized
    # for the eventual inference path — LatentSync on CPU is a batch
    # workflow (~10 min per second of source video), not a live one.
    tbdub_service_url: str = "http://lipsync-tbdub:8000"
    # Comma-separated identical replicas. Empty retains the single service.
    tbdub_service_urls: str = ""
    tbdub_max_parallel_windows: int = Field(3, ge=1, le=8)
    tbdub_timeout_seconds: int = Field(1800, ge=60)
    # A window with several discontinuity flags is rendered once more with another
    # seed and the less-flagged render kept. 0 renders every window exactly once.
    tbdub_automatic_retakes: int = Field(1, ge=0, le=1)
    # Shorten a span's windows, down to the floor, until it uses every renderer at
    # once. Only sensible with no retakes, which otherwise need the spare renderers.
    stream_window_fit_renderers: bool = False
    # Choose between pasting the whole crop and pasting mouth-and-jaw with restoration
    # once per span rather than per window, so the look does not switch at a join.
    # Move the joins between a span's render windows into pauses in the new speech,
    # where the two renders' mouths are both at rest.
    stream_join_at_pauses: bool = False
    # How far before a join in a pause a window may start, to take in the speech before it.
    stream_join_lead_frames: int = Field(20, ge=0, le=60)
    tbdub_span_paste_mode: bool = False
    # Render each later window's first frames as a file of their own, blend the join
    # into those and stream-copy the rest, instead of re-encoding the whole window.
    tbdub_split_seam: bool = False
    stream_window_floor_seconds: float = Field(3.0, ge=2, le=30)
    tbdub_realtime_factor: float = Field(4.0, gt=0)
    tbdub_render_revision: str = "tbdub-student-gpu-v3"
    # student: fast 2-step model. teacher: the full model, truer lips and teeth, several times slower.
    tbdub_variant: Literal["student", "teacher"] = "student"
    tbdub_teacher_steps: int = Field(16, ge=1, le=60)

    @property
    def tbdub_revision(self) -> str:
        """Identifies rendered pieces in caches and reports; differs per model variant."""
        if self.tbdub_variant == "student":
            return self.tbdub_render_revision
        return f"tbdub-teacher{self.tbdub_teacher_steps}-gpu-v3"
    latentsync_service_url: str = "http://lipsync-latentsync:8000"
    # Optional independent fast renderer. Empty shares the batch service.
    latentsync_fast_service_url: str = ""
    # LatentSync is a batch job. At fp32 defaults (PR #67) a 30-second
    # clip already takes ~5 hours, so any fixed ceiling becomes a landmine
    # that kills legitimate runs. Default to None = no client-side
    # ceiling; let the service finish or crash on its own (we still have
    # per-stage progress reporting via the shared JSON file). Override
    # with a positive int only if you want urlopen to bail after N seconds.
    latentsync_timeout_seconds: int | None = None
    # Watermark text drawn on the output video. Respect responsible-use guidance.
    watermark_text: str = "AI-translated"

    # TTS
    # Backends:
    #   xtts    — Coqui XTTS-v2 (default). 16 languages, CPML-licensed weights.
    #   f5tts   — F5-TTS. Strong on EN/ZH; other languages supported via
    #             community fine-tunes (see docs/models.md for the honest
    #             language support matrix — experimental outside EN/ZH).
    tts_backend: Literal["xtts", "f5tts", "cosyvoice3", "moss"] = "xtts"
    tts_cosyvoice_url: str = "http://tts-cosyvoice:8000"
    tts_cosyvoice_timeout_seconds: int = Field(600, ge=30)
    tts_cosyvoice_revision: str = "29e01c4e8d000f4bcd70751be16fa94bf3d85a18"
    tts_moss_url: str = "http://tts-moss:8000"
    # maya2-native speaks these languages on the quality voice path (see pipeline/tts_maya.py).
    # Empty sends nothing there. Hindi can be listed too; unlisted, it stays with the MOSS voice.
    tts_maya_languages: str = ""
    tts_maya_url: str = "http://tts-maya:8000"
    tts_maya_timeout_seconds: int = Field(300, ge=30)
    tts_maya_revision: str = "87a83efdd6551e038246b6b37836a6264713eec3"
    # Two-GPU systems: the service that trades the second MOSS replica for the maya2 voice
    # when a job needs it (see pipeline/voice_swap.py). Empty: every voice stays loaded.
    tts_voice_swap_url: str = ""
    tts_voice_swap_timeout_seconds: int = Field(300, ge=30)
    # How long after the last maya2 job the MOSS replica is put back.
    tts_voice_swap_idle_seconds: float = Field(20.0, ge=0)
    # Comma-separated identical replicas. Empty retains the single service.
    # A line's initial takes are generated at once, one per replica.
    tts_moss_urls: str = ""
    # Above zero: renderer and voice replicas are divided into sets of this many, one set
    # per job, and as many jobs run at once as there are sets (see gpu_sets.py).
    stream_gpu_set_size: int = Field(0, ge=0, le=8)
    # Make a line's takes in one pass on one replica, and start its extra attempts
    # before they are known to be needed. Takes made together are different draws
    # from the same seeds made singly (the model rounds differently at a batch).
    tts_moss_batch_takes: bool = False
    # Lines of one span spoken at once. 0: one per voice replica. 1: one after another.
    tts_parallel_lines: int = Field(0, ge=0, le=16)
    # Opt in only on hosts with the separately deployed CUDA verifier.
    tts_speech_qc_enabled: bool = False
    tts_automatic_quality_enabled: bool = False
    tts_speech_qc_url: str = "http://speech-qc:8000"
    tts_speech_qc_timeout_seconds: int = Field(180, ge=10)
    tts_quality_candidates: int = Field(3, ge=2, le=5)
    tts_candidate_retry_budget: int = Field(3, ge=0, le=6)
    # When no take is heard exactly as scripted, accept the closest one at or above this
    # similarity (flagged for review) instead of failing the job. 1.0 disables it.
    tts_near_match_ratio: float = Field(0.9, ge=0.5, le=1.0)
    # The same, for the Indian languages only Whisper hears (speech_candidates.ROMANIZED_LANGUAGES).
    tts_near_match_ratio_single: float = Field(0.85, ge=0.5, le=1.0)
    # Extra attempts for a line spoken by the maya2 voice (in place of tts_candidate_retry_budget).
    tts_maya_retry_budget: int = Field(9, ge=0, le=20)
    # A maya2 line stops looking for a take once this many have been heard and one is
    # complete, without waiting for one that also matches the speaker's timing. 0: wait.
    tts_maya_settle_takes: int = Field(0, ge=0, le=20)
    # Languages (of tts_maya_languages) spoken with the model's own pronunciation instead of
    # the accent of the speaker's reference clip: a short sentence of the language, made from
    # the speaker's voice print alone, leads every prompt in place of the clip (see
    # pipeline/tts_maya.py). Only languages with a priming sentence there. Empty: off.
    tts_maya_native_accent_languages: str = ""
    # The service that gives those takes the speaker's voice back (services/voice-convert).
    # Without it they keep the weaker likeness of the voice print.
    voice_convert_url: str = ""
    voice_convert_timeout_seconds: int = Field(120, ge=10)
    # A maya2 line keeps, of its complete takes, only those heard within this much of the
    # clearest one before the usual timing score picks among them. 0: the score alone picks.
    tts_maya_clarity_margin: float = Field(0.0, ge=0.0, le=0.2)
    # True: a delivered line outside the timing or screening tolerances fails the job.
    # False (default): the job completes and delivery_review.json records the lines to review.
    delivery_gate_strict: bool = False
    tts_moss_timeout_seconds: int = Field(600, ge=30)
    tts_moss_revision: str = "cdd3b911b1585e3f2dbc7775ef10f9926f58850a"
    # F5-TTS checkpoint to use. The default multilingual base supports EN/ZH
    # out of the box; community fine-tunes for other languages can be pointed
    # at here once we pre-download them in scripts/download_models.sh.
    # f5-tts >= 1.1 renamed the config from "F5-TTS_v1" to "F5TTS_v1_Base"
    # (see f5_tts/configs/). The name must match a yaml in that directory.
    f5tts_model: str = "F5TTS_v1_Base"

    # Pre-stabilization (Stage 1.5). Optional pass that runs ffmpeg's
    # vidstab (or deshake fallback) on the source video before the rest
    # of the pipeline sees it. Primary benefit: the lipsync stage gets
    # a stable source, so landmark detection → affine warp → face
    # compositing all carry less per-frame jitter. Best for clips with
    # handheld shake but a mostly-stationary subject; tradeoff is
    # some smoothing of intentional motion (head turns) and brief
    # warping artifacts on very fast movement. Default off — most
    # source videos are fine without it, and it adds ~2× source
    # duration to wall-clock time.
    enable_video_stabilization: bool = False
    # vidstab smoothing window (value*2+1 frames of centered moving
    # average on detected motion vectors). 10 is a balanced default —
    # eliminates handheld jitter without noticeable lag on head turns.
    # 20+ gives a "locked-off tripod" feel at the cost of visible lag
    # on real subject motion. 5 or lower is barely smoother than raw.
    stabilize_smoothing: int = 10
    # vidstab detection sensitivity (1-10). Higher = more aggressive
    # motion search, catches more shake but also more false positives
    # that can register as shake where none exists. 5 is the upstream
    # default and works well for typical phone-held footage.
    stabilize_shakiness: int = 5

    # Post-stabilization — stabilize the lipsync output (lipsynced.mp4)
    # before mux. Catches any jitter introduced by the lipsync pipeline
    # itself (affine residual, VAE precision, etc.) that pre-stab can't
    # address because pre-stab runs before the pipeline. Independent of
    # enable_video_stabilization; the two can stack or be used alone.
    enable_output_stabilization: bool = False

    # Final-mux video encoder. libx264 is the portable default. h264_nvenc
    # offloads the watermark/pad re-encode to the GPU's hardware encoder
    # (the mux took ~10 s of CPU for a 30 s clip on the XE7740); it needs
    # the container to have the `video` driver capability, which the GPU
    # compose overlay sets. GPU encode failures are reported without software fallback.
    video_encoder: Literal["libx264", "h264_nvenc"] = "libx264"

    # Load whisper, NLLB and the default TTS backend at startup instead of
    # on the first job. Costs ~60 s of startup on the GPU box and ~40 GB of
    # VRAM held idle; saves the same minute on the first request, which
    # matters for a demo and for honest per-stage timings. Off on CPU.
    warmup_models: bool = False

    # Feature flags
    enable_watermark: bool = True
    enable_c2pa: bool = False

    @property
    def resolved_device(self) -> str:
        """`device` with `auto` resolved against the torch runtime."""
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
        self.job_artifacts_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.model_cache_dir = settings.model_cache_dir.resolve()
settings.job_artifacts_dir = settings.job_artifacts_dir.resolve()
settings.ensure_dirs()
