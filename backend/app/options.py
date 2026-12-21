from typing import Literal

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator


class SpeechReview(BaseModel):
    """Listening feedback applies to one unchanged source utterance."""
    model_config = ConfigDict(extra="forbid")
    source_start: float = Field(ge=0, allow_inf_nan=False)
    text: str = Field(min_length=1, max_length=5000)
    style: Literal["neutral", "conversational"] | None = None
    rejected_sha256: list[str] = Field(default_factory=list, max_length=20)
    preferred_sha256: str | None = None

    @field_validator("text")
    @classmethod
    def nonblank_text(cls, value):
        if not value.strip():
            raise ValueError("speech review text cannot be blank")
        return value

    @model_validator(mode="after")
    def consistent_preference(self):
        if self.preferred_sha256 and self.preferred_sha256 in self.rejected_sha256:
            raise ValueError("a speech take cannot be both preferred and rejected")
        return self

    @field_validator("rejected_sha256", "preferred_sha256")
    @classmethod
    def checksums(cls, value):
        import re
        values = value if isinstance(value, list) else [value] if value else []
        if any(not re.fullmatch(r"[0-9a-f]{64}", item) for item in values):
            raise ValueError("speech reviews require complete waveform SHA256 checksums")
        return value


def speech_review(options, text, source_start):
    matches = [r for r in (options or {}).get("speech_reviews", [])
               if abs(r["source_start"] - source_start) <= .002 and r["text"] == text]
    if len(matches) > 1:
        raise ValueError("duplicate speech review for the same source utterance")
    return matches[0] if matches else {}


class QualityEnhancements(BaseModel):
    """Independent experiment switches; accepted behavior is the default."""
    model_config = ConfigDict(extra="forbid")
    reference_selection: bool = False
    separated_reference: bool = False
    clause_timing: bool = False
    speech_control: Literal["baseline", "controlled", "continuation"] = "baseline"
    phonemes: dict[str, str] = Field(default_factory=dict, max_length=30)
    boundary_planning: bool = False
    color_mode: Literal["baseline", "stable_skin"] = "baseline"
    crop_mode: Literal["fixed", "tracked"] = "fixed"
    learned_video_checks: bool = False
    encoded_video_checks: bool = False
    final_video_checks: bool = False
    stabilize_matte: bool = False
    motion_continuity: bool = False
    retake_trials: int = Field(1, ge=0, le=3)

    @model_validator(mode='after')
    def dependent_controls(self):
        if (self.stabilize_matte or self.motion_continuity) and not self.boundary_planning:
            raise ValueError('Matte/motion continuity requires shot-aware boundary planning')
        if self.retake_trials != 1 and not self.encoded_video_checks:
            raise ValueError('Additional retakes require encoded video checks')
        if self.separated_reference and not self.reference_selection:
            raise ValueError('Separated references require scored reference selection')
        if self.phonemes and self.speech_control=='baseline':
            raise ValueError('IPA hints require controlled speech')
        return self

    @field_validator("phonemes")
    @classmethod
    def safe_phonemes(cls, value):
        if any(not k.strip() or not v.strip() or max(len(k), len(v)) > 100
               or any(c in k+v for c in "<>[]{}\n/") for k, v in value.items()):
            raise ValueError("Use bounded plain IPA mappings")
        if len({k.casefold() for k in value}) != len(value):
            raise ValueError("Phoneme keys must be unique ignoring case")
        return value


def enhancement_options(options):
    return QualityEnhancements.model_validate((options or {}).get("quality_enhancements") or {}).model_dump(exclude_defaults=True)


class JobOptions(BaseModel):
    scene_id: str | None = Field(None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    model_config = ConfigDict(extra="forbid")
    translation_profile: Literal["fast", "quality"] = "fast"
    glossary: dict[str, str] = Field(default_factory=dict, max_length=100)
    pronunciations: dict[str, str] = Field(default_factory=dict, max_length=100)
    speaker_voices: dict[str, str] = Field(default_factory=dict, max_length=20)
    voice: str | None = Field(None, max_length=100)
    diarization: bool = False
    alignment: bool = False
    background_audio: bool = False
    background_gain: float = Field(0.35, ge=0, le=1)
    rewrite_overruns: bool = False
    match_timing: bool = True
    voice_conditioning: Literal["cross_lingual", "in_context"] = "cross_lingual"
    speech_style: Literal["neutral", "conversational"] = "neutral"
    speech_reviews: list[SpeechReview] = Field(default_factory=list, max_length=100)
    windowed_lipsync: bool = False
    quality_enhancements: QualityEnhancements = Field(default_factory=QualityEnhancements)

    @model_validator(mode="after")
    def quality_experiment_profile(self):
        if self.quality_enhancements.model_dump(exclude_defaults=True) and self.translation_profile != "quality":
            raise ValueError("Quality experiments require the quality translation profile")
        return self

    @model_validator(mode="after")
    def unique_speech_reviews(self):
        for i, review in enumerate(self.speech_reviews):
            if any(review.text == previous.text and abs(review.source_start - previous.source_start) <= .002
                   for previous in self.speech_reviews[:i]):
                raise ValueError("duplicate speech review for the same source utterance")
        return self

    @field_validator("glossary", "speaker_voices", "pronunciations")
    @classmethod
    def bounded_strings(cls, mapping):
        if any(
            not key.strip() or not value.strip() or max(len(key), len(value)) > 200
            for key, value in mapping.items()
        ):
            raise ValueError("empty or excessive mapping entry")
        if len({key.casefold() for key in mapping}) != len(mapping):
            raise ValueError("mapping keys must be unique ignoring case")
        return mapping


def from_request(value):
    from .config import settings

    parsed = JobOptions.model_validate_json(value)
    defaults = {
        "alignment": settings.enable_alignment,
        "diarization": settings.enable_diarization,
        "background_audio": settings.enable_background_audio,
        "background_gain": settings.background_gain,
        "windowed_lipsync": settings.windowed_lipsync,
        "rewrite_overruns": settings.rewrite_overruns,
    }
    return JobOptions.model_validate(
        {**defaults, **parsed.model_dump(exclude_unset=True)}
    ).model_dump()


def quality_voice(backend, language, options):
    """Resolve automatic Quality requests only on the opted-in GPU host."""
    from .config import settings
    if (backend in {None, "auto"} and settings.tts_speech_qc_enabled
        and language.lower() in {"en", "es"} and options.get("translation_profile") == "quality"
        and not options.get("voice") and not options.get("speaker_voices")):
        return "moss"
    return backend
