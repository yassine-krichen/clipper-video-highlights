"""run configuration: pydantic-settings model loadable from yaml + env vars
(spec section 2.1) and scoring weights (spec section 8).

config validation fails loudly and immediately at construction time, per the
"validate config at startup" rule -- never a runtime surprise mid-run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from clipper.render.options import RenderOptions

ContentType = Literal["podcast", "interview", "lecture", "stream", "auto"]
Platform = Literal["shorts", "tiktok", "reels", "generic"]
Transcriber = Literal["groq", "faster_whisper"]
Embedder = Literal["local", "api"]
Reframe = Literal["none", "center", "face"]

_WEIGHT_SUM_TOLERANCE = 1e-6
_DEFAULT_MAX_SOURCE_DURATION_MS = 4 * 60 * 60 * 1000  # 4h (spec section 4.1)


class ScoringWeights(BaseModel):
    """weights for the base score formula (spec section 8). must sum to 1.0."""

    hook: float = 0.22
    value: float = 0.16
    emotion: float = 0.10
    curiosity: float = 0.12
    novelty: float = 0.10
    completeness: float = 0.18
    payoff: float = 0.12

    @model_validator(mode="after")
    def _validate_sum_to_one(self) -> ScoringWeights:
        total = (
            self.hook
            + self.value
            + self.emotion
            + self.curiosity
            + self.novelty
            + self.completeness
            + self.payoff
        )
        if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"scoring weights must sum to 1.0, got {total}")
        return self


DEFAULT_SCORING_WEIGHTS = ScoringWeights()


class RankingWeights(BaseModel):
    """weights of the composite 0-100 ranking score shown by `clipper rank` and
    report.html (clipper/ui/ranking.py). presentation only: selection still
    uses the spec section 8 score. must sum to 1.0."""

    judge: float = 0.60  # the spec section 8 score itself
    standalone: float = 0.15  # 100 at standalone_level 0, 0 at level 3
    boundaries: float = 0.15  # starts and ends on a sentence edge
    length_fit: float = 0.10  # inside the platform's recommended length

    @model_validator(mode="after")
    def _validate_sum_to_one(self) -> RankingWeights:
        total = self.judge + self.standalone + self.boundaries + self.length_fit
        if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"ranking weights must sum to 1.0, got {total}")
        return self


# per-content-type partial overrides, merged onto DEFAULT_SCORING_WEIGHTS
# (spec section 8: "lecture raises value and completeness, stream raises
# emotion and lowers completeness"). exact figures are not given by the spec;
# chosen to satisfy the direction while keeping the merged weights summing to
# 1.0 -- see DECISIONS.md for the reasoning.
CONTENT_TYPE_WEIGHT_OVERRIDES: dict[str, dict[str, float]] = {
    "lecture": {
        "value": 0.20,
        "completeness": 0.22,
        "emotion": 0.06,
        "curiosity": 0.08,
    },
    "stream": {
        "emotion": 0.16,
        "completeness": 0.12,
    },
}


class Config(BaseSettings):
    """resolved run configuration (spec section 2.1). loadable from a yaml
    file via `Config.from_yaml`, and from env vars via pydantic-settings'
    default behavior (prefix `CLIPPER_`)."""

    model_config = SettingsConfigDict(env_prefix="CLIPPER_")

    clip_count: int = 5
    min_duration_ms: int = 25000
    max_duration_ms: int = 90000
    # max source video duration for the probe stage (spec section 4.1:
    # "reject if duration > 4h (configurable)"). distinct from
    # min/max_duration_ms above, which bound individual clip length. the
    # spec only calls the upper bound configurable -- the 60s minimum is a
    # fixed constant, see clipper/stages/probe.py.
    max_source_duration_ms: int = _DEFAULT_MAX_SOURCE_DURATION_MS
    content_type: ContentType = "podcast"
    language: str = "auto"
    keywords: list[str] = []
    editorial_instructions: str = ""
    platform: Platform = "shorts"
    allow_multi_segment: bool = False
    transcriber: Transcriber = "groq"
    llm_generator: str = "gemini-flash"
    llm_judge: str = "gemini-flash"
    embedder: Embedder = "local"
    render: bool = False
    captions: bool = False
    reframe: Reframe = "none"
    scoring_weights: ScoringWeights = DEFAULT_SCORING_WEIGHTS
    # prefilter stage's cap on how many candidates advance to the (costly)
    # judge stage (spec section 4.6: "keep top judge_cap (default 40)").
    # `llm_pass` candidates are always kept regardless of this cap -- see
    # `clipper/stages/prefilter.py`.
    judge_cap: int = 40
    ranking_weights: RankingWeights = RankingWeights()
    # render stage settings (clipper/render/options.py); cli flags override them.
    render_options: RenderOptions = RenderOptions()

    @field_validator("max_duration_ms")
    @classmethod
    def _validate_duration_bounds(cls, max_duration_ms: int, info: ValidationInfo) -> int:
        min_duration_ms = info.data.get("min_duration_ms")
        if min_duration_ms is not None and min_duration_ms >= max_duration_ms:
            raise ValueError(
                f"min_duration_ms ({min_duration_ms}) must be less than "
                f"max_duration_ms ({max_duration_ms})"
            )
        return max_duration_ms

    @field_validator("max_source_duration_ms")
    @classmethod
    def _validate_max_source_duration_floor(cls, max_source_duration_ms: int) -> int:
        # the probe stage's 60s minimum (`clipper/stages/probe.py`'s
        # `_MIN_SOURCE_DURATION_MS`) is a fixed floor, not configurable -- a
        # max below it would make every source unconditionally rejected.
        if max_source_duration_ms < 60_000:
            raise ValueError(
                f"max_source_duration_ms ({max_source_duration_ms}) must be at least "
                "60000ms (the fixed minimum source duration)"
            )
        return max_source_duration_ms

    @field_validator("judge_cap")
    @classmethod
    def _validate_judge_cap_positive(cls, judge_cap: int) -> int:
        # a judge_cap of 0 or negative is a degenerate/likely-misconfigured
        # case: `llm_pass` candidates are always kept regardless (spec's
        # override rule), but keeping zero non-llm_pass candidates is
        # almost certainly not intended, and a negative value would
        # silently hit Python's negative-slice semantics in
        # `ranked[:judge_cap]` (prefilter.py) instead of failing loud.
        if judge_cap < 1:
            raise ValueError(f"judge_cap ({judge_cap}) must be at least 1")
        return judge_cap

    @model_validator(mode="after")
    def _validate_resolved_scoring_weights(self) -> Config:
        # forces the content_type override merge (if any) to happen now, so a
        # bad weights override is caught at config-load time, not later
        # mid-pipeline when resolved_scoring_weights() first gets called.
        self.resolved_scoring_weights()
        return self

    @classmethod
    def from_yaml(cls, path: Path | None) -> Config:
        """load config from a yaml file, merging onto defaults. a missing
        file, a missing path, or missing keys within the file all just fall
        back to defaults -- only present keys override."""
        if path is None or not path.exists():
            return cls()

        raw = yaml.safe_load(path.read_text()) or {}
        return cls(**raw)

    def resolved_scoring_weights(self) -> ScoringWeights:
        """the configured scoring weights with the content_type override
        applied on top, if one exists for this content_type."""
        override = CONTENT_TYPE_WEIGHT_OVERRIDES.get(self.content_type)
        if override is None:
            return self.scoring_weights

        merged = self.scoring_weights.model_dump()
        merged.update(override)
        return ScoringWeights(**merged)
