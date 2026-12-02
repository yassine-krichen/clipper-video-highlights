"""render options and style presets (spec 4.12, extended: see DECISIONS.md
2026-11-15 render/ui entry).

every transformation element is a separate field so it can be switched on or
off by a cli flag or by `render_options:` in a config yaml. a preset only
fills in the fields the caller did not set explicitly.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Style = Literal["clean", "punchy", "none"]
# top: the picture in the upper part, the rest left plain for a facecam or reaction added later
ReframeMode = Literal["blur", "crop", "top"]
ProfanityMode = Literal["off", "mask", "bleep"]

STYLES: tuple[str, ...] = ("clean", "punchy", "none")


class RenderOptions(BaseModel):
    """what the render stage does to each clip. `None` on a field means
    "use the preset's value"; `resolve_options` fills them in."""

    style: Style = "clean"
    reframe: ReframeMode | None = None
    captions: bool | None = None
    hook_card: bool | None = None
    sfx: bool | None = None
    zoom: bool | None = None
    transitions: bool | None = None
    profanity: ProfanityMode | None = None
    caption_max_words: int | None = Field(default=None, ge=1, le=6)
    # optional background music the user supplies; never bundled.
    music_path: str | None = None
    music_db: float = -24.0
    target_lufs: float = -14.0
    true_peak_db: float = -1.5
    hook_ms: int = 1600


class ResolvedRenderOptions(BaseModel):
    """`RenderOptions` with every preset-driven field decided."""

    style: Style
    reframe: ReframeMode
    captions: bool
    hook_card: bool
    sfx: bool
    zoom: bool
    transitions: bool
    profanity: ProfanityMode
    caption_max_words: int
    caption_uppercase: bool
    caption_font: str
    caption_size: int
    hook_uppercase: bool
    emphasis_every_ms: int  # at most one emphasis (zoom push / pop) per this much time
    zoom_strength: float  # extra scale at the top of a push, e.g. 0.05 = 5%
    slow_push: float  # total scale drift across the whole clip
    sfx_pops: bool
    music_path: str | None
    music_db: float
    target_lufs: float
    true_peak_db: float
    hook_ms: int


_PRESETS: dict[str, dict[str, object]] = {
    # minimal: readable captions, a hook line, one soft whoosh, a barely
    # visible slow push. nothing that reads as "edited by a template".
    "clean": {
        "reframe": "blur",
        "captions": True,
        "hook_card": True,
        "sfx": True,
        "zoom": True,
        "transitions": True,
        "profanity": "off",
        "caption_max_words": 3,
        "caption_uppercase": False,
        "caption_font": "Segoe UI",
        "caption_size": 74,
        "hook_uppercase": False,
        "emphasis_every_ms": 12_000,
        "zoom_strength": 0.035,
        "slow_push": 0.03,
        "sfx_pops": False,
    },
    "punchy": {
        "reframe": "blur",
        "captions": True,
        "hook_card": True,
        "sfx": True,
        "zoom": True,
        "transitions": True,
        "profanity": "off",
        "caption_max_words": 3,
        "caption_uppercase": True,
        "caption_font": "Segoe UI Black",
        "caption_size": 80,
        "hook_uppercase": True,
        "emphasis_every_ms": 6_000,
        "zoom_strength": 0.06,
        "slow_push": 0.04,
        "sfx_pops": True,
    },
    # cut only: same vertical frame, no text, no sfx, no zoom. loudness is
    # still normalized so the file is publishable as is.
    "none": {
        "reframe": "blur",
        "captions": False,
        "hook_card": False,
        "sfx": False,
        "zoom": False,
        "transitions": False,
        "profanity": "off",
        "caption_max_words": 3,
        "caption_uppercase": False,
        "caption_font": "Segoe UI",
        "caption_size": 74,
        "hook_uppercase": False,
        "emphasis_every_ms": 12_000,
        "zoom_strength": 0.0,
        "slow_push": 0.0,
        "sfx_pops": False,
    },
}


def resolve_options(options: RenderOptions) -> ResolvedRenderOptions:
    """fill every unset field from the chosen style preset."""
    preset = dict(_PRESETS[options.style])
    for key in (
        "reframe",
        "captions",
        "hook_card",
        "sfx",
        "zoom",
        "transitions",
        "profanity",
        "caption_max_words",
    ):
        value = getattr(options, key)
        if value is not None:
            preset[key] = value
    return ResolvedRenderOptions(
        style=options.style,
        music_path=options.music_path,
        music_db=options.music_db,
        target_lufs=options.target_lufs,
        true_peak_db=options.true_peak_db,
        hook_ms=options.hook_ms,
        **preset,
    )
