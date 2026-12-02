"""recommended and default values for every option `clipper go` exposes,
each with a one-line reason, plus a rough cost/time estimate. pure functions
of the source duration (and, when a run exists, its ranked pool size)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

STAGES: tuple[str, ...] = ("discover", "pick", "render", "publish")
# a first run ends with vertical clips to watch; `pick` (report only) stays one flag away
DEFAULT_UNTIL = "render"
PLATFORMS: tuple[str, ...] = ("youtube-shorts", "tiktok", "instagram")
PRIVACIES: tuple[str, ...] = ("private", "unlisted", "public")

# the llm client's flat placeholder price (clipper/llm/client.py); the proxy
# may well be free. kept identical so the estimate matches `clipper cost`.
_USD_PER_1K_TOKENS = 0.0005
_TRANSCRIBE_USD_PER_HOUR = 0.04
_JUDGE_CONCURRENCY = 8


def recommended_length_ms(platform: str) -> tuple[int, int]:
    """shorts / tiktok / reels: 25-60 s. under 25 s rarely holds a complete
    thought; past 60 s completion rate drops and youtube only treats up to
    3 min as a short. generic keeps the spec's 90 s ceiling."""
    return (25_000, 90_000) if platform == "generic" else (25_000, 60_000)


def recommended_clip_count(source_ms: int, strong_in_pool: int | None = None) -> tuple[int, str]:
    """about one clip per 6 minutes of source, 3-8; short sources get fewer.
    once a run exists, never recommend more clips than the pool has strong ones."""
    minutes = source_ms / 60_000
    if minutes < 10:
        count = max(1, min(3, int(minutes // 2) or 1))
        reason = f"{minutes:.0f} min source: short, so at most 3 clips"
    else:
        count = max(3, min(8, round(minutes / 6)))
        reason = f"{minutes:.0f} min source: about one clip per 6 min, between 3 and 8"
    if strong_in_pool is not None:
        if strong_in_pool < count:
            reason += f"; capped at {max(1, strong_in_pool)}, the clips scoring 55+ in this run"
        count = max(1, min(count, strong_in_pool))
    return count, reason


@dataclass(frozen=True)
class OptionRow:
    name: str
    flag: str
    default: str
    recommended: str
    reason: str


def option_rows(
    source_ms: int,
    profiles: list[str],
    strong_in_pool: int | None = None,
    platform: str = "shorts",
) -> list[OptionRow]:
    count, count_reason = recommended_clip_count(source_ms, strong_in_pool)
    low, high = recommended_length_ms(platform)
    return [
        OptionRow(
            "content profile",
            "--profile",
            "podcast",
            "podcast" if "podcast" in profiles else (profiles[0] if profiles else "podcast"),
            f"steers the judge; pick the closest show type ({', '.join(profiles) or 'podcast'})",
        ),
        OptionRow(
            "run until",
            "--until",
            DEFAULT_UNTIL,
            DEFAULT_UNTIL,
            "renders the top clips so you can watch them; pick = ranked report only, "
            "then render the ones you tick",
        ),
        OptionRow("number of clips", "--clips", "5", str(count), count_reason),
        OptionRow(
            "min clip length (s)",
            "--min-len",
            "25",
            str(low // 1000),
            "under 25 s rarely holds a complete thought",
        ),
        OptionRow(
            "max clip length (s)",
            "--max-len",
            "90",
            str(high // 1000),
            "shorts past 60 s lose completion rate; discovery default allows 90",
        ),
        OptionRow(
            "style",
            "--style",
            "clean",
            "clean",
            "clean = readable captions + hook line + subtle motion; punchy = bolder, more sfx; "
            "none = plain cut",
        ),
        OptionRow(
            "captions", "--captions/--no-captions", "on", "on", "most short-form views start muted"
        ),
        OptionRow(
            "caption language",
            "--language",
            "auto",
            "auto",
            "captions use the transcript, so they follow whatever was spoken",
        ),
        OptionRow(
            "sound effects",
            "--sfx/--no-sfx",
            "on",
            "on",
            "one soft whoosh on the hook (more with punchy), always under the voice",
        ),
        OptionRow(
            "platforms",
            "--platforms",
            "youtube-shorts",
            "youtube-shorts",
            "the only platform the repurposer can really upload to today",
        ),
        OptionRow(
            "privacy",
            "--privacy",
            "private",
            "private",
            "check the upload in studio before making it public",
        ),
        OptionRow(
            "publish mode",
            "--live",
            "dry run",
            "dry run",
            "a live upload needs --live AND --yes, and youtube consent done once",
        ),
    ]


def estimate(
    source_ms: int, judge_cap: int, clips: int, clip_len_ms: int, until: str
) -> dict[str, str]:
    """rough cost and wall time, before anything runs. llm cost uses the
    client's placeholder price; wall time assumes the remote transcriber."""
    minutes = source_ms / 60_000
    judge_calls = min(judge_cap, int(12 + minutes * 3))
    generator_tokens = minutes * 220 + 2_000
    judge_tokens = judge_calls * 2_800
    llm_usd = (generator_tokens + judge_tokens) / 1000 * _USD_PER_1K_TOKENS
    transcribe_usd = minutes / 60 * _TRANSCRIBE_USD_PER_HOUR
    discover_s = 30 + minutes * 2 + math.ceil(judge_calls / _JUDGE_CONCURRENCY) * 8 + 25
    render_s = clips * (clip_len_ms / 1000 * 1.5 + 15) if until in ("render", "publish") else 0
    total_s = discover_s + render_s
    return {
        "judge_calls": str(judge_calls),
        "llm_cost": f"about ${llm_usd + transcribe_usd:.3f} (placeholder rate; the proxy may be free)",
        "discover_time": _duration(discover_s),
        "render_time": _duration(render_s) if render_s else "-",
        "total_time": _duration(total_s),
    }


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 90:
        return f"~{seconds}s"
    return f"~{round(seconds / 60)} min"


def list_profiles(configs_dir: Path = Path("configs")) -> list[str]:
    if not configs_dir.is_dir():
        return []
    return sorted(p.stem for p in configs_dir.glob("*.yaml"))


def render_option_table(rows: list[OptionRow]) -> str:
    lines = [f"{'option':<20} {'flag':<26} {'default':<15} {'recommended':<15} why"]
    for r in rows:
        lines.append(f"{r.name:<20} {r.flag:<26} {r.default:<15} {r.recommended:<15} {r.reason}")
    return "\n".join(lines)
