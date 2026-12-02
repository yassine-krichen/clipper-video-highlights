"""`clipper go`: one guided command from a video (or url, or existing run)
to ranked picks, rendered clips, or a prepared publish.

every question has a flag; with --no-input (or no terminal) unanswered
options take the recommended value, so the same command works in scripts.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml
from rich.console import Console
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from clipper.config import Config
from clipper.media.probe import probe_media
from clipper.pipeline import run_pipeline
from clipper.render.options import STYLES, RenderOptions
from clipper.render.publish import execute, format_command, plan_publish
from clipper.render.run import render_run, resolve_source
from clipper.ui.ranking import rank_run, render_rank_table, write_ranked
from clipper.ui.recommend import (
    PLATFORMS,
    PRIVACIES,
    STAGES,
    estimate,
    list_profiles,
    option_rows,
    recommended_clip_count,
    recommended_length_ms,
    render_option_table,
)
from clipper.ui.report_html import write_report
from clipper.util.timing import new_run_id

console = Console()
_URL = re.compile(r"^https?://", re.IGNORECASE)
_STRONG_COMPOSITE = 55.0


@dataclass
class GoChoices:
    """what the user asked for; None = not given on the command line."""

    until: str | None = None
    profile: str | None = None
    clips: int | None = None
    min_len_s: int | None = None
    max_len_s: int | None = None
    style: str | None = None
    captions: bool | None = None
    language: str | None = None
    sfx: bool | None = None
    platforms: list[str] | None = None
    privacy: str | None = None
    live: bool = False
    yes: bool = False
    out: Path | None = None


def download(url: str, media_dir: Path = Path("media")) -> Path:
    if shutil.which("yt-dlp") is None:
        raise RuntimeError("yt-dlp is not on PATH; download the video yourself and pass the file")
    media_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            "yt-dlp",
            "-f",
            "bv*[height<=1080]+ba/b[height<=1080]/b",
            "--merge-output-format",
            "mp4",
            "-o",
            str(media_dir / "%(id)s.%(ext)s"),
            "--no-playlist",
            "--print",
            "after_move:filepath",
            "--",
            url,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {result.stderr.strip().splitlines()[-1:]}")
    return Path(result.stdout.strip().splitlines()[-1])


def source_duration_ms(path: Path) -> int:
    return round(float(probe_media(path)["format"]["duration"]) * 1000)


def _profile_config(profile: str) -> dict:
    path = Path("configs") / f"{profile}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"profile {profile!r} not found ({path}); have: {list_profiles()}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _ask(interactive: bool, given, label: str, recommended, kind: str = "str", choices=None):
    if given is not None:
        return given
    if not interactive:
        return recommended
    if kind == "int":
        return IntPrompt.ask(label, default=recommended)
    if kind == "bool":
        return Confirm.ask(label, default=recommended)
    return Prompt.ask(label, default=str(recommended), choices=choices)


def _summary_table(rows: list[tuple[str, str]]) -> Table:
    table = Table(show_header=False, box=None, padding=(0, 2))
    for key, value in rows:
        table.add_row(f"[bold]{key}[/]", value)
    return table


def go(source_arg: str, choices: GoChoices, interactive: bool) -> int:
    existing_run = None
    path = Path(source_arg)
    if path.is_dir() and (path / "selected.json").exists():
        existing_run = path
        video = resolve_source(path)
    elif _URL.match(source_arg):
        console.print(f"downloading {source_arg} with yt-dlp ...")
        video = download(source_arg)
    elif path.is_file():
        video = path
    else:
        console.print(f"[red]not a video file, url, or run directory: {source_arg}[/]")
        return 1

    duration = source_duration_ms(video)
    profiles = list_profiles()
    strong = None
    if existing_run:
        strong = sum(1 for c in rank_run(existing_run).clips if c.composite >= _STRONG_COMPOSITE)
    console.print(
        f"\n[bold]{video.name}[/]  {duration / 60000:.1f} min"
        + (f"  (reusing run {existing_run})" if existing_run else "")
    )
    rows = option_rows(duration, profiles, strong)
    table = Table(title="options (enter keeps the recommended value)", title_justify="left")
    for col in ("option", "flag", "default", "recommended", "why"):
        table.add_column(col, overflow="fold")
    for r in rows:
        table.add_row(r.name, r.flag, r.default, f"[bold]{r.recommended}[/]", r.reason)
    console.print(table)

    rec = {r.name: r.recommended for r in rows}
    until = _ask(
        interactive,
        choices.until,
        "run until (discover = find clips, pick = ranked list "
        "+ report, render = make the videos, publish = prepare upload)",
        rec["run until"],
        choices=list(STAGES),
    )
    profile = rec["content profile"]
    if not existing_run:
        profile = _ask(
            interactive, choices.profile, "content profile", profile, choices=profiles or None
        )
    clips = _ask(interactive, choices.clips, "number of clips", int(rec["number of clips"]), "int")
    low, high = recommended_length_ms("shorts")
    min_len = max_len = None
    if not existing_run:
        min_len = _ask(interactive, choices.min_len_s, "min clip length (s)", low // 1000, "int")
        max_len = _ask(interactive, choices.max_len_s, "max clip length (s)", high // 1000, "int")
        if not 5 <= min_len < max_len <= 180:
            console.print("[red]clip lengths must satisfy 5 <= min < max <= 180 seconds[/]")
            return 1
    style = captions = sfx = None
    if until in ("render", "publish"):
        style = _ask(interactive, choices.style, "style", "clean", choices=list(STYLES))
        if style != "none":
            captions = _ask(interactive, choices.captions, "burn in captions?", True, "bool")
            sfx = _ask(interactive, choices.sfx, "sound effects?", True, "bool")
    language = choices.language or "auto"
    platforms = privacy = None
    if until == "publish":
        platforms = choices.platforms or [
            _ask(interactive, None, "platform", PLATFORMS[0], choices=list(PLATFORMS))
        ]
        privacy = _ask(interactive, choices.privacy, "privacy", "private", choices=list(PRIVACIES))

    est = estimate(duration, Config().judge_cap, clips, (max_len or 60) * 1000, until)
    plan = [
        ("source", str(video)),
        (
            "discovery",
            f"reuse {existing_run}"
            if existing_run
            else f"profile {profile}, {clips} clips of {min_len}-{max_len}s, language {language}",
        ),
        ("stops after", until),
    ]
    if style:
        plan.append(
            (
                "render",
                f"top {clips} clips, style {style}"
                + (
                    ""
                    if style == "none"
                    else f", captions {'on' if captions else 'off'}, sfx {'on' if sfx else 'off'}"
                ),
            )
        )
    if until == "publish":
        mode = (
            "LIVE upload"
            if choices.live and choices.yes
            else (
                "live preview (nothing sent without --yes)"
                if choices.live
                else "dry run, nothing sent"
            )
        )
        plan.append(("publish", f"{', '.join(platforms)} {privacy}, {mode}"))
    if not existing_run:
        plan.append(("llm cost", est["llm_cost"]))
    plan.append(
        (
            "time",
            (
                f"discovery {est['discover_time'] if not existing_run else '0s'}, "
                f"render {est['render_time']}"
            ),
        )
    )
    console.print("\n[bold]what will run[/]")
    console.print(_summary_table(plan))
    if interactive and not Confirm.ask("start?", default=True):
        return 0

    run_dir = existing_run
    if run_dir is None:
        overrides = {
            **_profile_config(profile),
            "clip_count": clips,
            "min_duration_ms": min_len * 1000,
            "max_duration_ms": max_len * 1000,
            "language": language,
        }
        cfg = Config(**overrides)
        run_dir = choices.out or Path("runs") / new_run_id(video.name)
        console.print(f"\ndiscovering clips into {run_dir} ...")
        run_pipeline(video, run_dir, cfg, None)
    outputs: list[tuple[str, str]] = [("run directory", str(run_dir))]
    if until == "discover":
        outputs.append(("clip list", str(run_dir / "selected.md")))
        return _finish(outputs)

    pool = rank_run(run_dir)
    write_ranked(run_dir, pool)
    report = write_report(pool, run_dir, video)
    console.print(render_rank_table(pool, limit=max(clips * 2, 10)))
    outputs += [("ranked list", str(run_dir / "ranked.json")), ("report", str(report))]
    if until == "pick":
        outputs.append(("next", f"open the report, then: clipper render {run_dir} --clip <ids>"))
        return _finish(outputs)

    options = RenderOptions(style=style, captions=captions, sfx=sfx)
    sidecars = render_run(run_dir, options, count=clips, progress=lambda m: console.print(m))
    report = write_report(rank_run(run_dir), run_dir, video)
    for s in sidecars:
        outputs.append(
            (
                s.clip_id,
                (
                    f"{run_dir / 'clips' / s.video}  {s.duration_ms / 1000:.0f}s  "
                    f"{s.loudness.integrated_lufs} LUFS"
                ),
            )
        )
    if until == "render":
        outputs.append(
            ("next", f"watch them in the report; others: clipper render {run_dir} --clip <ids>")
        )
        return _finish(outputs)

    plans = plan_publish(
        sidecars,
        run_dir / "clips",
        run_dir / "publish",
        platforms,
        privacy,
        tags=[profile],
        live=choices.live,
        confirmed=choices.live and choices.yes,
    )
    worst = 0
    for p in plans:
        console.print(f"\n[bold]{p.clip_id}[/] repurposer command:\n  {format_command(p)}")
        code, output = execute(p)
        console.print(output[-1500:] if output else f"exit {code}")
        if code not in (0, 3):
            worst = code
        outputs.append((f"publish {p.clip_id}", f"exit {code}, log {p.out_dir / 'repurposer.log'}"))
    return _finish(outputs, worst)


def _finish(outputs: list[tuple[str, str]], code: int = 0) -> int:
    console.print("\n[bold]done[/]")
    console.print(_summary_table(outputs))
    return code


def recommend_text(video: Path) -> str:
    """`clipper recommend`: recommended options without running anything."""
    duration = source_duration_ms(video)
    count, _ = recommended_clip_count(duration)
    est = estimate(duration, Config().judge_cap, count, 60_000, "render")
    lines = [
        f"{video.name}: {duration / 60000:.1f} min",
        "",
        render_option_table(option_rows(duration, list_profiles())),
        "",
        (
            f"estimate for discovery + rendering {count} clips: {est['llm_cost']}, "
            f"{est['judge_calls']} judge calls, time {est['total_time']} "
            f"(discovery {est['discover_time']}, render {est['render_time']})"
        ),
        "",
        f"run it: clipper go {video} --no-input",
    ]
    return "\n".join(lines)


def is_interactive(no_input: bool) -> bool:
    return not no_input and sys.stdin.isatty()
