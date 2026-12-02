"""cli commands for the render/ui layer: go, recommend, rank, render, publish.
registered onto the main typer app by `register` so cli.py stays small."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from clipper.render.options import RenderOptions
from clipper.render.publish import execute, format_command, plan_publish
from clipper.render.render import RenderSidecar
from clipper.render.run import config_for_run, render_run, resolve_source
from clipper.ui.ranking import rank_run, render_rank_table, write_ranked
from clipper.ui.recommend import PLATFORMS, PRIVACIES, STAGES
from clipper.ui.report_html import write_report
from clipper.ui.wizard import GoChoices, go, is_interactive, recommend_text

RunDir = Annotated[Path, typer.Argument(exists=True, file_okay=False, help="run directory")]


def _csv(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def _check_choice(value: str | None, allowed: tuple[str, ...], name: str) -> None:
    if value is not None and value not in allowed:
        raise typer.BadParameter(f"{name} must be one of {', '.join(allowed)}, got {value!r}")


def go_cmd(
    source: Annotated[
        str, typer.Argument(help="video file, http(s) url (yt-dlp), or an existing run dir")
    ],
    until: Annotated[
        str | None,
        typer.Option(help="discover | pick | render | publish (default render)"),
    ] = None,
    profile: Annotated[str | None, typer.Option(help="configs/<profile>.yaml")] = None,
    clips: Annotated[int | None, typer.Option(min=1, max=20, help="number of clips")] = None,
    min_len: Annotated[int | None, typer.Option(help="min clip length, seconds")] = None,
    max_len: Annotated[int | None, typer.Option(help="max clip length, seconds")] = None,
    style: Annotated[str | None, typer.Option(help="clean | punchy | none")] = None,
    captions: Annotated[bool | None, typer.Option("--captions/--no-captions")] = None,
    language: Annotated[str | None, typer.Option(help="iso 639-1 or auto")] = None,
    sfx: Annotated[bool | None, typer.Option("--sfx/--no-sfx")] = None,
    platforms: Annotated[
        str | None, typer.Option(help="comma list: youtube-shorts,tiktok,instagram")
    ] = None,
    privacy: Annotated[str | None, typer.Option(help="private | unlisted | public")] = None,
    live: Annotated[bool, typer.Option(help="prepare a real upload (still needs --yes)")] = False,
    yes: Annotated[bool, typer.Option(help="with --live: really upload")] = False,
    out: Annotated[Path | None, typer.Option(help="run directory for a new run")] = None,
    no_input: Annotated[
        bool, typer.Option(help="ask nothing; unset options take the recommended value")
    ] = False,
) -> None:
    """guided run: pick options (recommended values shown), then discover, rank and
    render the top clips (--until pick stops at the ranked report; publish also
    prepares the upload, dry run unless --live --yes)."""
    _check_choice(until, STAGES, "--until")
    _check_choice(style, ("clean", "punchy", "none"), "--style")
    _check_choice(privacy, PRIVACIES, "--privacy")
    for p in _csv(platforms) or []:
        _check_choice(p, PLATFORMS, "--platforms")
    choices = GoChoices(
        until=until,
        profile=profile,
        clips=clips,
        min_len_s=min_len,
        max_len_s=max_len,
        style=style,
        captions=captions,
        language=language,
        sfx=sfx,
        platforms=_csv(platforms),
        privacy=privacy,
        live=live,
        yes=yes,
        out=out,
    )
    raise typer.Exit(go(source, choices, is_interactive(no_input)))


def recommend_cmd(video: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]) -> None:
    """print recommended and default values for every option; runs nothing."""
    typer.echo(recommend_text(video))


def rank_cmd(
    run_dir: RunDir,
    limit: Annotated[int | None, typer.Option(help="show only the top n")] = None,
    json_out: Annotated[bool, typer.Option("--json", help="print ranked.json instead")] = False,
) -> None:
    """rank a run's clip pool by composite score; writes ranked.json and report.html."""
    pool = rank_run(run_dir)
    write_ranked(run_dir, pool)
    report = write_report(pool, run_dir, resolve_source(run_dir))
    if json_out:
        typer.echo(pool.model_dump_json(indent=2))
        return
    typer.echo(render_rank_table(pool, limit))
    typer.echo(f"\nreport: {report}")


def _render_options(run_dir: Path, **flags: object) -> RenderOptions:
    base = config_for_run(run_dir).render_options.model_dump()
    base.update({k: v for k, v in flags.items() if v is not None})
    return RenderOptions(**base)


def render_cmd(
    run_dir: RunDir,
    clip: Annotated[
        str | None, typer.Option(help="comma list of ids from `clipper rank` (clip_01,alt_02)")
    ] = None,
    clips: Annotated[
        int | None, typer.Option(min=1, help="render the top n (selected first, then best of pool)")
    ] = None,
    style: Annotated[str | None, typer.Option(help="clean | punchy | none")] = None,
    reframe: Annotated[
        str | None,
        typer.Option(help="blur (fill) | crop (center) | top (picture on top, plain lower area)"),
    ] = None,
    captions: Annotated[bool | None, typer.Option("--captions/--no-captions")] = None,
    hook: Annotated[bool | None, typer.Option("--hook/--no-hook", help="hook title card")] = None,
    sfx: Annotated[bool | None, typer.Option("--sfx/--no-sfx")] = None,
    zoom: Annotated[bool | None, typer.Option("--zoom/--no-zoom")] = None,
    transitions: Annotated[bool | None, typer.Option("--transitions/--no-transitions")] = None,
    profanity: Annotated[str | None, typer.Option(help="off | mask | bleep")] = None,
    music: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="your own music bed")
    ] = None,
    riser: Annotated[bool, typer.Option(help="add a riser into the first cut/emphasis")] = False,
    out: Annotated[Path | None, typer.Option(help="output dir (default <run>/clips)")] = None,
) -> None:
    """render clips to vertical 1080x1920 mp4 + sidecar json. never re-runs discovery."""
    _check_choice(style, ("clean", "punchy", "none"), "--style")
    _check_choice(reframe, ("blur", "crop", "top"), "--reframe")
    _check_choice(profanity, ("off", "mask", "bleep"), "--profanity")
    options = _render_options(
        run_dir,
        style=style,
        reframe=reframe,
        captions=captions,
        hook_card=hook,
        sfx=sfx,
        zoom=zoom,
        transitions=transitions,
        profanity=profanity,
        music_path=str(music) if music else None,
    )
    sidecars = render_run(run_dir, options, _csv(clip), clips, out, riser, progress=typer.echo)
    for s in sidecars:
        typer.echo(
            f"{s.clip_id}: {(out or run_dir / 'clips') / s.video}  {s.duration_ms / 1000:.1f}s  "
            f"{s.loudness.integrated_lufs} LUFS  tp {s.loudness.true_peak_db} dBTP"
        )
    if out is None:
        write_report(rank_run(run_dir), run_dir, resolve_source(run_dir))


def publish_cmd(
    run_dir: RunDir,
    clip: Annotated[
        str | None, typer.Option(help="comma list of rendered clip ids (default: all)")
    ] = None,
    platforms: Annotated[
        str, typer.Option(help="comma list: youtube-shorts,tiktok,instagram")
    ] = "youtube-shorts",
    privacy: Annotated[str, typer.Option(help="private | unlisted | public")] = "private",
    live: Annotated[
        bool, typer.Option(help="prepare a real upload (the repurposer still needs --yes)")
    ] = False,
    yes: Annotated[bool, typer.Option(help="with --live: pass --yes, i.e. really upload")] = False,
    execute_now: Annotated[
        bool,
        typer.Option("--execute/--print-only", help="run the repurposer or only print its command"),
    ] = True,
) -> None:
    """hand rendered clips to multi-platform-repurposer. dry run unless --live --yes."""
    _check_choice(privacy, PRIVACIES, "--privacy")
    names = _csv(platforms) or []
    for p in names:
        _check_choice(p, PLATFORMS, "--platforms")
    clips_dir = run_dir / "clips"
    wanted = set(_csv(clip) or [])
    sidecars = [
        RenderSidecar.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(clips_dir.glob("*.json"))
        if not wanted or p.stem in wanted
    ]
    if not sidecars:
        raise typer.BadParameter(f"no rendered clips in {clips_dir}; run `clipper render` first")
    profile = config_for_run(run_dir).content_type
    plans = plan_publish(
        sidecars,
        clips_dir,
        run_dir / "publish",
        names,
        privacy,
        [profile],
        live=live,
        confirmed=live and yes,
    )
    worst = 0
    for plan in plans:
        typer.echo(f"{plan.clip_id}: {format_command(plan)}")
        if execute_now:
            code, output = execute(plan)
            typer.echo(output[-1200:] if output else f"exit {code}")
            worst = worst if code in (0, 3) else code
    if not live:
        typer.echo(
            "\ndry run: nothing was uploaded. a real upload needs --live --yes and youtube "
            "consent done once in the repurposer (task auth-youtube)."
        )
    raise typer.Exit(worst)


def register(app: typer.Typer) -> None:
    app.command("go")(go_cmd)
    app.command("recommend")(recommend_cmd)
    app.command("rank")(rank_cmd)
    app.command("render")(render_cmd)
    app.command("publish")(publish_cmd)
