"""render the clips of a run directory (`clipper render`)."""

from __future__ import annotations

import json
from pathlib import Path

from clipper.config import Config
from clipper.render.options import RenderOptions, resolve_options
from clipper.render.render import ClipToRender, RenderSidecar, render_clip
from clipper.ui.ranking import RankedPool, clip_words, load_atoms, rank_run
from clipper.util.log import append_event


def resolve_source(run_dir: Path) -> Path:
    """input.json stores the path as given on the command line, usually
    relative to the repo root; try it as is, then relative to the run's root."""
    raw = Path(json.loads((run_dir / "input.json").read_text(encoding="utf-8"))["source_path"])
    for candidate in (raw, run_dir.parent.parent / raw):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"source video {raw} from {run_dir / 'input.json'} not found")


def choose_clips(pool: RankedPool, clip_ids: list[str] | None, count: int | None) -> list:
    """explicit ids win; else the first `count` clips select chose; with
    `count` larger than the selection, the next best of the pool fill in."""
    by_id = {c.id: c for c in pool.clips}
    if clip_ids:
        unknown = [i for i in clip_ids if i not in by_id]
        if unknown:
            raise ValueError(f"unknown clip id(s) {unknown}; known: {', '.join(by_id)}")
        return [by_id[i] for i in clip_ids]
    selected = sorted((c for c in pool.clips if c.selected), key=lambda c: c.id)
    if count is None:
        return selected
    chosen = selected[:count]
    for clip in pool.clips:
        if len(chosen) >= count:
            break
        if clip not in chosen:
            chosen.append(clip)
    return chosen


def render_run(
    run_dir: Path,
    options: RenderOptions,
    clip_ids: list[str] | None = None,
    count: int | None = None,
    out_dir: Path | None = None,
    riser: bool = False,
    progress: object = None,
) -> list[RenderSidecar]:
    pool = rank_run(run_dir)
    atoms = load_atoms(run_dir)
    source = resolve_source(run_dir)
    resolved = resolve_options(options)
    out_dir = out_dir or run_dir / "clips"
    sidecars = []
    chosen = choose_clips(pool, clip_ids, count)
    for i, ranked in enumerate(chosen, start=1):
        if callable(progress):
            progress(f"rendering {ranked.id} ({i}/{len(chosen)}, {ranked.duration_ms / 1000:.0f}s)")
        clip = ClipToRender(
            id=ranked.id,
            segments=ranked.segments,
            title=ranked.title,
            words=clip_words(ranked, atoms),
        )
        sidecars.append(render_clip(source, clip, resolved, out_dir, riser=riser))
    if (run_dir / "log.jsonl").exists() and out_dir.resolve().is_relative_to(run_dir.resolve()):
        append_event(run_dir, "render", "rendered", {"clips": [s.clip_id for s in sidecars]})
    return sidecars


def config_for_run(run_dir: Path) -> Config:
    data = json.loads((run_dir / "input.json").read_text(encoding="utf-8"))
    return Config(**data["config"])
