"""composite ranking of a run's clip pool (presentation layer).

the pool is every candidate that survived gate and dedupe (`deduped.json`),
so the user can pick a runner-up instead of only what select chose. the
composite is a transparent weighted sum of 0-100 components; weights live in
`Config.ranking_weights`. it never changes `selected.json`.

    composite = w.judge      * judge score (spec section 8, already 0-100)
              + w.standalone * (3 - standalone_level) / 3 * 100
              + w.boundaries * (50 if it starts on a sentence edge else 0
                                + 50 if it ends on one else 0)
              + w.length_fit * 100 inside the recommended length, falling
                               linearly to 0 at half the min / twice the max
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from clipper.config import Config, RankingWeights
from clipper.stages.refine import starts_with_dependent_word
from clipper.types import Atom, Clip, ClipManifest, JudgeResult, RefinedCandidate, Segment, Word
from clipper.ui.recommend import recommended_length_ms
from clipper.util.timing import format_ms_as_mmss

_EDGE_PAUSE_MS = 500
_TERMINAL = (".", "?", "!", '."', '?"', '!"')


class RankedClip(BaseModel):
    rank: int
    id: str  # clip_NN for what select chose, alt_NN for the rest of the pool
    candidate_id: str
    selected: bool
    segments: list[Segment]
    start_ms: int
    end_ms: int
    duration_ms: int
    atom_range: tuple[int, int]
    title: str
    reason: str
    transcript: str
    dimensions: dict[str, int]
    standalone_level: int
    missing_context: str | None
    judge_score: float
    composite: float
    components: dict[str, float]
    flags: list[str]


class RankedPool(BaseModel):
    run_id: str
    source_path: str
    source_duration_ms: int
    platform: str
    weights: RankingWeights
    recommended_length_ms: tuple[int, int]
    clips: list[RankedClip]


def _starts_clean(first: Atom, prev: Atom | None) -> bool:
    if starts_with_dependent_word(first.text):
        return False
    if prev is None or first.pause_before_ms >= _EDGE_PAUSE_MS:
        return True
    return prev.text.rstrip().endswith(_TERMINAL)


def _ends_clean(last: Atom) -> bool:
    return last.text.rstrip().endswith(_TERMINAL) or last.pause_after_ms >= _EDGE_PAUSE_MS


def length_fit(duration_ms: int, bounds: tuple[int, int]) -> float:
    low, high = bounds
    if low <= duration_ms <= high:
        return 100.0
    if duration_ms < low:
        floor = low / 2
        return max(0.0, 100.0 * (duration_ms - floor) / (low - floor))
    return max(0.0, 100.0 * (1 - (duration_ms - high) / high))


def composite_score(components: dict[str, float], weights: RankingWeights) -> float:
    total = sum(getattr(weights, name) * value for name, value in components.items())
    return round(max(0.0, min(100.0, total)), 1)


def score_components(
    candidate: RefinedCandidate, atoms_by_id: dict[int, Atom], bounds: tuple[int, int]
) -> tuple[dict[str, float], list[str]]:
    """(0-100 components, plain-language risk flags) for one candidate."""
    first = atoms_by_id[candidate.atom_start]
    last = atoms_by_id[candidate.atom_end]
    start_ok = _starts_clean(first, atoms_by_id.get(candidate.atom_start - 1))
    end_ok = _ends_clean(last)
    duration = sum(s.end_ms - s.start_ms for s in candidate.segments)
    dims = candidate.judge.dimensions
    level = candidate.judge.standalone_level
    components = {
        "judge": round(max(0.0, min(100.0, candidate.score)), 1),
        "standalone": round((3 - level) / 3 * 100, 1),
        "boundaries": (50.0 if start_ok else 0.0) + (50.0 if end_ok else 0.0),
        "length_fit": round(length_fit(duration, bounds), 1),
    }
    flags = []
    if not start_ok:
        flags.append("starts mid-sentence")
    if not end_ok:
        flags.append("ends mid-sentence")
    if level >= 2:
        flags.append("needs earlier context")
    elif level == 1:
        flags.append("small context gap")
    if dims["hook"] >= 7 and (dims["payoff"] <= 4 or dims["completeness"] <= 4):
        flags.append("trap-like: strong hook, weak payoff")
    if all(v == 5 for v in dims.values()) and level == 2:
        flags.append("judge failed: flat fallback score")
    if duration > bounds[1]:
        flags.append(f"longer than {bounds[1] // 1000}s")
    if duration < bounds[0]:
        flags.append(f"shorter than {bounds[0] // 1000}s")
    return components, flags


def _overlap_ms(a: RankedClip, b: RankedClip) -> int:
    return max(0, min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms))


def _load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def load_pool(run_dir: Path) -> list[RefinedCandidate]:
    """deduped.json if present (the full surviving pool); otherwise the
    selected clips are the whole pool."""
    path = run_dir / "deduped.json"
    if not path.exists():
        return []
    return [RefinedCandidate.model_validate(raw) for raw in _load_json(path)]


def load_atoms(run_dir: Path) -> dict[int, Atom]:
    return {raw["id"]: Atom.model_validate(raw) for raw in _load_json(run_dir / "atoms.json")}


def load_manifest(run_dir: Path) -> ClipManifest:
    path = run_dir / "selected.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run discovery first (clipper run / clipper go)")
    return ClipManifest.model_validate(_load_json(path))


def rank_run(run_dir: Path, cfg: Config | None = None) -> RankedPool:
    """rank every clip in a run's pool by composite score, best first."""
    manifest = load_manifest(run_dir)
    cfg = cfg or Config(**manifest.config)
    atoms = load_atoms(run_dir)
    bounds = recommended_length_ms(cfg.platform)
    selected_by_range = {tuple(c.atom_range): c for c in manifest.clips}
    pool = load_pool(run_dir)
    pool_ranges = {(c.atom_start, c.atom_end) for c in pool}
    # a manifest from an older run may hold a clip deduped.json does not
    # (or deduped.json may be missing): rebuild those from the manifest.
    for clip in manifest.clips:
        if tuple(clip.atom_range) not in pool_ranges:
            pool.append(_candidate_from_clip(clip))

    ranked: list[RankedClip] = []
    for candidate in pool:
        if candidate.atom_start not in atoms or candidate.atom_end not in atoms:
            # deduped.json is older than atoms.json (a stage was re-run
            # mid-way); ranking it against the new atoms would be wrong.
            raise ValueError(
                f"{run_dir}: {candidate.id} references atoms missing from atoms.json; "
                "the run is mid-update, re-run its later stages first"
            )
        components, flags = score_components(candidate, atoms, bounds)
        key = (candidate.atom_start, candidate.atom_end)
        chosen = selected_by_range.get(key)
        start = candidate.segments[0].start_ms
        end = candidate.segments[-1].end_ms
        ranked.append(
            RankedClip(
                rank=0,
                id=chosen.id if chosen else "",
                candidate_id=candidate.id,
                selected=chosen is not None,
                segments=candidate.segments,
                start_ms=start,
                end_ms=end,
                duration_ms=sum(s.end_ms - s.start_ms for s in candidate.segments),
                atom_range=key,
                title=candidate.judge.title,
                reason=candidate.judge.reason,
                transcript=" ".join(
                    atoms[i].text for i in range(candidate.atom_start, candidate.atom_end + 1)
                ),
                dimensions=candidate.judge.dimensions,
                standalone_level=candidate.judge.standalone_level,
                missing_context=candidate.judge.missing_context,
                judge_score=round(candidate.score, 1),
                composite=composite_score(components, cfg.ranking_weights),
                components=components,
                flags=flags,
            )
        )
    ranked.sort(key=lambda c: (-c.composite, -c.judge_score, c.start_ms))
    alt = 0
    for i, clip in enumerate(ranked, start=1):
        clip.rank = i
        if not clip.id:
            alt += 1
            clip.id = f"alt_{alt:02d}"
        for better in ranked[: i - 1]:
            if _overlap_ms(clip, better) > 0:
                clip.flags.append(f"overlaps {better.id}")
                break

    input_data = _load_json(run_dir / "input.json")
    return RankedPool(
        run_id=manifest.run_id,
        source_path=str(input_data["source_path"]),
        source_duration_ms=manifest.source.duration_ms,
        platform=cfg.platform,
        weights=cfg.ranking_weights,
        recommended_length_ms=bounds,
        clips=ranked,
    )


def _candidate_from_clip(clip: Clip) -> RefinedCandidate:
    return RefinedCandidate(
        id=clip.id,
        atom_start=clip.atom_range[0],
        atom_end=clip.atom_range[1],
        start_ms=clip.segments[0].start_ms,
        end_ms=clip.segments[-1].end_ms,
        generators=clip.generators,
        generator_hint=None,
        pre_score=0.0,
        judge=JudgeResult(
            candidate_id=clip.id,
            dimensions=clip.dimensions,
            standalone_level=clip.standalone_level,
            suggested_atom_start=clip.atom_range[0],
            suggested_atom_end=clip.atom_range[1],
            reason=clip.reason,
            title=clip.title,
            missing_context=None,
        ),
        score=clip.score,
        segments=clip.segments,
        refinement_log=[],
        penalties=clip.penalties,
        embedding=None,
    )


def clip_words(clip: RankedClip, atoms: dict[int, Atom]) -> list[Word]:
    start, end = clip.atom_range
    return [w for i in range(start, end + 1) for w in atoms[i].words]


def write_ranked(run_dir: Path, pool: RankedPool) -> Path:
    path = run_dir / "ranked.json"
    path.write_text(pool.model_dump_json(indent=2), encoding="utf-8")
    return path


def render_rank_table(pool: RankedPool, limit: int | None = None) -> str:
    """plain-text ranked table for the terminal."""
    rows = pool.clips[:limit] if limit else pool.clips
    w = pool.weights
    lines = [
        (
            f"ranked clips for {pool.run_id} ({len(pool.clips)} in pool, "
            f"recommended length {pool.recommended_length_ms[0] // 1000}-"
            f"{pool.recommended_length_ms[1] // 1000}s)"
        ),
        (
            f"composite = {w.judge:.2f}*judge + {w.standalone:.2f}*standalone + "
            f"{w.boundaries:.2f}*boundaries + {w.length_fit:.2f}*length_fit"
        ),
        "",
        f"{'#':>2}  {'id':<7} {'pick':<4} {'score':>5} {'judge':>5} {'time':<13} {'len':>5}  title",
    ]
    for c in rows:
        lines.append(
            f"{c.rank:>2}  {c.id:<7} {'yes' if c.selected else '':<4} {c.composite:>5.1f} "
            f"{c.judge_score:>5.1f} {format_ms_as_mmss(c.start_ms)}-{format_ms_as_mmss(c.end_ms):<7} "
            f"{c.duration_ms / 1000:>4.0f}s  {c.title}"
        )
        if c.flags:
            lines.append(f"{'':>9}! {'; '.join(c.flags)}")
    lines += [
        "",
        "'pick' = chosen by select. render any of them: clipper render <run> --clip id1,id2",
    ]
    return "\n".join(lines)
