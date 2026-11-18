"""window mode: judge and boundary-refine one short transcript window.

entry point for the live clipper (my-live-stream-auto-clipper). it cuts a
~60 s window around a detected spike and needs one answer: is there a
standalone clip in here, and where exactly does it start and end. the full
pipeline is built for long sources (probe rejects anything under 60 s, the
generators over-generate a pool of 40+ candidates), so this module skips
probe, generate, prefilter, gate, dedupe and select, and runs:

    extract audio -> transcribe (groq) -> atomize -> one judge call -> refine

the judge, refine and ranking code is the same code the full pipeline uses;
only the candidate is built differently (the atoms around `focus_ms`).
timestamps here are on the window's own timeline (0 = window start).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from pydantic import BaseModel

from clipper.config import Config
from clipper.media.ffmpeg import extract_audio
from clipper.stages.atomize import atomize_words
from clipper.stages.judge import _judge_one
from clipper.stages.refine import refine_candidate
from clipper.transcribers.base import Transcriber
from clipper.transcribers.groq import GroqTranscriber
from clipper.types import Atom, Candidate, RefinedCandidate, Word
from clipper.ui.ranking import composite_score, score_components
from clipper.util.log import append_event

_STAGE = "window"
_CANDIDATE_ID = "window"


class WindowResult(BaseModel):
    """the refined clip inside one window plus its 0-100 composite rank."""

    candidate: RefinedCandidate
    composite: float
    components: dict[str, float]
    flags: list[str]
    used_fallback: bool  # the judge call failed and the flat fallback was used
    words: list[Word]  # words inside the refined clip, window timeline


def transcribe_window(
    video: Path,
    run_dir: Path,
    language: str | None = None,
    transcriber: Transcriber | None = None,
) -> list[Atom]:
    """extract `video`'s audio, transcribe it (groq unless `transcriber` is
    given) and atomize it. writes `audio.wav`, `transcript.json` and
    `atoms.json` into `run_dir`. returns an empty list when the window has no
    speech."""
    run_dir.mkdir(parents=True, exist_ok=True)
    audio = run_dir / "audio.wav"
    extract_audio(video, audio)
    transcript = (transcriber or GroqTranscriber()).transcribe(audio, language)
    (run_dir / "transcript.json").write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    atoms = atomize_words(transcript.words) if transcript.words else []
    (run_dir / "atoms.json").write_text(
        json.dumps([a.model_dump() for a in atoms], indent=2), encoding="utf-8"
    )
    append_event(
        run_dir, _STAGE, "transcribed", {"words": len(transcript.words), "atoms": len(atoms)}
    )
    return atoms


def focus_candidate(atoms: list[Atom], focus_ms: int, lead_ms: int, tail_ms: int) -> Candidate:
    """one candidate made of every atom overlapping
    `[focus_ms - lead_ms, focus_ms + tail_ms]`; the atom nearest to
    `focus_ms` when none overlaps. raises ValueError on an empty atom list."""
    if not atoms:
        raise ValueError("window has no atoms to build a candidate from")
    low, high = focus_ms - lead_ms, focus_ms + tail_ms
    inside = [a for a in atoms if a.end_ms > low and a.start_ms < high]
    if not inside:
        nearest = min(
            atoms, key=lambda a: min(abs(a.start_ms - focus_ms), abs(a.end_ms - focus_ms))
        )
        inside = [nearest]
    return Candidate(
        id=_CANDIDATE_ID,
        atom_start=inside[0].id,
        atom_end=inside[-1].id,
        start_ms=inside[0].start_ms,
        end_ms=inside[-1].end_ms,
        generators=["window"],
        generator_hint=None,
        pre_score=1.0,
    )


def judge_window(
    run_dir: Path,
    cfg: Config,
    atoms: list[Atom],
    window_ms: int,
    focus_ms: int,
    lead_ms: int = 35_000,
    tail_ms: int = 10_000,
) -> WindowResult:
    """judge the atoms around `focus_ms` (one llm call, cached like every
    other judge call), refine the boundaries to `cfg`'s duration bounds and
    rank the result. writes `run_dir/window.json`."""
    run_dir.mkdir(parents=True, exist_ok=True)
    atoms_by_id = {a.id: a for a in atoms}
    max_atom_id = max(atoms_by_id)
    candidate = focus_candidate(atoms, focus_ms, lead_ms, tail_ms)
    judged, used_fallback = asyncio.run(
        _judge_one(
            candidate,
            atoms_by_id,
            max_atom_id,
            cfg,
            run_dir,
            cfg.resolved_scoring_weights(),
            asyncio.Semaphore(1),
        )
    )
    refined = refine_candidate(judged, atoms_by_id, max_atom_id, window_ms, cfg)
    components, flags = score_components(
        refined, atoms_by_id, (cfg.min_duration_ms, cfg.max_duration_ms)
    )
    words = [
        word
        for i in range(refined.atom_start, refined.atom_end + 1)
        for word in atoms_by_id[i].words
    ]
    result = WindowResult(
        candidate=refined,
        composite=composite_score(components, cfg.ranking_weights),
        components=components,
        flags=flags,
        used_fallback=used_fallback,
        words=words,
    )
    (run_dir / "window.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    append_event(
        run_dir,
        _STAGE,
        "judged",
        {"composite": result.composite, "start_ms": refined.start_ms, "end_ms": refined.end_ms},
    )
    return result
