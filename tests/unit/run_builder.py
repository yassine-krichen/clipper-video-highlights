"""a synthetic but complete run directory (input/atoms/deduped/selected json)
pointing at the real fixture video, so ranking, report, render and the
`go` stage control can be tested without any llm or transcription call."""

from __future__ import annotations

import json
from pathlib import Path

from clipper.config import Config
from clipper.types import JUDGE_DIMENSIONS, Atom, ClipManifest, SourceInfo, Word
from tests.unit.builders import make_refined

FIXTURE_VIDEO = Path(__file__).resolve().parents[1] / "fixtures" / "sample_3min.mp4"
FIXTURE_DURATION_MS = 144_010

_SENTENCES = [
    "So this is where it gets weird.",
    "Nobody expected the tank to crack open that fast.",
    "The crowd started screaming and nobody moved.",
    "Then he grabbed the key and swam down.",
    "That was the best thing I have ever seen.",
    "And honestly I would do it again tomorrow.",
    "We should talk about what happened after.",
    "It took three weeks to fix the whole stage.",
]


def build_atoms(start_ms: int = 30_000, word_ms: int = 380, gap_ms: int = 600) -> list[Atom]:
    atoms, cursor = [], start_ms
    for i, sentence in enumerate(_SENTENCES):
        words = []
        for token in sentence.split():
            words.append(Word(text=token, start_ms=cursor, end_ms=cursor + word_ms - 40))
            cursor += word_ms
        atoms.append(
            Atom(
                id=i,
                start_ms=words[0].start_ms,
                end_ms=words[-1].end_ms,
                text=sentence,
                words=words,
                pause_before_ms=0 if i == 0 else gap_ms,
                pause_after_ms=gap_ms,
            )
        )
        cursor += gap_ms
    return atoms


def build_run(run_dir: Path, cfg: Config | None = None) -> Path:
    """three candidates survive dedupe; select picked two of them."""
    cfg = cfg or Config()
    run_dir.mkdir(parents=True, exist_ok=True)
    atoms = build_atoms()
    by_id = {a.id: a for a in atoms}

    def span(a: int, b: int) -> tuple[int, int]:
        return by_id[a].start_ms - 150, by_id[b].end_ms + 200

    strong = make_refined("llm_pass_1_4", *span(1, 4), 82.0, atom_start=1, atom_end=4)
    weak = make_refined("discourse_0_2", *span(0, 2), 61.0, atom_start=0, atom_end=2, level=2)
    mid = make_refined("lexical_5_7", *span(5, 7), 70.0, atom_start=5, atom_end=7)
    strong.judge.title = "Nobody expected the tank to crack"
    pool = [strong, mid, weak]

    (run_dir / "input.json").write_text(
        json.dumps(
            {
                "source_path": str(FIXTURE_VIDEO),
                "duration_ms": FIXTURE_DURATION_MS,
                "sha256": "x",
                "config": cfg.model_dump(),
                "probe": {},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "atoms.json").write_text(
        json.dumps([a.model_dump() for a in atoms]), encoding="utf-8"
    )
    (run_dir / "deduped.json").write_text(
        json.dumps([c.model_dump() for c in pool]), encoding="utf-8"
    )
    clips = []
    for i, c in enumerate([strong, weak], start=1):
        clips.append(
            {
                "id": f"clip_{i:02d}",
                "segments": [s.model_dump() for s in c.segments],
                "duration_ms": c.segments[0].end_ms - c.segments[0].start_ms,
                "atom_range": [c.atom_start, c.atom_end],
                "score": c.score,
                "dimensions": dict.fromkeys(JUDGE_DIMENSIONS, 8),
                "standalone_level": c.judge.standalone_level,
                "penalties": c.penalties,
                "reason": "because",
                "title": c.judge.title,
                "transcript": "",
                "generators": c.generators,
                "speaker": None,
            }
        )
    manifest = ClipManifest(
        run_id=run_dir.name,
        source=SourceInfo(path=FIXTURE_VIDEO.name, duration_ms=FIXTURE_DURATION_MS, sha256="x"),
        config=cfg.model_dump(),
        clips=clips,
        stats={},
    )
    (run_dir / "selected.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    return run_dir
