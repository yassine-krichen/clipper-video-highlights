"""tests for `clipper/window.py` (window mode for the live clipper).

only network calls are faked (the llm client and the groq transcription
client); ffmpeg runs for real on the committed fixture.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipper import window
from clipper.config import Config
from clipper.llm import cache as llm_cache
from clipper.transcribers import groq as groq_mod
from clipper.types import JUDGE_DIMENSIONS
from tests.unit.builders import make_atom

_FIXTURE = Path(__file__).parent.parent / "fixtures" / "sample_3min.mp4"
_CFG = Config(min_duration_ms=15_000, max_duration_ms=45_000, content_type="stream")


def _atoms(count: int, length_ms: int = 5_000, pause_ms: int = 600) -> list:
    atoms, cursor = [], 0
    for i in range(count):
        start = cursor + (pause_ms if i else 0)
        atoms.append(
            make_atom(
                i,
                start,
                start + length_ms,
                f"Sentence number {i} ends here.",
                pause_before_ms=pause_ms if i else 0,
                pause_after_ms=pause_ms if i < count - 1 else 0,
            )
        )
        cursor = start + length_ms
    return atoms


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FREELLM_BASE_URL", "https://freellmapi.test/v1")
    monkeypatch.setenv("FREELLM_API_KEY", "test-key")
    monkeypatch.setattr(llm_cache, "_GLOBAL_CACHE_DIR", tmp_path / "global_cache")


def _patch_llm(monkeypatch: pytest.MonkeyPatch, content: str) -> list[dict]:
    from clipper.llm import client as llm_client

    calls: list[dict] = []

    async def fake_create(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    monkeypatch.setattr(
        llm_client,
        "_build_client",
        lambda: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        ),
    )
    return calls


class TestFocusCandidate:
    def test_takes_every_atom_overlapping_the_focus_span(self) -> None:
        atoms = _atoms(10)  # atoms start every 5.6 s
        cand = window.focus_candidate(atoms, focus_ms=30_000, lead_ms=10_000, tail_ms=5_000)
        # span 20000..35000 overlaps atoms 3 (16800-21800) to 6 (33600-38600)
        assert (cand.atom_start, cand.atom_end) == (3, 6)
        assert cand.start_ms == atoms[3].start_ms
        assert cand.end_ms == atoms[6].end_ms

    def test_falls_back_to_the_nearest_atom_when_nothing_overlaps(self) -> None:
        atoms = [make_atom(0, 0, 2_000, "only early speech.")]
        cand = window.focus_candidate(atoms, focus_ms=50_000, lead_ms=1_000, tail_ms=1_000)
        assert (cand.atom_start, cand.atom_end) == (0, 0)

    def test_rejects_an_empty_window(self) -> None:
        with pytest.raises(ValueError, match="no atoms"):
            window.focus_candidate([], focus_ms=0, lead_ms=1, tail_ms=1)


class TestJudgeWindow:
    def test_refines_to_duration_bounds_and_writes_window_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        atoms = _atoms(10)
        payload = {
            "dimensions": dict.fromkeys(JUDGE_DIMENSIONS, 8),
            "standalone_level": 0,
            "suggested_atom_start": 2,
            "suggested_atom_end": 7,
            "reason": "big reaction with a clear payoff",
            "title": "he finally lands the jump",
            "missing_context": None,
        }
        calls = _patch_llm(monkeypatch, json.dumps(payload))

        result = window.judge_window(
            tmp_path / "w", _CFG, atoms, window_ms=atoms[-1].end_ms, focus_ms=30_000
        )

        assert len(calls) == 1
        assert result.used_fallback is False
        refined = result.candidate
        assert (refined.atom_start, refined.atom_end) == (2, 7)
        assert 15_000 <= refined.end_ms - refined.start_ms <= 45_000
        assert 0 < result.composite <= 100
        assert result.words[0].start_ms >= refined.start_ms
        saved = json.loads((tmp_path / "w" / "window.json").read_text(encoding="utf-8"))
        assert saved["candidate"]["judge"]["title"] == "he finally lands the jump"

    def test_uses_the_flat_fallback_when_the_judge_returns_junk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_llm(monkeypatch, "not json")
        atoms = _atoms(10)

        result = window.judge_window(
            tmp_path / "w", _CFG, atoms, window_ms=atoms[-1].end_ms, focus_ms=30_000
        )

        assert result.used_fallback is True
        assert "judge failed: flat fallback score" in result.flags


class TestTranscribeWindow:
    def test_extracts_audio_with_real_ffmpeg_and_atomizes_the_reply(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        words = [
            SimpleNamespace(word=w, start=i * 0.4, end=i * 0.4 + 0.3)
            for i, w in enumerate(["no", "way", "he", "did", "that.", "that", "was", "insane!"])
        ]
        reply = SimpleNamespace(words=words, segments=[], language="en", duration=180.0)
        fake = SimpleNamespace(
            audio=SimpleNamespace(transcriptions=SimpleNamespace(create=lambda **_: reply))
        )
        monkeypatch.setattr(groq_mod, "_build_client", lambda: fake)

        atoms = window.transcribe_window(_FIXTURE, tmp_path / "w")

        assert (tmp_path / "w" / "audio.wav").stat().st_size > 1_000_000
        assert [a.text for a in atoms] == ["no way he did that.", "that was insane!"]
        assert json.loads((tmp_path / "w" / "atoms.json").read_text(encoding="utf-8"))[1]["id"] == 1

    def test_uses_an_injected_transcriber_instead_of_groq(self, tmp_path: Path) -> None:
        from clipper.types import Transcript, Word

        class LocalStub:
            def transcribe(self, wav: Path, language: str | None) -> Transcript:
                assert wav.is_file()
                words = [Word(text="hello.", start_ms=0, end_ms=400)]
                return Transcript(
                    language="en",
                    duration_ms=180_000,
                    words=words,
                    segments=[],
                    provider="stub",
                    model="stub",
                )

        atoms = window.transcribe_window(_FIXTURE, tmp_path / "w", transcriber=LocalStub())

        assert [a.text for a in atoms] == ["hello."]
