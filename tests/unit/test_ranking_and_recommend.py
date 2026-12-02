import pytest
from pydantic import ValidationError

from clipper.config import Config, RankingWeights
from clipper.render.options import RenderOptions, resolve_options
from clipper.ui.ranking import composite_score, length_fit, rank_run, render_rank_table
from clipper.ui.recommend import (
    STAGES,
    estimate,
    option_rows,
    recommended_clip_count,
    recommended_length_ms,
)
from tests.unit.run_builder import build_run


def test_composite_is_the_documented_weighted_sum():
    weights = RankingWeights(judge=0.5, standalone=0.2, boundaries=0.2, length_fit=0.1)
    components = {"judge": 80.0, "standalone": 100.0, "boundaries": 50.0, "length_fit": 0.0}
    assert composite_score(components, weights) == pytest.approx(0.5 * 80 + 0.2 * 100 + 0.2 * 50)


def test_ranking_weights_must_sum_to_one():
    with pytest.raises(ValidationError):
        Config(
            ranking_weights={"judge": 0.9, "standalone": 0.2, "boundaries": 0.0, "length_fit": 0.0}
        )


def test_length_fit_is_full_inside_range_and_falls_off_outside():
    bounds = (25_000, 60_000)
    assert length_fit(40_000, bounds) == 100
    assert length_fit(90_000, bounds) == pytest.approx(50)
    assert length_fit(12_500, bounds) == 0
    assert 0 < length_fit(20_000, bounds) < 100


def test_rank_run_orders_by_composite_and_names_runners_up(tmp_path):
    pool = rank_run(build_run(tmp_path / "run"))
    scores = [c.composite for c in pool.clips]
    assert scores == sorted(scores, reverse=True)
    ids = {c.candidate_id: c.id for c in pool.clips}
    assert ids["llm_pass_1_4"] == "clip_01"
    assert ids["discourse_0_2"] == "clip_02"
    assert ids["lexical_5_7"] == "alt_01"
    assert [c.rank for c in pool.clips] == [1, 2, 3]


def test_rank_flags_dependent_opener_and_context(tmp_path):
    pool = rank_run(build_run(tmp_path / "run"))
    weak = next(c for c in pool.clips if c.candidate_id == "discourse_0_2")
    assert "starts mid-sentence" in weak.flags  # opens on "So ..."
    assert "needs earlier context" in weak.flags
    assert weak.components["standalone"] == pytest.approx(33.3, abs=0.1)
    strong = next(c for c in pool.clips if c.candidate_id == "llm_pass_1_4")
    assert "starts mid-sentence" not in strong.flags
    assert strong.components["boundaries"] == 100


def test_rank_flags_overlap_with_a_better_clip(tmp_path):
    pool = rank_run(build_run(tmp_path / "run"))
    weak = next(c for c in pool.clips if c.candidate_id == "discourse_0_2")
    assert any(f.startswith("overlaps ") for f in weak.flags)


def test_rank_table_mentions_every_clip_and_the_formula(tmp_path):
    pool = rank_run(build_run(tmp_path / "run"))
    table = render_rank_table(pool)
    assert "composite = 0.60*judge" in table
    for c in pool.clips:
        assert c.id in table


def test_recommended_length_is_shorts_friendly():
    assert recommended_length_ms("shorts") == (25_000, 60_000)
    assert recommended_length_ms("generic") == (25_000, 90_000)


@pytest.mark.parametrize(("minutes", "expected"), [(2.4, 1), (8, 3), (30, 5), (60, 8), (180, 8)])
def test_recommended_clip_count_scales_with_length(minutes, expected):
    count, reason = recommended_clip_count(int(minutes * 60_000))
    assert count == expected
    assert reason


def test_recommended_clip_count_never_exceeds_strong_clips_in_pool():
    count, reason = recommended_clip_count(60 * 60_000, strong_in_pool=2)
    assert count == 2
    assert "55+" in reason


def test_option_rows_show_default_and_recommended_for_every_option():
    rows = option_rows(30 * 60_000, ["comedy", "podcast"])
    names = {r.name for r in rows}
    for needed in (
        "content profile",
        "run until",
        "number of clips",
        "min clip length (s)",
        "max clip length (s)",
        "style",
        "captions",
        "sound effects",
        "platforms",
        "privacy",
        "publish mode",
    ):
        assert needed in names
    assert all(r.default and r.recommended and r.reason for r in rows)


def test_go_defaults_to_rendering_and_keeps_the_earlier_stops():
    (until,) = [r for r in option_rows(30 * 60_000, ["podcast"]) if r.name == "run until"]
    assert (until.default, until.recommended) == ("render", "render")
    assert {"discover", "pick", "render", "publish"} == set(STAGES)


def test_estimate_skips_render_time_when_stopping_at_pick():
    est = estimate(30 * 60_000, 40, 5, 60_000, "pick")
    assert est["render_time"] == "-"
    assert "$" in est["llm_cost"]


def test_style_presets_resolve_and_flags_override_them():
    none = resolve_options(RenderOptions(style="none"))
    assert not (none.captions or none.sfx or none.zoom or none.hook_card)
    punchy = resolve_options(RenderOptions(style="punchy", sfx=False))
    assert punchy.caption_uppercase and punchy.sfx_pops and not punchy.sfx
    assert resolve_options(RenderOptions()).style == "clean"
