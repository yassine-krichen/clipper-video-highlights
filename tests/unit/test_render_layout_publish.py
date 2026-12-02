from pathlib import Path

from clipper.render.captions import FRAME_H, SAFE_BOTTOM, SAFE_TOP
from clipper.render.layout import (
    TOP_PICTURE_Y,
    TRANSITION_MS,
    SourceVideo,
    build_video_graph,
    caption_layout,
    output_duration_ms,
    segment_output_starts_ms,
    source_video_from_probe,
)
from clipper.render.options import RenderOptions, resolve_options
from clipper.render.publish import clip_metadata, plan_publish
from clipper.render.render import LoudnessReport, RenderSidecar
from clipper.types import Segment

LANDSCAPE = SourceVideo(1920, 1080, 30.0)
VERTICAL = SourceVideo(1080, 1920, 30.0)


def test_crossfades_shorten_the_output_and_shift_segment_starts():
    durations = [10_000, 8_000, 5_000]
    assert output_duration_ms(durations, transitions=False) == 23_000
    assert output_duration_ms(durations, transitions=True) == 23_000 - 2 * TRANSITION_MS
    assert segment_output_starts_ms(durations, True) == [
        0,
        10_000 - TRANSITION_MS,
        18_000 - 2 * TRANSITION_MS,
    ]


def test_letterboxed_layout_puts_captions_under_the_picture_and_hook_above():
    layout = caption_layout(LANDSCAPE, "blur")
    picture_bottom = (FRAME_H + 608) // 2
    baseline = FRAME_H - layout.caption_margin_v
    assert picture_bottom < baseline <= FRAME_H - SAFE_BOTTOM
    assert SAFE_TOP < layout.hook_center_y < (FRAME_H - 608) // 2


def test_full_bleed_layout_respects_bottom_safe_zone():
    for layout in (caption_layout(VERTICAL, "blur"), caption_layout(LANDSCAPE, "crop")):
        assert layout.caption_margin_v >= SAFE_BOTTOM


def test_top_layout_keeps_text_in_and_above_the_picture_and_leaves_the_rest_plain():
    layout = caption_layout(LANDSCAPE, "top")
    picture_bottom = TOP_PICTURE_Y + 608
    baseline = FRAME_H - layout.caption_margin_v
    assert TOP_PICTURE_Y < baseline < picture_bottom
    assert SAFE_TOP < layout.hook_center_y < TOP_PICTURE_Y
    graph = build_video_graph(
        LANDSCAPE, [10_000], resolve_options(RenderOptions(reframe="top")), [], None
    )
    assert f"pad=1080:1920:(ow-iw)/2:{TOP_PICTURE_Y}" in graph and "boxblur" not in graph
    # a vertical source has nothing to put on top of: it is cover-cropped as before
    assert "pad=" not in build_video_graph(
        VERTICAL, [10_000], resolve_options(RenderOptions(reframe="top")), [], None
    )


def test_graph_uses_blur_fill_for_landscape_and_cover_for_vertical():
    opts = resolve_options(RenderOptions(style="none"))
    assert "boxblur" in build_video_graph(LANDSCAPE, [10_000], opts, [], None)
    assert "boxblur" not in build_video_graph(VERTICAL, [10_000], opts, [], None)


def test_graph_crossfades_multi_segment_clips_and_burns_ass_last():
    opts = resolve_options(RenderOptions(style="clean"))
    graph = build_video_graph(LANDSCAPE, [10_000, 6_000], opts, [4_000], "captions.ass")
    assert "xfade=transition=fade" in graph
    assert graph.index("eval=frame") < graph.index("ass=captions.ass")
    assert graph.endswith("[vout]")


def test_rotated_phone_video_is_treated_as_vertical():
    probe = {
        "streams": [
            {
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "30/1",
                "side_data_list": [{"rotation": -90}],
            }
        ]
    }
    assert source_video_from_probe(probe).is_vertical


def _sidecar(title: str = "a <bad> title") -> RenderSidecar:
    return RenderSidecar(
        clip_id="clip_01",
        video="clip_01.mp4",
        source="x.mp4",
        segments=[Segment(start_ms=0, end_ms=30_000)],
        duration_ms=30_000,
        title=title,
        hook_text=None,
        options=resolve_options(RenderOptions()),
        caption_words=0,
        emphasis_words=[],
        sfx_events=[],
        profanity_masked=0,
        loudness=LoudnessReport(integrated_lufs=-14, true_peak_db=-1.5, lra=3),
        width=1080,
        height=1920,
        render_wall_ms=1,
    )


def test_publish_metadata_strips_characters_youtube_rejects():
    meta = clip_metadata(_sidecar(), ["podcast"])
    assert "<" not in meta["title"] and ">" not in meta["description"]
    assert meta["tags"] == ["podcast"]


def test_publish_is_a_dry_run_by_default(tmp_path: Path):
    (plan,) = plan_publish(
        [_sidecar()], tmp_path, tmp_path / "pub", ["youtube-shorts"], "private", []
    )
    assert "--upload" not in plan.command and "--yes" not in plan.command
    assert plan.command[plan.command.index("--mode") + 1] == "same-format"
    assert (tmp_path / "pub" / "clip_01" / "metadata.json").is_file()


def test_live_publish_needs_explicit_yes_to_send(tmp_path: Path):
    (preview,) = plan_publish(
        [_sidecar()], tmp_path, tmp_path / "p", ["youtube-shorts"], "private", [], live=True
    )
    assert "--upload" in preview.command and "--yes" not in preview.command
    (send,) = plan_publish(
        [_sidecar()],
        tmp_path,
        tmp_path / "p",
        ["youtube-shorts"],
        "private",
        [],
        live=True,
        confirmed=True,
    )
    assert "--yes" in send.command
