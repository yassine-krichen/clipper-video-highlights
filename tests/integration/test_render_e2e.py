"""real ffmpeg renders of a synthetic run over tests/fixtures/sample_3min.mp4
(no mocks, per spec section 13), plus `clipper go` stage control."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipper.render.options import RenderOptions
from clipper.render.render import measure_loudness
from clipper.render.run import render_run
from clipper.ui.wizard import GoChoices, go
from tests.unit.run_builder import FIXTURE_VIDEO, build_run


def _probe(path: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    return build_run(tmp_path_factory.mktemp("render") / "run")


@pytest.mark.parametrize("style", ["clean", "punchy", "none"])
def test_render_produces_publishable_vertical_clip(run_dir: Path, style: str, tmp_path: Path):
    (sidecar,) = render_run(
        run_dir,
        RenderOptions(style=style, profanity="bleep"),
        clip_ids=["clip_01"],
        out_dir=tmp_path,
    )
    video = tmp_path / "clip_01.mp4"
    info = _probe(video)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert (v["codec_name"], v["width"], v["height"], v["pix_fmt"]) == (
        "h264",
        1080,
        1920,
        "yuv420p",
    )
    assert (a["codec_name"], a["sample_rate"]) == ("aac", "48000")
    assert abs(float(info["format"]["duration"]) * 1000 - sidecar.duration_ms) < 150

    loud = measure_loudness(video)
    assert loud.integrated_lufs == pytest.approx(-14.0, abs=1.0)
    assert loud.true_peak_db <= -1.0
    assert json.loads((tmp_path / "clip_01.json").read_text())["clip_id"] == "clip_01"
    if style == "none":
        assert sidecar.sfx_events == [] and sidecar.caption_words == 0
    else:
        assert sidecar.caption_words > 0 and sidecar.hook_text


def test_already_vertical_source_renders_to_full_frame_1080x1920(tmp_path: Path):
    run = build_run(tmp_path / "run")
    vertical = tmp_path / "vertical.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-t",
            "70",
            "-i",
            str(FIXTURE_VIDEO),
            "-vf",
            "crop=270:480,scale=540:960",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(vertical),
        ],
        check=True,
    )
    data = json.loads((run / "input.json").read_text())
    data["source_path"] = str(vertical)
    (run / "input.json").write_text(json.dumps(data))
    (sidecar,) = render_run(
        run, RenderOptions(style="clean"), clip_ids=["alt_01"], out_dir=tmp_path / "o"
    )
    v = next(
        s for s in _probe(tmp_path / "o" / "alt_01.mp4")["streams"] if s["codec_type"] == "video"
    )
    assert (v["width"], v["height"]) == (1080, 1920)
    assert sidecar.duration_ms > 0


def test_top_reframe_leaves_a_plain_lower_area(run_dir: Path, tmp_path: Path):
    render_run(
        run_dir,
        RenderOptions(style="none", reframe="top"),
        clip_ids=["clip_01"],
        out_dir=tmp_path,
    )
    gray = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-ss", "2", "-i", str(tmp_path / "clip_01.mp4"),
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        capture_output=True,
        check=True,
    ).stdout  # fmt: skip
    frame = np.frombuffer(gray, dtype=np.uint8).reshape(1920, 1080)
    lower = frame[1100:1900]
    assert lower.std() < 2 and lower.mean() < 30  # plain dark area, no blur fill
    assert frame[450:950].std() > 10  # the picture is in the upper part


def test_render_by_count_fills_from_the_pool_after_selected_clips(run_dir: Path, tmp_path: Path):
    sidecars = render_run(run_dir, RenderOptions(style="none"), count=3, out_dir=tmp_path)
    assert [s.clip_id for s in sidecars] == ["clip_01", "clip_02", "alt_01"]


def test_go_stops_at_pick_without_rendering(tmp_path: Path):
    run = build_run(tmp_path / "run")
    code = go(str(run), GoChoices(until="pick", clips=2), interactive=False)
    assert code == 0
    assert (run / "ranked.json").is_file()
    report = (run / "report.html").read_text(encoding="utf-8")
    assert "clip_01" in report and "alt_01" in report
    assert not (run / "clips").exists()


def test_go_renders_by_default_without_input(tmp_path: Path):
    run = build_run(tmp_path / "run")
    code = go(str(run), GoChoices(clips=1, style="none"), interactive=False)
    assert code == 0
    assert (run / "report.html").is_file()
    assert sorted(p.name for p in (run / "clips").glob("*.mp4")) == ["clip_01.mp4"]


def test_go_render_stage_renders_requested_number_of_clips(tmp_path: Path):
    run = build_run(tmp_path / "run")
    code = go(str(run), GoChoices(until="render", clips=1, style="none"), interactive=False)
    assert code == 0
    assert sorted(p.name for p in (run / "clips").glob("*.mp4")) == ["clip_01.mp4"]
