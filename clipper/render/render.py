"""render one clip: accurate cut -> 9:16 frame -> zoom -> captions + hook ->
speech/sfx/music mix -> two-pass loudness -> h264/aac mp4 + sidecar json.

re-rendering never re-runs discovery: everything comes from the run
directory's selected.json / deduped.json and atoms.json (spec 4.12).
"""

from __future__ import annotations

import re
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from clipper.media.probe import probe_media
from clipper.render import sfx as sfx_mod
from clipper.render.captions import (
    CaptionWord,
    apply_profanity,
    build_ass,
    wrap_hook,
)
from clipper.render.layout import (
    TRANSITION_MS,
    SourceVideo,
    build_video_graph,
    caption_layout,
    output_duration_ms,
    segment_output_starts_ms,
    source_video_from_probe,
)
from clipper.render.options import ResolvedRenderOptions
from clipper.types import Segment, Word

_FONT_FILES = {
    "Segoe UI": ("segoeuib.ttf", "segoeui.ttf"),
    "Segoe UI Black": ("seguibl.ttf",),
}
_FALLBACK_FONT_FILES = ("arialbd.ttf", "DejaVuSans-Bold.ttf")
_FONT_DIRS = (
    Path("C:/Windows/Fonts"),
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/Library/Fonts"),
)
_MIN_EMPHASIS_LIFT_DB = 3.0
_MAX_WORD_MS = 1200
# loud function words are not emphasis; a push on "that" looks random.
_STOPWORDS = frozenset(
    [
        "the",
        "and",
        "that",
        "this",
        "there",
        "then",
        "than",
        "they",
        "them",
        "their",
        "what",
        "when",
        "where",
        "which",
        "with",
        "would",
        "could",
        "should",
        "have",
        "has",
        "had",
        "been",
        "being",
        "from",
        "into",
        "about",
        "after",
        "before",
        "because",
        "just",
        "like",
        "really",
        "very",
        "you",
        "your",
        "yours",
        "our",
        "ours",
        "its",
        "it's",
        "i'm",
        "you're",
        "we're",
        "they're",
        "don't",
        "can't",
        "was",
        "were",
        "are",
        "is",
        "not",
        "but",
        "for",
        "all",
        "any",
        "some",
        "out",
        "over",
        "also",
        "only",
        "even",
        "still",
        "going",
        "gonna",
        "know",
        "think",
        "yeah",
        "okay",
        "well",
        "right",
    ]
)
_TRUE_PEAK_LIMIT_DB = -1.0


class RenderError(Exception):
    """ffmpeg failed or the output did not meet the render contract."""


@dataclass(frozen=True)
class ClipToRender:
    id: str
    segments: list[Segment]
    title: str
    words: list[Word]  # source-timeline words inside the clip's atoms


class LoudnessReport(BaseModel):
    integrated_lufs: float
    true_peak_db: float
    lra: float


class RenderSidecar(BaseModel):
    clip_id: str
    video: str
    source: str
    segments: list[Segment]
    duration_ms: int
    title: str
    hook_text: str | None
    options: ResolvedRenderOptions
    caption_words: int
    emphasis_words: list[dict]
    sfx_events: list[dict]
    profanity_masked: int
    loudness: LoudnessReport
    width: int
    height: int
    render_wall_ms: int


def _run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-12:])
        raise RenderError(f"ffmpeg failed ({result.returncode}): {tail}")
    return result


def _find_font_files(font: str) -> list[Path]:
    for name in (*_FONT_FILES.get(font, ()), *_FALLBACK_FONT_FILES):
        for directory in _FONT_DIRS:
            if (directory / name).is_file():
                return [directory / name]
    return []


def detect_letterbox(source: Path, video: SourceVideo, segments: list[Segment]) -> SourceVideo:
    """films and movie channels often bake black bars into a 16:9 file. blur
    fill would then show black bands, so measure them with cropdetect over a
    few seconds of the clip and crop them off. small or implausible crops are
    ignored."""
    seg = segments[0]
    probe_s = min(6.0, (seg.end_ms - seg.start_ms) / 1000)
    start_s = seg.start_ms / 1000 + max(0.0, ((seg.end_ms - seg.start_ms) / 1000 - probe_s) / 2)
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-ss",
            f"{start_s:.3f}",
            "-t",
            f"{probe_s:.3f}",
            "-i",
            str(source),
            "-vf",
            "cropdetect=limit=24:round=2:reset=0",
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    found = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", result.stderr)
    if not found:
        return video
    w, h, x, y = (int(v) for v in found[-1])
    # cropdetect reports in coded (pre-rotation) pixels; skip rotated sources.
    if w > video.width or h > video.height:
        return video
    trims_enough = h <= video.height * 0.96 or w <= video.width * 0.96
    keeps_enough = w * h >= 0.5 * video.width * video.height
    if not (trims_enough and keeps_enough):
        return video
    return SourceVideo(width=w, height=h, fps=video.fps, crop=f"{w}:{h}:{x}:{y}")


def _segment_inputs(source: Path, segments: list[Segment]) -> list[str]:
    # -ss before -i is frame-accurate when transcoding (ffmpeg decodes from
    # the previous keyframe and discards), and fast on long sources.
    args: list[str] = []
    for seg in segments:
        args += [
            "-ss",
            f"{seg.start_ms / 1000:.3f}",
            "-t",
            f"{(seg.end_ms - seg.start_ms) / 1000:.3f}",
        ]
        args += ["-i", str(source)]
    return args


def _extract_speech(
    source: Path, segments: list[Segment], transitions: bool, out_wav: Path, total_ms: int
) -> None:
    n = len(segments)
    parts = [
        f"[{i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"asetpts=PTS-STARTPTS[a{i}]"
        for i in range(n)
    ]
    label = "a0"
    if n > 1:
        if transitions:
            for i in range(1, n):
                parts.append(f"[{label}][a{i}]acrossfade=d={TRANSITION_MS / 1000:.3f}[ax{i}]")
                label = f"ax{i}"
        else:
            parts.append("".join(f"[a{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1[acat]")
            label = "acat"
    fade_out_start = max(0.0, total_ms / 1000 - 0.12)
    parts.append(f"[{label}]afade=t=in:d=0.03,afade=t=out:st={fade_out_start:.3f}:d=0.12[aout]")
    _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-y",
            *_segment_inputs(source, segments),
            "-filter_complex",
            ";".join(parts),
            "-map",
            "[aout]",
            "-t",
            f"{total_ms / 1000:.3f}",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            str(out_wav),
        ]
    )


def to_output_words(
    words: list[Word], segments: list[Segment], transitions: bool
) -> list[CaptionWord]:
    """source-time words -> output-time words. a word belongs to the segment
    that contains its midpoint; words outside every segment are dropped."""
    durations = [s.end_ms - s.start_ms for s in segments]
    starts = segment_output_starts_ms(durations, transitions)
    total = output_duration_ms(durations, transitions)
    out = []
    for word in words:
        mid = (word.start_ms + word.end_ms) // 2
        for seg, out_start in zip(segments, starts, strict=True):
            if seg.start_ms <= mid < seg.end_ms:
                s = out_start + max(0, word.start_ms - seg.start_ms)
                e = out_start + min(seg.end_ms, word.end_ms) - seg.start_ms
                text = word.text.strip()
                # segment-interpolated timings can stretch one word over a long
                # noisy stretch; no spoken word lasts longer than this.
                e = min(e, s + _MAX_WORD_MS, total)
                if text and e > s:
                    out.append(CaptionWord(text, s, e))
                break
    return out


def pick_emphasis(
    words: list[CaptionWord], word_db: list[float], opts: ResolvedRenderOptions, total_ms: int
) -> list[CaptionWord]:
    """loud, content-bearing words, spaced at least `emphasis_every_ms`
    apart and clear of the hook card and the last second."""
    if not words:
        return []
    valid = [d for d in word_db if d > -90]
    if not valid:
        return []
    median = statistics.median(valid)
    pool = [
        (db, w)
        for w, db in zip(words, word_db, strict=True)
        if len(re.sub(r"[^a-zA-Z0-9]", "", w.text)) >= 3
        and re.sub(r"[^a-z']", "", w.text.lower()) not in _STOPWORDS
        and w.end_ms - w.start_ms >= 150
        and w.start_ms > opts.hook_ms + 400
        and w.start_ms < total_ms - 1000
        and db >= median + _MIN_EMPHASIS_LIFT_DB
    ]
    pool.sort(key=lambda item: (-item[0], item[1].start_ms))
    limit = max(0, total_ms // opts.emphasis_every_ms)
    chosen: list[CaptionWord] = []
    for _db, word in pool:
        if len(chosen) >= limit:
            break
        if all(abs(word.start_ms - c.start_ms) >= opts.emphasis_every_ms for c in chosen):
            chosen.append(word)
    return sorted(chosen, key=lambda w: w.start_ms)


def plan_sfx(
    opts: ResolvedRenderOptions,
    emphasis: list[CaptionWord],
    cut_times_ms: list[int],
    bleeps: list[CaptionWord],
    riser: bool,
) -> list[sfx_mod.SfxEvent]:
    events: list[sfx_mod.SfxEvent] = []
    if opts.sfx:
        if opts.hook_card:
            events.append(sfx_mod.SfxEvent("whoosh", 160, gain_db=-3.0))
        events += [sfx_mod.SfxEvent("whoosh", t, gain_db=-4.0) for t in cut_times_ms]
        if opts.sfx_pops:
            events += [sfx_mod.SfxEvent("pop", w.start_ms, gain_db=6.0) for w in emphasis]
        if riser:
            land = cut_times_ms[0] if cut_times_ms else (emphasis[0].start_ms if emphasis else None)
            if land is not None and land > 1600:
                events.append(sfx_mod.SfxEvent("riser", land, gain_db=-8.0))
    events += [
        sfx_mod.SfxEvent("beep", w.start_ms, gain_db=-6.0, length_ms=w.end_ms - w.start_ms)
        for w in bleeps
    ]
    return events


def measure_loudness(path: Path, audio_filter: str | None = None) -> LoudnessReport:
    """integrated loudness, true peak and lra of the first audio stream, via
    ffmpeg's ebur128 filter (the same meter platforms use), optionally after
    `audio_filter`."""
    chain = f"{audio_filter},ebur128=peak=true" if audio_filter else "ebur128=peak=true"
    result = _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            chain,
            "-f",
            "null",
            "-",
        ]
    )
    summary = result.stderr[result.stderr.rfind("Summary:") :]
    i_match = re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", summary)
    lra_match = re.search(r"LRA:\s+(-?[\d.]+) LU", summary)
    peak_match = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", summary)
    if not (i_match and peak_match):
        raise RenderError(f"could not read ebur128 summary for {path}")

    def _num(text: str) -> float:
        return -120.0 if text == "-inf" else float(text)

    return LoudnessReport(
        integrated_lufs=_num(i_match.group(1)),
        true_peak_db=_num(peak_match.group(1)),
        lra=float(lra_match.group(1)) if lra_match else 0.0,
    )


def _gain_and_limit(gain_db: float, true_peak_db: float) -> str:
    # alimiter only sees sample peaks; at 48 khz inter-sample peaks overshot
    # its ceiling by up to 2 db on real speech. limiting at 4x oversampling
    # catches them, and 0.4 db of margin covers the resample back down.
    limit = 10 ** ((true_peak_db - 0.4) / 20)
    return (
        f"volume={gain_db:.2f}dB,aresample=192000,"
        f"alimiter=limit={limit:.5f}:attack=5:release=60:level=false,aresample=48000"
    )


def loudness_filter(mix_wav: Path, opts: ResolvedRenderOptions) -> str:
    """a static gain to the target loudness followed by a look-ahead limiter
    at the true-peak ceiling. limiting removes a little loudness on peaky
    speech, so the gain is corrected on the measured result (up to three
    cheap audio-only passes). loudnorm's own fallback is a dynamic mode that
    landed 1-3 lu short on real clips."""
    first = measure_loudness(mix_wav)
    if first.integrated_lufs < -70:
        return "anull"  # silent mix: nothing to normalize
    gain_db = opts.target_lufs - first.integrated_lufs
    chain = _gain_and_limit(gain_db, opts.true_peak_db)
    for _ in range(3):
        result = measure_loudness(mix_wav, chain)
        shortfall = opts.target_lufs - result.integrated_lufs
        if abs(shortfall) <= 0.3:
            break
        gain_db += shortfall
        chain = _gain_and_limit(gain_db, opts.true_peak_db)
    return chain


def render_clip(
    source: Path,
    clip: ClipToRender,
    opts: ResolvedRenderOptions,
    out_dir: Path,
    riser: bool = False,
) -> RenderSidecar:
    """render one clip to `out_dir/<clip.id>.mp4` and write its sidecar json."""
    wall_start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    video_src = detect_letterbox(
        source, source_video_from_probe(probe_media(source)), clip.segments
    )
    durations = [s.end_ms - s.start_ms for s in clip.segments]
    multi = len(clip.segments) > 1
    transitions = opts.transitions and multi
    total_ms = output_duration_ms(durations, transitions)
    cut_times = segment_output_starts_ms(durations, transitions)[1:] if multi else []
    if transitions:
        cut_times = [t + TRANSITION_MS // 2 for t in cut_times]

    out_path = out_dir / f"{clip.id}.mp4"
    with tempfile.TemporaryDirectory(prefix=f"clipper_{clip.id}_") as tmp:
        work = Path(tmp)
        speech_wav = work / "speech.wav"
        _extract_speech(source, clip.segments, transitions, speech_wav, total_ms)
        speech = sfx_mod.read_wav(speech_wav)
        mono = speech.mean(axis=1)

        words = to_output_words(clip.words, clip.segments, transitions)
        caption_words, profane = apply_profanity(words, opts.profanity)
        word_db = sfx_mod.word_rms_db(mono, [(w.start_ms, w.end_ms) for w in words])
        emphasis = (
            pick_emphasis(words, word_db, opts, total_ms) if (opts.zoom or opts.sfx_pops) else []
        )
        bleeps = profane if opts.profanity == "bleep" else []
        events = plan_sfx(opts, emphasis, cut_times, bleeps, riser)

        music = None
        if opts.music_path:
            music_wav = work / "music.wav"
            _run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-y",
                    "-i",
                    opts.music_path,
                    "-vn",
                    "-ac",
                    "2",
                    "-ar",
                    "48000",
                    "-c:a",
                    "pcm_s16le",
                    "-t",
                    f"{total_ms / 1000 + 1:.3f}",
                    str(music_wav),
                ]
            )
            music = sfx_mod.loop_to(sfx_mod.read_wav(music_wav), len(speech))
        bus = sfx_mod.render_sfx_bus(events, total_ms) if events else None
        mixed = sfx_mod.mix(
            speech,
            bus,
            music,
            music_db=opts.music_db,
            mute_spans_ms=[(w.start_ms, w.end_ms) for w in bleeps],
        )
        mix_wav = work / "mix.wav"
        sfx_mod.write_wav(mix_wav, mixed)

        hook_text = (
            wrap_hook(clip.title, opts.hook_uppercase) if opts.hook_card and clip.title else None
        )
        ass_name = None
        if opts.captions or hook_text:
            layout = caption_layout(video_src, opts.reframe)
            (work / "captions.ass").write_text(
                build_ass(caption_words, hook_text, opts, layout), encoding="utf-8"
            )
            fonts = work / "fonts"
            fonts.mkdir()
            for font_file in _find_font_files(opts.caption_font):
                shutil.copy(font_file, fonts / font_file.name)
            ass_name = "captions.ass"

        push_times = [w.start_ms for w in emphasis] + cut_times
        graph = build_video_graph(video_src, durations, opts, sorted(push_times), ass_name)
        audio_index = len(clip.segments)
        graph += f";[{audio_index}:a]{loudness_filter(mix_wav, opts)},aresample=48000[aout]"
        tmp_out = work / "out.mp4"
        _run(
            [
                "ffmpeg",
                "-hide_banner",
                "-y",
                *_segment_inputs(source, clip.segments),
                "-i",
                str(mix_wav),
                "-filter_complex",
                graph,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-t",
                f"{total_ms / 1000:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-profile:v",
                "high",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-ar",
                "48000",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ],
            cwd=work,
        )
        loudness = measure_loudness(tmp_out)
        if loudness.true_peak_db > _TRUE_PEAK_LIMIT_DB:
            # aac encoding can push true peak up a little past the loudnorm
            # target; pull the whole track down by the overshoot and re-check.
            fixed = work / "out_tp.mp4"
            cut_db = loudness.true_peak_db - opts.true_peak_db
            _run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-y",
                    "-i",
                    str(tmp_out),
                    "-c:v",
                    "copy",
                    "-af",
                    f"volume=-{cut_db:.2f}dB",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "160k",
                    "-ar",
                    "48000",
                    "-movflags",
                    "+faststart",
                    str(fixed),
                ]
            )
            tmp_out = fixed
            loudness = measure_loudness(tmp_out)
        shutil.move(str(tmp_out), out_path)

    sidecar = RenderSidecar(
        clip_id=clip.id,
        video=out_path.name,
        source=str(source),
        segments=clip.segments,
        duration_ms=total_ms,
        title=clip.title,
        hook_text=hook_text.replace("\\N", " ") if hook_text else None,
        options=opts,
        caption_words=len(caption_words) if opts.captions else 0,
        emphasis_words=[{"text": w.text, "at_ms": w.start_ms} for w in emphasis],
        sfx_events=[{"kind": e.kind, "at_ms": e.at_ms, "gain_db": e.gain_db} for e in events],
        profanity_masked=len(profane),
        loudness=loudness,
        width=1080,
        height=1920,
        render_wall_ms=round((time.monotonic() - wall_start) * 1000),
    )
    (out_dir / f"{clip.id}.json").write_text(sidecar.model_dump_json(indent=2), encoding="utf-8")
    return sidecar


def speech_rms_profile(path: Path, window_ms: int = 100) -> np.ndarray:
    """rms (db) per window of a rendered file's audio, for envelope checks."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        _run(
            [
                "ffmpeg",
                "-hide_banner",
                "-y",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s16le",
                str(wav),
            ]
        )
        mono = sfx_mod.read_wav(wav)[:, 0]
    n = sfx_mod.SAMPLE_RATE * window_ms // 1000
    blocks = len(mono) // n
    frames = mono[: blocks * n].reshape(blocks, n)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-6))
