"""9:16 framing, zoom pushes and segment transitions as an ffmpeg filtergraph.

inputs are one ffmpeg input per segment (`[i:v]`), already cut with `-ss/-t`.
the graph ends in `[vout]`. text is drawn last so zoom never moves captions.
"""

from __future__ import annotations

from dataclasses import dataclass

from clipper.render.captions import FRAME_H, FRAME_W, SAFE_BOTTOM, SAFE_TOP, CaptionLayout
from clipper.render.options import ResolvedRenderOptions

TRANSITION_MS = 250
_VERTICAL_MAX_RATIO = 0.7  # w/h at or below this is treated as already vertical
_CAPTION_GAP_PX = 190  # caption baseline sits this far below a letterboxed video
_PUSH_ATTACK_S = 0.12
_PUSH_RELEASE_S = 1.1
# reframe "top": the picture starts here, under a band for the hook line; everything below it
# is a plain dark area (about 900 px for 16:9) where a facecam or reaction can go later
TOP_PICTURE_Y = 400
TOP_BACKGROUND = "0x101010"
_TOP_CAPTION_INSET_PX = 40  # captions sit inside the picture's bottom edge, off the clean area


@dataclass(frozen=True)
class SourceVideo:
    width: int  # after crop, if any
    height: int
    fps: float
    crop: str | None = None  # ffmpeg crop args that remove baked-in letterbox bars

    @property
    def is_vertical(self) -> bool:
        return self.width / self.height <= _VERTICAL_MAX_RATIO


def source_video_from_probe(probe: dict) -> SourceVideo:
    stream = next(s for s in probe["streams"] if s.get("codec_type") == "video")
    width, height = int(stream["width"]), int(stream["height"])
    rotation = 0
    for side in stream.get("side_data_list", []) or []:
        if "rotation" in side:
            rotation = int(side["rotation"])
    if abs(rotation) % 180 == 90:
        width, height = height, width
    num, _, den = str(stream.get("avg_frame_rate") or stream.get("r_frame_rate", "30/1")).partition(
        "/"
    )
    try:
        fps = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    if not 1 <= fps <= 120:
        fps = 30.0
    return SourceVideo(width, height, fps)


def output_fps(source: SourceVideo) -> str:
    """keep the source rate up to 60; xfade needs every segment on one rate."""
    if source.fps > 60.5:
        return "30"
    return f"{source.fps:.6f}".rstrip("0").rstrip(".")


def caption_layout(source: SourceVideo, reframe: str) -> CaptionLayout:
    """letterboxed (blur fill) video: captions just under the picture, hook in
    the band above it. full-bleed video: captions in the lower third."""
    if source.is_vertical or reframe == "crop":
        return CaptionLayout(caption_margin_v=470, hook_center_y=400)
    if reframe == "top":
        bottom = TOP_PICTURE_Y + _top_picture_height(source)
        return CaptionLayout(
            caption_margin_v=FRAME_H - (bottom - _TOP_CAPTION_INSET_PX),
            hook_center_y=(SAFE_TOP + TOP_PICTURE_Y) // 2 + 10,
        )
    fg_h = min(FRAME_H, round(FRAME_W * source.height / source.width))
    top = (FRAME_H - fg_h) // 2
    baseline = min(top + fg_h + _CAPTION_GAP_PX, FRAME_H - SAFE_BOTTOM - 60)
    hook_y = max(SAFE_TOP + 110, (SAFE_TOP + top) // 2 + 20)
    return CaptionLayout(caption_margin_v=FRAME_H - baseline, hook_center_y=hook_y)


def _top_picture_height(source: SourceVideo) -> int:
    """the picture's height in the top layout: full width, at most half the frame tall."""
    return min(FRAME_H // 2, round(FRAME_W * source.height / source.width / 2) * 2)


def _reframe_chain(source: SourceVideo, reframe: str, label_in: str, label_out: str) -> str:
    if reframe == "top" and not source.is_vertical:
        box_h = FRAME_H // 2
        return (
            f"[{label_in}]scale={FRAME_W}:{box_h}:force_original_aspect_ratio=decrease:force_divisible_by=2:"
            f"flags=lanczos,setsar=1,"
            f"pad={FRAME_W}:{FRAME_H}:(ow-iw)/2:{TOP_PICTURE_Y}:color={TOP_BACKGROUND}"
            f"[{label_out}]"
        )
    cover = (
        f"scale={FRAME_W}:{FRAME_H}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={FRAME_W}:{FRAME_H},setsar=1"
    )
    if source.is_vertical or reframe == "crop":
        return f"[{label_in}]{cover}[{label_out}]"
    # blur fill: a heavily blurred, slightly darkened copy fills the frame and
    # the whole picture sits on top. blurring at 1/5 size is far cheaper than
    # blurring at full size and looks the same once scaled up.
    return (
        f"[{label_in}]split[rf_bg][rf_fg];"
        f"[rf_bg]scale=216:384:force_original_aspect_ratio=increase,crop=216:384,"
        f"boxblur=6:2,scale={FRAME_W}:{FRAME_H}:flags=bicubic,"
        f"eq=brightness=-0.08:saturation=0.85[rf_bgb];"
        f"[rf_fg]scale={FRAME_W}:{FRAME_H}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"setsar=1[rf_fgs];"
        f"[rf_bgb][rf_fgs]overlay=(W-w)/2:(H-h)/2,setsar=1[{label_out}]"
    )


def zoom_expression(
    push_times_ms: list[int], strength: float, slow_push: float, total_ms: int
) -> str:
    """scale factor as an ffmpeg expression of t (seconds): a slow drift
    across the clip plus a quick ease-in push and a slow cosine release at
    each emphasis time."""
    total_s = max(total_ms / 1000, 0.001)
    terms = [f"1+{slow_push:.4f}*t/{total_s:.3f}"]
    for at_ms in push_times_ms:
        a = at_ms / 1000
        peak = a + _PUSH_ATTACK_S
        end = peak + _PUSH_RELEASE_S
        terms.append(
            f"{strength:.4f}*if(between(t,{a:.3f},{peak:.3f}),(t-{a:.3f})/{_PUSH_ATTACK_S},"
            f"if(between(t,{peak:.3f},{end:.3f}),0.5*(1+cos(PI*(t-{peak:.3f})/{_PUSH_RELEASE_S})),0))"
        )
    return "+".join(terms)


def build_video_graph(
    source: SourceVideo,
    segment_durations_ms: list[int],
    opts: ResolvedRenderOptions,
    push_times_ms: list[int],
    ass_filename: str | None,
) -> str:
    """the full -filter_complex for video. segment i is ffmpeg input i."""
    fps = output_fps(source)
    crop = f"crop={source.crop}," if source.crop else ""
    parts = [
        f"[{i}:v]setpts=PTS-STARTPTS,{crop}fps={fps},format=yuv420p,settb=AVTB[s{i}]"
        for i in range(len(segment_durations_ms))
    ]
    label = "s0"
    if len(segment_durations_ms) > 1:
        if opts.transitions:
            offset_ms = 0
            for i in range(1, len(segment_durations_ms)):
                offset_ms += segment_durations_ms[i - 1] - TRANSITION_MS
                parts.append(
                    f"[{label}][s{i}]xfade=transition=fade:duration={TRANSITION_MS / 1000:.3f}:"
                    f"offset={offset_ms / 1000:.3f}[x{i}]"
                )
                label = f"x{i}"
        else:
            inputs = "".join(f"[s{i}]" for i in range(len(segment_durations_ms)))
            parts.append(f"{inputs}concat=n={len(segment_durations_ms)}:v=1:a=0[xcat]")
            label = "xcat"
    parts.append(_reframe_chain(source, opts.reframe, label, "framed"))
    label = "framed"
    total_ms = output_duration_ms(segment_durations_ms, opts.transitions)
    if opts.zoom and (push_times_ms or opts.slow_push > 0):
        z = zoom_expression(push_times_ms, opts.zoom_strength, opts.slow_push, total_ms)
        parts.append(
            f"[{label}]scale=w='trunc({FRAME_W}*({z})/2)*2':h='trunc({FRAME_H}*({z})/2)*2':"
            f"eval=frame:flags=bicubic,crop={FRAME_W}:{FRAME_H},setsar=1[zoomed]"
        )
        label = "zoomed"
    tail = f"ass={ass_filename}:fontsdir=fonts," if ass_filename else ""
    parts.append(f"[{label}]{tail}format=yuv420p[vout]")
    return ";".join(parts)


def output_duration_ms(segment_durations_ms: list[int], transitions: bool) -> int:
    overlap = TRANSITION_MS * (len(segment_durations_ms) - 1) if transitions else 0
    return sum(segment_durations_ms) - overlap


def segment_output_starts_ms(segment_durations_ms: list[int], transitions: bool) -> list[int]:
    """where each segment begins on the output timeline (crossfades overlap)."""
    starts, cursor = [], 0
    for i, duration in enumerate(segment_durations_ms):
        starts.append(cursor)
        cursor += duration - (
            TRANSITION_MS if transitions and i + 1 < len(segment_durations_ms) else 0
        )
    return starts
