"""burned-in captions as an ass subtitle file rendered by libass (spec 4.12).

ffmpeg's drawtext is unusable on this box (no fontconfig config), and libass
renders antialiased text with real outlines, so captions are ass events, not
drawn frames. all times are output-timeline milliseconds.

frame is 1080x1920. tiktok/shorts ui covers the top 150px, the bottom 290px and
the right 150px; text is kept inside that safe area by margins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from clipper.render.options import ResolvedRenderOptions

FRAME_W = 1080
FRAME_H = 1920
SAFE_TOP = 150
SAFE_BOTTOM = 290
SAFE_RIGHT = 150
# symmetric side margins keep text centred while staying clear of the right ui.
SIDE_MARGIN = SAFE_RIGHT

_BREAK_GAP_MS = 350  # a pause this long starts a new caption line
_HOLD_GAP_MS = 400  # a line stays up across a gap shorter than this
_TAIL_MS = 250  # how long a line stays after its last word otherwise
_SENTENCE_PUNCT = (".", "?", "!", ",", ";", ":")

# white text, warm yellow active word. ass colours are &HAABBGGRR.
_WHITE = "&H00FFFFFF"
_ACCENT = "&H004AD5FF"  # #FFD54A
_OUTLINE = "&H00101010"
_SHADOW = "&H96000000"

# whole-word roots that are masked when they appear inside a token.
_PROFANE_ROOTS = ("fuck", "shit", "cunt", "bitch", "motherf", "bastard", "dick", "pussy")
_PROFANE_EXACT = {"ass", "asshole", "damn", "goddamn", "piss", "cock", "wanker", "twat", "slut"}


@dataclass(frozen=True)
class CaptionWord:
    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class CaptionLayout:
    """where text goes for a given reframe layout."""

    caption_margin_v: int  # distance from the frame bottom to the caption baseline
    hook_center_y: int


def _bare(token: str) -> str:
    return re.sub(r"[^a-z]", "", token.lower())


def is_profane(token: str) -> bool:
    bare = _bare(token)
    if not bare:
        return False
    return bare in _PROFANE_EXACT or any(root in bare for root in _PROFANE_ROOTS)


def mask_word(token: str) -> str:
    """keep the first letter and any surrounding punctuation: "bullshit!" -> "b*******!"."""
    letters = [i for i, ch in enumerate(token) if ch.isalpha()]
    if len(letters) < 2:
        return token
    chars = list(token)
    for i in letters[1:]:
        chars[i] = "*"
    return "".join(chars)


def apply_profanity(
    words: list[CaptionWord], mode: str
) -> tuple[list[CaptionWord], list[CaptionWord]]:
    """returns (caption words, profane words). `off` changes nothing and
    reports nothing; `mask` and `bleep` both mask the text, the caller bleeps."""
    if mode == "off":
        return words, []
    flagged = [w for w in words if is_profane(w.text)]
    masked = [
        CaptionWord(mask_word(w.text), w.start_ms, w.end_ms) if is_profane(w.text) else w
        for w in words
    ]
    return masked, flagged


def group_words(
    words: list[CaptionWord], max_words: int, max_chars: int
) -> list[list[CaptionWord]]:
    """phrase-aware lines of at most `max_words` words / `max_chars` chars.
    a line ends at punctuation or at a pause, so a line rarely spans two thoughts."""
    lines: list[list[CaptionWord]] = []
    current: list[CaptionWord] = []
    for i, word in enumerate(words):
        if current:
            chars = sum(len(w.text) for w in current) + len(current) + len(word.text)
            if len(current) >= max_words or chars > max_chars:
                lines.append(current)
                current = []
        current.append(word)
        next_word = words[i + 1] if i + 1 < len(words) else None
        ends_phrase = word.text.endswith(_SENTENCE_PUNCT)
        long_pause = next_word is not None and next_word.start_ms - word.end_ms >= _BREAK_GAP_MS
        if ends_phrase or long_pause:
            lines.append(current)
            current = []
    if current:
        lines.append(current)
    return _absorb_orphans(lines, max_words, max_chars)


def _absorb_orphans(
    lines: list[list[CaptionWord]], max_words: int, max_chars: int
) -> list[list[CaptionWord]]:
    """a lone trailing word ("it.") flashes by too fast to read; join it onto
    the previous line when that line has room and no long pause separates them."""
    out: list[list[CaptionWord]] = []
    for line in lines:
        if out and len(line) == 1:
            prev = out[-1]
            chars = sum(len(w.text) for w in prev) + len(prev) + len(line[0].text)
            gap = line[0].start_ms - prev[-1].end_ms
            if (
                len(prev) < max_words + 1
                and chars <= max_chars + 4
                and gap < _BREAK_GAP_MS
                and not prev[-1].text.endswith((".", "?", "!"))
            ):
                out[-1] = prev + line
                continue
        out.append(line)
    return out


def ass_time(ms: int) -> str:
    cs = max(0, round(ms / 10))
    hours, rem = divmod(cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    seconds, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{cs:02d}"


def _clean(text: str) -> str:
    # braces and backslashes would be read as ass override codes.
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def _line_windows(lines: list[list[CaptionWord]]) -> list[tuple[int, int]]:
    windows = []
    for i, line in enumerate(lines):
        start = line[0].start_ms
        end = line[-1].end_ms + _TAIL_MS
        if i + 1 < len(lines):
            next_start = lines[i + 1][0].start_ms
            end = (
                next_start if next_start - line[-1].end_ms < _HOLD_GAP_MS else min(end, next_start)
            )
        windows.append((start, max(end, start + 1)))
    return windows


def caption_events(
    lines: list[list[CaptionWord]], opts: ResolvedRenderOptions
) -> list[tuple[int, int, str]]:
    """one event per (line, active word): the line text with the word being
    spoken in the accent colour. consecutive events of a line share edges, so
    the line never blinks between words."""
    events: list[tuple[int, int, str]] = []
    for line, (line_start, line_end) in zip(lines, _line_windows(lines), strict=True):
        texts = [_clean(w.text.upper() if opts.caption_uppercase else w.text) for w in line]
        for i, word in enumerate(line):
            start = line_start if i == 0 else word.start_ms
            end = line[i + 1].start_ms if i + 1 < len(line) else line_end
            if end <= start:
                continue
            parts = [
                f"{{\\c{_ACCENT}&}}{t}{{\\c{_WHITE}&}}" if j == i else t
                for j, t in enumerate(texts)
            ]
            intro = ""
            if i == 0:
                intro = (
                    "{\\fscx90\\fscy90\\t(0,90,\\fscx100\\fscy100)}"
                    if opts.style == "punchy"
                    else "{\\fad(70,0)}"
                )
            events.append((start, end, intro + " ".join(parts)))
    return events


def wrap_hook(title: str, uppercase: bool, max_line_chars: int = 18, max_words: int = 14) -> str:
    """title -> up to three balanced lines joined with ass line breaks. words
    are never dropped mid-title unless it runs past `max_words`, and then the
    cut is marked with an ellipsis."""
    words = title.strip().split()
    if len(words) > max_words:
        words = words[:max_words] + ["…"]
    if not words:
        return ""
    if uppercase:
        words = [w.upper() for w in words]
    lines_needed = min(3, max(1, -(-len(" ".join(words)) // max_line_chars)))
    lines = _balanced_split(words, lines_needed)
    return "\\N".join(_clean(" ".join(line)) for line in lines)


def _balanced_split(words: list[str], parts: int) -> list[list[str]]:
    """split words into `parts` lines minimising the longest line."""
    if parts <= 1 or len(words) <= 1:
        return [words]
    best: list[list[str]] | None = None
    best_len = None
    for k in range(1, len(words) - parts + 2):
        head = [words[:k]]
        rest = _balanced_split(words[k:], parts - 1)
        longest = max(len(" ".join(line)) for line in head + rest)
        if best_len is None or longest < best_len:
            best, best_len = head + rest, longest
    return best or [words]


def build_ass(
    words: list[CaptionWord],
    hook_text: str | None,
    opts: ResolvedRenderOptions,
    layout: CaptionLayout,
) -> str:
    """the complete .ass document for one clip."""
    max_chars = 16 if opts.caption_uppercase else 18
    caption_lines = group_words(words, opts.caption_max_words, max_chars) if opts.captions else []
    hook_size = 70 if opts.style == "punchy" else 68
    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {FRAME_W}",
        f"PlayResY: {FRAME_H}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: Caption,{opts.caption_font},{opts.caption_size},{_WHITE},{_WHITE},{_OUTLINE},"
            f"{_SHADOW},-1,0,0,0,100,100,0,0,1,5,3,2,{SIDE_MARGIN},{SIDE_MARGIN},"
            f"{layout.caption_margin_v},1"
        ),
        # hook: same treatment as captions (white, dark outline, soft
        # shadow). per-line opaque boxes overlapped unevenly and looked cheap.
        (
            f"Style: Hook,{opts.caption_font},{hook_size},{_WHITE},{_WHITE},{_OUTLINE},"
            f"{_SHADOW},-1,0,0,0,100,100,0,0,1,5,3,5,{SIDE_MARGIN},{SIDE_MARGIN},0,1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    body = []
    if hook_text and opts.hook_card:
        intro = "{\\fscx94\\fscy94\\t(0,140,\\fscx100\\fscy100)}" if opts.style == "punchy" else ""
        body.append(
            f"Dialogue: 1,{ass_time(0)},{ass_time(opts.hook_ms)},Hook,,0,0,0,,"
            f"{{\\an5\\pos({FRAME_W // 2},{layout.hook_center_y})\\fad(120,260)}}{intro}{hook_text}"
        )
    for start, end, text in caption_events(caption_lines, opts):
        body.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Caption,,0,0,0,,{text}")
    return "\n".join(header + body) + "\n"
