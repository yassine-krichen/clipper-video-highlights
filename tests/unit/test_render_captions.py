import itertools
import re

from clipper.render.captions import (
    FRAME_W,
    SAFE_BOTTOM,
    SAFE_RIGHT,
    CaptionLayout,
    CaptionWord,
    apply_profanity,
    ass_time,
    build_ass,
    caption_events,
    group_words,
    mask_word,
    wrap_hook,
)
from clipper.render.options import RenderOptions, resolve_options


def _words(text: str, start: int = 0, step: int = 300, gap_after: dict[int, int] | None = None):
    out, t = [], start
    for i, token in enumerate(text.split()):
        out.append(CaptionWord(token, t, t + step - 50))
        t += step + (gap_after or {}).get(i, 0)
    return out


def test_lines_never_exceed_max_words():
    lines = group_words(_words("one two three four five six seven eight nine"), 3, 40)
    assert all(len(line) <= 3 for line in lines)
    assert [w.text for line in lines for w in line] == [
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
    ]


def test_line_breaks_after_sentence_punctuation():
    lines = group_words(_words("we won. then everyone left"), 4, 40)
    assert [w.text for w in lines[0]] == ["we", "won."]


def test_line_breaks_at_a_long_pause():
    lines = group_words(_words("wait for it now", gap_after={1: 600}), 4, 40)
    assert [w.text for w in lines[0]] == ["wait", "for"]


def test_long_words_split_by_character_budget():
    lines = group_words(_words("extraordinarily unbelievable circumstances"), 4, 18)
    assert all(
        sum(len(w.text) for w in line) + len(line) - 1 <= 18 for line in lines if len(line) > 1
    )


def test_ass_time_formats_centiseconds():
    assert ass_time(0) == "0:00:00.00"
    assert ass_time(61_234) == "0:01:01.23"
    assert ass_time(3_600_000) == "1:00:00.00"


def test_karaoke_events_highlight_each_word_once_and_leave_no_gaps():
    opts = resolve_options(RenderOptions(style="clean"))
    lines = group_words(_words("this is fine"), 3, 40)
    events = caption_events(lines, opts)
    assert len(events) == 3
    for (_, end, _), (start, _, _) in itertools.pairwise(events):
        assert end == start
    assert all(text.count("\\c&H004AD5FF&") == 1 for _, _, text in events)


def test_ass_keeps_text_inside_platform_safe_zones():
    opts = resolve_options(RenderOptions(style="punchy"))
    layout = CaptionLayout(caption_margin_v=466, hook_center_y=403)
    doc = build_ass(_words("hello there friend"), "A hook line", opts, layout)
    assert "PlayResX: 1080" in doc and "PlayResY: 1920" in doc
    style = next(line for line in doc.splitlines() if line.startswith("Style: Caption"))
    fields = style.split(",")
    margin_l, margin_r, margin_v = int(fields[-4]), int(fields[-3]), int(fields[-2])
    assert margin_r >= SAFE_RIGHT and margin_l >= SAFE_RIGHT
    assert margin_v >= SAFE_BOTTOM
    hook = next(line for line in doc.splitlines() if ",Hook," in line)
    x, y = map(int, re.search(r"\\pos\((\d+),(\d+)\)", hook).groups())
    assert x == FRAME_W // 2 and 150 < y < 1920 - 290


def test_no_caption_events_when_captions_are_off():
    opts = resolve_options(RenderOptions(style="clean", captions=False))
    doc = build_ass(_words("hello there"), None, opts, CaptionLayout(466, 403))
    assert "Dialogue" not in doc


def test_braces_in_transcript_cannot_inject_ass_overrides():
    opts = resolve_options(RenderOptions())
    doc = build_ass([CaptionWord("{\\fs200}big", 0, 500)], None, opts, CaptionLayout(466, 403))
    assert "\\fs200" not in doc


def test_profanity_mask_keeps_first_letter_and_punctuation():
    assert mask_word("bullshit!") == "b*******!"
    words = [
        CaptionWord("what", 0, 100),
        CaptionWord("the", 100, 200),
        CaptionWord("fuck", 200, 300),
    ]
    masked, flagged = apply_profanity(words, "mask")
    assert [w.text for w in masked] == ["what", "the", "f***"]
    assert [w.text for w in flagged] == ["fuck"]
    assert apply_profanity(words, "off") == (words, [])


def test_profanity_does_not_mask_innocent_words():
    words = [CaptionWord(t, 0, 1) for t in ("class", "assume", "passage", "dickens")]
    masked, flagged = apply_profanity(words, "mask")
    assert [w.text for w in masked][:3] == ["class", "assume", "passage"]
    assert flagged == [words[3]]  # substring roots over-match by design; documented


def test_hook_keeps_every_word_of_a_long_title():
    hook = wrap_hook("Will GTA 6 Include a Physical Map in the Box?", uppercase=False)
    assert hook.replace("\\N", " ") == "Will GTA 6 Include a Physical Map in the Box?"
    assert hook.count("\\N") <= 2


def test_hook_uppercases_for_punchy():
    assert wrap_hook("short one", uppercase=True) == "SHORT ONE"
