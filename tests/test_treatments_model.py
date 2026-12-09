"""Tests for the opt-in hook-treatments plan model, validation, and frame windows."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from yap_studio.errors import InputError, ValidationError
from yap_studio.matte.composite import PLACEMENTS
from yap_studio.treatments import (
    DEFAULT_ACCENT_COLOR,
    DEFAULT_BEHIND_WORDS_Y,
    DEFAULT_BOX_FONT,
    DEFAULT_CUTOUT_REVEAL_Y,
    DEFAULT_INK_COLOR,
    DEFAULT_LOOK,
    DEFAULT_REVEAL_FONT,
    DEFAULT_REVEAL_S,
    DEFAULT_SIZE_PX,
    DEFAULT_TEXT_BOX_Y,
    DEFAULT_TEXT_COLOR,
    DEFAULT_WORD_FONT,
    LOOKS,
    PLAN_SCHEMA,
    TREATMENTS,
    BehindWord,
    BehindWordsBeat,
    CutoutRevealBeat,
    LayerWindow,
    Plan,
    Style,
    TextBoxBeat,
    frame_windows,
    load_plan,
    parse_plan,
)


def _plan(*beats: dict[str, Any], style: dict[str, Any] | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {"schema": PLAN_SCHEMA, "beats": list(beats)}
    if style is not None:
        doc["style"] = style
    return doc


def _text_box(**overrides: Any) -> dict[str, Any]:
    beat: dict[str, Any] = {
        "id": "hook",
        "treatment": "text_box",
        "start_s": 0.0,
        "end_s": 8.0,
        "lines": ["2 clipboard tips", "you need"],
    }
    beat.update(overrides)
    return beat


def _behind_words(**overrides: Any) -> dict[str, Any]:
    beat: dict[str, Any] = {
        "id": "stat",
        "treatment": "behind_words",
        "end_s": 14.0,
        "words": [
            {"text": "90", "start_s": 12.3, "accent": True},
            {"text": "minutes", "start_s": 12.8},
        ],
    }
    beat.update(overrides)
    return beat


def _cutout_reveal(**overrides: Any) -> dict[str, Any]:
    beat: dict[str, Any] = {
        "id": "open",
        "treatment": "cutout_reveal",
        "start_s": 0.0,
        "end_s": 4.5,
        "lines": ["Stop", "organizing files"],
    }
    beat.update(overrides)
    return beat


def test_public_constants_and_empty_plan() -> None:
    assert PLAN_SCHEMA == "yap-studio/hook-treatments@1"
    assert TREATMENTS == ("text_box", "behind_words", "cutout_reveal")
    assert LOOKS == ("white_box", "black_box", "accent_box", "outline")

    plan = parse_plan({"schema": PLAN_SCHEMA, "beats": []})
    assert plan.beats == ()
    assert plan.style == Style(
        box_font=DEFAULT_BOX_FONT,
        word_font=DEFAULT_WORD_FONT,
        reveal_font=DEFAULT_REVEAL_FONT,
        ink_color=DEFAULT_INK_COLOR,
        text_color=DEFAULT_TEXT_COLOR,
        accent_color=DEFAULT_ACCENT_COLOR,
    )
    assert plan.style.box_font == "Avenir Next Demi Bold"
    assert plan.style.word_font == "Georgia"
    assert plan.style.reveal_font == "Avenir Next Demi Bold"
    assert plan.style.ink_color == "#0B0D0B"
    assert plan.style.text_color == "#FBFBFD"
    assert plan.style.accent_color == "#F7591F"
    assert frame_windows(plan, Fraction(30), 0) == ()
    assert frame_windows(plan, Fraction(30000, 1001), 300) == ()
    assert parse_plan(plan.to_dict()) == plan


def test_valid_text_box_defaults_and_options() -> None:
    minimal = parse_plan(_plan(_text_box()))
    beat = minimal.beats[0]
    assert isinstance(beat, TextBoxBeat)
    assert beat.id == "hook"
    assert beat.treatment == "text_box"
    assert beat.start_s == 0.0
    assert beat.end_s == 8.0
    assert beat.lines == ("2 clipboard tips", "you need")
    assert beat.look == DEFAULT_LOOK == "white_box"
    assert beat.y == DEFAULT_TEXT_BOX_Y == 300
    assert beat.size_px == DEFAULT_SIZE_PX == 58
    assert beat.line_starts_s is None
    assert parse_plan(minimal.to_dict()) == minimal

    for look in LOOKS:
        parsed = parse_plan(
            _plan(
                _text_box(
                    look=look,
                    y=0,
                    size_px=44,
                    start_s=1.0,
                    end_s=2.0,
                    lines=["don't", "use 2-step", '"quotes"'],
                    line_starts_s=[1.0, 1.0, 1.5],
                )
            )
        )
        assert isinstance(parsed.beats[0], TextBoxBeat)
        assert parsed.beats[0].look == look
        assert parsed.beats[0].line_starts_s == (1.0, 1.0, 1.5)
        assert parse_plan(parsed.to_dict()) == parsed

    upper = parse_plan(_plan(_text_box(size_px=80)))
    assert isinstance(upper.beats[0], TextBoxBeat)
    assert upper.beats[0].size_px == 80


def test_valid_behind_words_defaults_and_options() -> None:
    minimal = parse_plan(_plan(_behind_words()))
    beat = minimal.beats[0]
    assert isinstance(beat, BehindWordsBeat)
    assert beat.id == "stat"
    assert beat.treatment == "behind_words"
    assert beat.start_s == 12.3
    assert beat.end_s == 14.0
    assert beat.y == DEFAULT_BEHIND_WORDS_Y == 560
    assert beat.words == (
        BehindWord(text="90", start_s=12.3, accent=True, italic=False),
        BehindWord(text="minutes", start_s=12.8, accent=False, italic=False),
    )
    assert "start_s" not in beat.to_dict()
    assert parse_plan(minimal.to_dict()) == minimal

    # Six words, max 14 chars, exact 0.25 s intervals including float-sensitive 0.1 -> 0.35.
    six = parse_plan(
        _plan(
            _behind_words(
                y=420,
                end_s=1.6,
                words=[
                    {"text": "a" * 14, "start_s": 0.1, "italic": True},
                    {"text": "two", "start_s": 0.35},
                    {"text": "three", "start_s": 0.6, "accent": True, "italic": True},
                    {"text": "four", "start_s": 0.85},
                    {"text": "five", "start_s": 1.1},
                    {"text": "six", "start_s": 1.35},
                ],
            )
        )
    )
    assert isinstance(six.beats[0], BehindWordsBeat)
    assert six.beats[0].start_s == 0.1
    assert len(six.beats[0].words) == 6
    assert six.beats[0].words[0].italic is True
    assert parse_plan(six.to_dict()) == six


def test_valid_cutout_reveal_defaults_and_options() -> None:
    minimal = parse_plan(_plan(_cutout_reveal()))
    beat = minimal.beats[0]
    assert isinstance(beat, CutoutRevealBeat)
    assert beat.id == "open"
    assert beat.treatment == "cutout_reveal"
    assert beat.start_s == 0.0
    assert beat.end_s == 4.5
    assert beat.lines == ("Stop", "organizing files")
    assert beat.reveal_s == DEFAULT_REVEAL_S == 2.0
    assert beat.y == DEFAULT_CUTOUT_REVEAL_Y == 640
    assert parse_plan(minimal.to_dict()) == minimal

    # Boundary: 12 words across 3 lines, reveal_s = 0.5, duration = 1.0 (0.1 -> 1.1).
    edge = parse_plan(
        _plan(
            _cutout_reveal(
                start_s=0.1,
                end_s=1.2,
                reveal_s=0.6,
                y=560,
                lines=["one two three four", "five six seven eight", "nine ten eleven twelve"],
            )
        )
    )
    assert isinstance(edge.beats[0], CutoutRevealBeat)
    assert edge.beats[0].reveal_s == 0.6
    assert parse_plan(edge.to_dict()) == edge


def test_partial_style_and_lowercase_hex_colors() -> None:
    plan = parse_plan(
        _plan(
            _text_box(),
            style={"accent_color": "#abcdef", "box_font": "Inter Bold"},
        )
    )
    assert plan.style == Style(
        box_font="Inter Bold",
        word_font=DEFAULT_WORD_FONT,
        reveal_font=DEFAULT_REVEAL_FONT,
        ink_color=DEFAULT_INK_COLOR,
        text_color=DEFAULT_TEXT_COLOR,
        accent_color="#abcdef",
    )


def test_touching_and_unsorted_non_overlapping_beats_allowed() -> None:
    plan = parse_plan(
        _plan(
            _behind_words(id="late", end_s=14.0, words=[{"text": "90", "start_s": 12.0}]),
            _cutout_reveal(id="first", start_s=0.0, end_s=4.5, reveal_s=2.0),
            _text_box(id="second", start_s=4.5, end_s=12.0),
        )
    )
    assert [beat.id for beat in plan.beats] == ["late", "first", "second"]


def test_load_plan_roundtrip_and_file_errors(tmp_path: Path) -> None:
    payload = _plan(
        _cutout_reveal(id="open", start_s=0.0, end_s=4.5, reveal_s=2.0, y=560),
        _text_box(id="hook", start_s=4.5, end_s=10.0, line_starts_s=[4.5, 5.1]),
        _behind_words(id="stat", end_s=14.0),
        style={"accent_color": DEFAULT_ACCENT_COLOR},
    )
    path = tmp_path / "treatments.json"
    with pytest.raises(InputError, match="treatments.json"):
        load_plan(path)

    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_plan(path)
    assert loaded == parse_plan(payload)

    for bad_bytes in (b"not json", b"\xff\xfe"):
        path.write_bytes(bad_bytes)
        with pytest.raises(ValidationError, match="treatments.json"):
            load_plan(path)

    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValidationError) as caught:
        load_plan(path)
    assert caught.value.parameter == "plan.schema"


@pytest.mark.parametrize(
    ("document", "location"),
    [
        # Root & schema errors
        ([], "plan"),
        ("not a dict", "plan"),
        ({"beats": []}, "plan.schema"),
        ({"schema": 123, "beats": []}, "plan.schema"),
        ({"schema": "yap-studio/hook-treatments@2", "beats": []}, "plan.schema"),
        ({"schema": PLAN_SCHEMA}, "plan.beats"),
        ({"schema": PLAN_SCHEMA, "beats": {}}, "plan.beats"),
        ({"schema": PLAN_SCHEMA, "beats": [], "extra": 1}, "plan.extra"),
        ({"schema": PLAN_SCHEMA, "style": None, "beats": []}, "plan.style"),
        ({"schema": PLAN_SCHEMA, "style": [], "beats": []}, "plan.style"),
        # Style errors
        (_plan(style={"unknown": "x"}), "style.unknown"),
        (_plan(style={"box_font": ""}), "style.box_font"),
        (_plan(style={"box_font": "   "}), "style.box_font"),
        (_plan(style={"word_font": 12}), "style.word_font"),
        (_plan(style={"reveal_font": None}), "style.reveal_font"),
        (_plan(style={"ink_color": "#FFF"}), "style.ink_color"),
        (_plan(style={"ink_color": "0B0D0B"}), "style.ink_color"),
        (_plan(style={"text_color": "#FBFBFDFF"}), "style.text_color"),
        (_plan(style={"accent_color": "#GGGGGG"}), "style.accent_color"),
        (_plan(style={"accent_color": 123456}), "style.accent_color"),
        # Beat envelope errors
        (_plan("not a beat"), "beats[0]"),
        (_plan({"id": "a"}), "beats[0].treatment"),
        (_plan({"id": "a", "treatment": 1}), "beats[0].treatment"),
        (_plan({"id": "a", "treatment": "banner"}), "beats[0].treatment"),
        (_plan(_text_box(id="")), "beats[0].id"),
        (_plan(_text_box(id="   ")), "beats[0].id"),
        (_plan(_text_box(id=42)), "beats[0].id"),
        # Missing required keys on each beat kind
        (_plan({k: v for k, v in _text_box().items() if k != "id"}), "beats[0].id"),
        (_plan({k: v for k, v in _text_box().items() if k != "start_s"}), "beats[0].start_s"),
        (_plan({k: v for k, v in _text_box().items() if k != "end_s"}), "beats[0].end_s"),
        (_plan({k: v for k, v in _text_box().items() if k != "lines"}), "beats[0].lines"),
        (_plan({k: v for k, v in _behind_words().items() if k != "id"}), "beats[0].id"),
        (_plan({k: v for k, v in _behind_words().items() if k != "end_s"}), "beats[0].end_s"),
        (_plan({k: v for k, v in _behind_words().items() if k != "words"}), "beats[0].words"),
        (_plan(_behind_words(words=[{"start_s": 12.3}])), "beats[0].words[0].text"),
        (_plan(_behind_words(words=[{"text": "90"}])), "beats[0].words[0].start_s"),
        (_plan({k: v for k, v in _cutout_reveal().items() if k != "id"}), "beats[0].id"),
        (_plan({k: v for k, v in _cutout_reveal().items() if k != "start_s"}), "beats[0].start_s"),
        (_plan({k: v for k, v in _cutout_reveal().items() if k != "end_s"}), "beats[0].end_s"),
        (_plan({k: v for k, v in _cutout_reveal().items() if k != "lines"}), "beats[0].lines"),
        # Unknown keys on each beat kind (including start_s on behind_words)
        (_plan(_text_box(extra=True)), "beats[0].extra"),
        (_plan(_behind_words(start_s=12.0)), "beats[0].start_s"),
        (_plan(_behind_words(extra=1)), "beats[0].extra"),
        (
            _plan(_behind_words(words=[{"text": "90", "start_s": 12.3, "bold": True}])),
            "beats[0].words[0].bold",
        ),
        (_plan(_cutout_reveal(extra="nope")), "beats[0].extra"),
        # Bool as number & non-finite numbers
        (_plan(_text_box(start_s=True)), "beats[0].start_s"),
        (_plan(_text_box(end_s=False)), "beats[0].end_s"),
        (_plan(_text_box(start_s=float("nan"))), "beats[0].start_s"),
        (_plan(_text_box(end_s=float("inf"))), "beats[0].end_s"),
        (_plan(_text_box(start_s=-0.1)), "beats[0].start_s"),
        (_plan(_text_box(y=True)), "beats[0].y"),
        (_plan(_text_box(y=300.0)), "beats[0].y"),
        (_plan(_text_box(y=-1)), "beats[0].y"),
        (_plan(_text_box(size_px=True)), "beats[0].size_px"),
        (_plan(_text_box(size_px=58.0)), "beats[0].size_px"),
        (_plan(_text_box(line_starts_s=[False, 0.5])), "beats[0].line_starts_s[0]"),
        (_plan(_text_box(line_starts_s=[0.0, float("inf")])), "beats[0].line_starts_s[1]"),
        (_plan(_behind_words(end_s=True)), "beats[0].end_s"),
        (_plan(_behind_words(y=False)), "beats[0].y"),
        (
            _plan(_behind_words(words=[{"text": "90", "start_s": True}])),
            "beats[0].words[0].start_s",
        ),
        (
            _plan(_behind_words(words=[{"text": "90", "start_s": -0.5}])),
            "beats[0].words[0].start_s",
        ),
        (_plan(_cutout_reveal(reveal_s=True)), "beats[0].reveal_s"),
        (_plan(_cutout_reveal(reveal_s=float("nan"))), "beats[0].reveal_s"),
        (_plan(_cutout_reveal(start_s=-1.0)), "beats[0].start_s"),
        (_plan(_cutout_reveal(y=-5)), "beats[0].y"),
        # text_box specific rules
        (_plan(_text_box(start_s=2.0, end_s=2.0)), "beats[0].end_s"),
        (_plan(_text_box(start_s=2.0, end_s=2.99)), "beats[0].end_s"),
        (_plan(_text_box(size_px=43)), "beats[0].size_px"),
        (_plan(_text_box(size_px=81)), "beats[0].size_px"),
        (_plan(_text_box(look="red_box")), "beats[0].look"),
        (_plan(_text_box(look=1)), "beats[0].look"),
        (_plan(_text_box(lines=[])), "beats[0].lines"),
        (_plan(_text_box(lines=["a", "b", "c", "d"])), "beats[0].lines"),
        (_plan(_text_box(lines="not a list")), "beats[0].lines"),
        (_plan(_text_box(lines=["ok", ""])), "beats[0].lines[1]"),
        (_plan(_text_box(lines=["ok", "   "])), "beats[0].lines[1]"),
        (_plan(_text_box(lines=["ok", 99])), "beats[0].lines[1]"),
        (_plan(_text_box(line_starts_s=None)), "beats[0].line_starts_s"),
        (_plan(_text_box(line_starts_s=[0.0])), "beats[0].line_starts_s"),
        (_plan(_text_box(line_starts_s=[0.0, 1.0, 2.0])), "beats[0].line_starts_s"),
        (_plan(_text_box(line_starts_s=[0.1, 1.0])), "beats[0].line_starts_s[0]"),
        (
            _plan(_text_box(lines=["a", "b", "c"], line_starts_s=[0.0, 2.0, 1.5])),
            "beats[0].line_starts_s[2]",
        ),
        (_plan(_text_box(line_starts_s=[0.0, 8.0])), "beats[0].line_starts_s[1]"),
        (_plan(_text_box(line_starts_s=[0.0, 9.0])), "beats[0].line_starts_s[1]"),
        # behind_words specific rules
        (_plan(_behind_words(words=[])), "beats[0].words"),
        (
            _plan(
                _behind_words(
                    end_s=10.0,
                    words=[{"text": f"w{i}", "start_s": float(i)} for i in range(7)],
                )
            ),
            "beats[0].words",
        ),
        (_plan(_behind_words(words=["90"])), "beats[0].words[0]"),
        (_plan(_behind_words(words=[{"text": "", "start_s": 1.0}])), "beats[0].words[0].text"),
        (
            _plan(_behind_words(words=[{"text": "a" * 15, "start_s": 1.0}])),
            "beats[0].words[0].text",
        ),
        (
            _plan(_behind_words(words=[{"text": "two words", "start_s": 1.0}])),
            "beats[0].words[0].text",
        ),
        (
            _plan(_behind_words(words=[{"text": "tab\there", "start_s": 1.0}])),
            "beats[0].words[0].text",
        ),
        (
            _plan(_behind_words(words=[{"text": " lead", "start_s": 1.0}])),
            "beats[0].words[0].text",
        ),
        (
            _plan(
                _behind_words(
                    end_s=5.0,
                    words=[
                        {"text": "one", "start_s": 1.0},
                        {"text": "two", "start_s": 1.24},
                    ],
                )
            ),
            "beats[0].words[0]",
        ),
        (
            _plan(
                _behind_words(
                    end_s=1.24,
                    words=[{"text": "one", "start_s": 1.0}],
                )
            ),
            "beats[0].words[0]",
        ),
        (
            _plan(
                _behind_words(
                    end_s=5.0,
                    words=[
                        {"text": "one", "start_s": 1.0},
                        {"text": "two", "start_s": 1.0},
                    ],
                )
            ),
            "beats[0].words[1].start_s",
        ),
        (
            _plan(
                _behind_words(
                    end_s=5.0,
                    words=[
                        {"text": "one", "start_s": 2.0},
                        {"text": "two", "start_s": 1.5},
                    ],
                )
            ),
            "beats[0].words[1].start_s",
        ),
        (
            _plan(_behind_words(end_s=12.8)),
            "beats[0].end_s",
        ),
        (
            _plan(_behind_words(words=[{"text": "90", "start_s": 12.3, "accent": 1}])),
            "beats[0].words[0].accent",
        ),
        (
            _plan(_behind_words(words=[{"text": "90", "start_s": 12.3, "italic": "no"}])),
            "beats[0].words[0].italic",
        ),
        # cutout_reveal specific rules
        (_plan(_cutout_reveal(end_s=0.0)), "beats[0].end_s"),
        (_plan(_cutout_reveal(lines=[])), "beats[0].lines"),
        (_plan(_cutout_reveal(lines=["a", "b", "c", "d"])), "beats[0].lines"),
        (
            _plan(_cutout_reveal(lines=[" ".join(f"w{i}" for i in range(13))])),
            "beats[0].lines",
        ),
        (
            _plan(
                _cutout_reveal(
                    lines=["a b c d e", "f g h i j", "k l m"],
                )
            ),
            "beats[0].lines",
        ),
        (_plan(_cutout_reveal(reveal_s=0.49)), "beats[0].reveal_s"),
        (_plan(_cutout_reveal(start_s=0.0, end_s=2.49, reveal_s=2.0)), "beats[0].reveal_s"),
        (_plan(_cutout_reveal(start_s=0.0, end_s=2.4)), "beats[0].reveal_s"),
        # Cross-beat rules: duplicate id & overlapping beats
        (
            _plan(
                _text_box(id="dup", start_s=0.0, end_s=2.0),
                _cutout_reveal(id="dup", start_s=3.0, end_s=6.0),
            ),
            "beats[1].id",
        ),
        (
            _plan(
                _text_box(id="a", start_s=0.0, end_s=5.0),
                _cutout_reveal(id="b", start_s=4.9, end_s=8.0),
            ),
            "beats[1]",
        ),
        (
            _plan(
                _text_box(id="late", start_s=10.0, end_s=12.0),
                _cutout_reveal(id="first", start_s=0.0, end_s=5.0),
                _behind_words(id="clash", end_s=7.0, words=[{"text": "boom", "start_s": 4.5}]),
            ),
            "beats[2]",
        ),
    ],
)
def test_parse_plan_rejects_invalid_inputs(document: Any, location: str) -> None:
    with pytest.raises(ValidationError) as caught:
        parse_plan(document)
    assert caught.value.parameter == location


@pytest.mark.parametrize(
    "bad_char",
    ["\u2014", "\u2013", "\u2018", "\u2019", "\u201c", "\u201d"],
)
def test_rejects_dashes_and_curly_quotes_in_all_treatments(bad_char: str) -> None:
    cases = [
        (_plan(_text_box(lines=["clean", f"bad{bad_char}line"])), "beats[0].lines[1]"),
        (
            _plan(
                _behind_words(
                    end_s=5.0,
                    words=[
                        {"text": "ok", "start_s": 1.0},
                        {"text": f"a{bad_char}b", "start_s": 2.0},
                    ],
                )
            ),
            "beats[0].words[1].text",
        ),
        (_plan(_cutout_reveal(lines=[f"bad{bad_char}reveal"])), "beats[0].lines[0]"),
    ]
    for document, location in cases:
        with pytest.raises(ValidationError) as caught:
            parse_plan(document)
        assert caught.value.parameter == location


def test_frame_windows_at_30_fps() -> None:
    plan = parse_plan(
        _plan(
            _text_box(
                id="hook",
                start_s=0.0,
                end_s=3.0,
                lines=["Line one", "Line two"],
                line_starts_s=[0.0, 0.6],
            ),
            _text_box(
                id="flat",
                start_s=3.0,
                end_s=4.5,
                lines=["All", "at", "once"],
            ),
            _cutout_reveal(
                id="open",
                start_s=5.0,
                end_s=9.5,
                reveal_s=2.0,
                lines=["Stop", "organizing files"],
            ),
            _behind_words(
                id="stat",
                end_s=14.0,
                words=[
                    {"text": "90", "start_s": 12.3, "accent": True},
                    {"text": "minutes", "start_s": 12.8},
                ],
            ),
        )
    )
    windows = frame_windows(plan, Fraction(30, 1), total_frames=420)
    assert windows == (
        LayerWindow("hook", "hook/line0", 0, 90, "front"),
        LayerWindow("hook", "hook/line1", 18, 90, "front"),
        LayerWindow("flat", "flat/line0", 90, 135, "front"),
        LayerWindow("flat", "flat/line1", 90, 135, "front"),
        LayerWindow("flat", "flat/line2", 90, 135, "front"),
        LayerWindow("open", "open/text", 150, 210, "front"),
        LayerWindow("open", "open/text", 210, 285, "behind_head"),
        LayerWindow("stat", "stat/word0", 369, 384, "behind_head"),
        LayerWindow("stat", "stat/word1", 384, 420, "behind_head"),
    )
    assert all(w.placement in PLACEMENTS for w in windows)


def test_frame_windows_at_30000_1001_fps() -> None:
    fps = Fraction(30000, 1001)
    plan = parse_plan(
        _plan(
            _text_box(
                id="hook",
                start_s=0.0,
                end_s=1.001,
                lines=["Exact", "NTSC"],
                line_starts_s=[0.0, 0.5005],
            ),
            _cutout_reveal(
                id="open",
                start_s=1.001,
                end_s=4.5,
                reveal_s=2.0,
                lines=["Stop", "organizing files"],
            ),
            _behind_words(
                id="stat",
                end_s=14.0,
                words=[
                    {"text": "90", "start_s": 12.3},
                    {"text": "minutes", "start_s": 12.8},
                ],
            ),
        )
    )
    windows = frame_windows(plan, fps, total_frames=420)
    assert windows == (
        LayerWindow("hook", "hook/line0", 0, 30, "front"),
        LayerWindow("hook", "hook/line1", 15, 30, "front"),
        LayerWindow("open", "open/text", 30, 90, "front"),
        LayerWindow("open", "open/text", 90, 135, "behind_head"),
        LayerWindow("stat", "stat/word0", 369, 384, "behind_head"),
        LayerWindow("stat", "stat/word1", 384, 420, "behind_head"),
    )
    # Check non-integer reveal split at 30000/1001: 1.0 + 2.0 = 3.0 -> round(90000/1001) = 90;
    # 0.5 + 0.7 = 1.2 -> round(36000/1001) = 36; 1.9 -> round(57000/1001) = 57.
    split_plan = parse_plan(
        _plan(_cutout_reveal(id="split", start_s=0.5, end_s=1.9, reveal_s=0.7))
    )
    assert frame_windows(split_plan, fps, total_frames=60) == (
        LayerWindow("split", "split/text", 15, 36, "front"),
        LayerWindow("split", "split/text", 36, 57, "behind_head"),
    )


def test_frame_windows_refuses_past_total_frames() -> None:
    for beat, beat_id in (
        (_text_box(id="hook", start_s=0.0, end_s=2.0), "hook"),
        (_behind_words(id="stat", end_s=2.0, words=[{"text": "90", "start_s": 1.0}]), "stat"),
        (_cutout_reveal(id="open", start_s=0.0, end_s=2.0, reveal_s=1.0), "open"),
    ):
        plan = parse_plan(_plan(beat))
        # Exact fit at total_frames=60 succeeds (half-open [..., 60)).
        assert frame_windows(plan, Fraction(30), total_frames=60)
        # One frame short fails and names the beat.
        with pytest.raises(ValidationError, match=beat_id) as caught:
            frame_windows(plan, Fraction(30), total_frames=59)
        assert caught.value.parameter == "beats[0]"


def test_frame_windows_refuses_empty_window_after_rounding() -> None:
    stagger = parse_plan(
        _plan(
            _text_box(
                id="hook",
                start_s=0.0,
                end_s=1.0,
                lines=["first", "second"],
                line_starts_s=[0.0, 0.99],
            )
        )
    )
    with pytest.raises(ValidationError, match="hook") as caught:
        frame_windows(stagger, Fraction(30), total_frames=100)
    assert caught.value.parameter == "beats[0]"

    words = parse_plan(
        _plan(
            _behind_words(
                id="stat",
                end_s=2.0,
                words=[
                    {"text": "one", "start_s": 0.0},
                    {"text": "two", "start_s": 0.3},
                ],
            )
        )
    )
    with pytest.raises(ValidationError, match="stat") as caught:
        frame_windows(words, Fraction(1), total_frames=10)
    assert caught.value.parameter == "beats[0]"

    reveal = parse_plan(_plan(_cutout_reveal(id="open", start_s=0.0, end_s=2.0, reveal_s=0.5)))
    with pytest.raises(ValidationError, match="open") as caught:
        frame_windows(reveal, Fraction(1, 2), total_frames=10)
    assert caught.value.parameter == "beats[0]"


def test_frame_windows_validates_arguments() -> None:
    empty = parse_plan(_plan())
    with pytest.raises(ValidationError) as caught:
        frame_windows("not a plan", Fraction(30), 10)  # type: ignore[arg-type]
    assert caught.value.parameter == "plan"

    for bad_fps in (30, 30.0, Fraction(0), Fraction(-30)):
        with pytest.raises(ValidationError) as caught:
            frame_windows(empty, bad_fps, 10)  # type: ignore[arg-type]
        assert caught.value.parameter == "fps"

    for bad_total in (-1, True, 10.0):
        with pytest.raises(ValidationError) as caught:
            frame_windows(empty, Fraction(30), bad_total)  # type: ignore[arg-type]
        assert caught.value.parameter == "total_frames"


def test_dataclasses_are_frozen_and_validate_direct_construction() -> None:
    style = Style()
    with pytest.raises(FrozenInstanceError):
        style.ink_color = "#FFFFFF"  # type: ignore[misc]

    with pytest.raises(ValidationError) as caught:
        Style(ink_color="black")
    assert caught.value.parameter == "style.ink_color"

    with pytest.raises(ValidationError):
        TextBoxBeat(id="a", start_s=0.0, end_s=0.5, lines=("short",))

    with pytest.raises(ValidationError):
        BehindWord(text="has space", start_s=0.0)

    with pytest.raises(ValidationError):
        BehindWordsBeat(id="b", end_s=1.0, words=())

    with pytest.raises(ValidationError):
        CutoutRevealBeat(id="c", start_s=0.0, end_s=2.0, lines=("hi",), reveal_s=1.8)

    with pytest.raises(ValidationError):
        LayerWindow("a", "a/line0", 10, 10, "front")

    with pytest.raises(ValidationError):
        LayerWindow("a", "a/line0", 0, 10, "sideways")  # type: ignore[arg-type]

    b1 = TextBoxBeat(id="a", start_s=0.0, end_s=2.0, lines=("hi",))
    b2 = CutoutRevealBeat(id="b", start_s=1.5, end_s=4.5, lines=("there",))
    with pytest.raises(ValidationError) as caught:
        Plan(beats=(b1, b2))
    assert caught.value.parameter == "beats[1]"
