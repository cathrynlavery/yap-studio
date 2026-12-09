"""Strict plan model, validation, and frame-window projection for hook treatments."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from yap_studio import paths
from yap_studio.errors import InputError, ValidationError
from yap_studio.matte.composite import PLACEMENTS, Placement
from yap_studio.matte.model import _field, _finite, _object

PLAN_SCHEMA = "yap-studio/hook-treatments@1"

Treatment = Literal["text_box", "behind_words", "cutout_reveal"]
TREATMENTS: tuple[Treatment, ...] = ("text_box", "behind_words", "cutout_reveal")

Look = Literal["white_box", "black_box", "accent_box", "outline"]
LOOKS: tuple[Look, ...] = ("white_box", "black_box", "accent_box", "outline")

DEFAULT_BOX_FONT = "Avenir Next Demi Bold"
DEFAULT_WORD_FONT = "Georgia"
DEFAULT_REVEAL_FONT = "Avenir Next Demi Bold"
DEFAULT_INK_COLOR = "#0B0D0B"
DEFAULT_TEXT_COLOR = "#FBFBFD"
DEFAULT_ACCENT_COLOR = "#F7591F"

DEFAULT_LOOK: Look = "white_box"
DEFAULT_TEXT_BOX_Y = 300
DEFAULT_SIZE_PX = 58
MIN_SIZE_PX = 44
MAX_SIZE_PX = 80
MIN_TEXT_BOX_DURATION_S = 1.0
MAX_TEXT_BOX_LINES = 3

DEFAULT_BEHIND_WORDS_Y = 560
MAX_BEHIND_WORDS = 6
MAX_BEHIND_WORD_CHARS = 14
MIN_BEHIND_WORD_DURATION_S = 0.25

DEFAULT_CUTOUT_REVEAL_Y = 640
DEFAULT_REVEAL_S = 2.0
MIN_REVEAL_S = 0.5
MIN_REVEAL_TAIL_S = 0.5
MAX_CUTOUT_REVEAL_LINES = 3
MAX_CUTOUT_REVEAL_WORDS = 12

_HEX_COLOR = re.compile(r"#[0-9A-Fa-f]{6}")
_FORBIDDEN_DASHES = ("\u2014", "\u2013")
_FORBIDDEN_CURLY_QUOTES = ("\u2018", "\u2019", "\u201c", "\u201d")

_PLAN_KEYS = frozenset({"schema", "style", "beats"})
_STYLE_KEYS = frozenset({
    "box_font", "word_font", "reveal_font", "ink_color", "text_color", "accent_color",
})
_TEXT_BOX_KEYS = frozenset({
    "id", "treatment", "start_s", "end_s", "lines", "look", "y", "size_px", "line_starts_s",
})
_BEHIND_WORDS_KEYS = frozenset({"id", "treatment", "end_s", "words", "y"})
_BEHIND_WORD_KEYS = frozenset({"text", "start_s", "accent", "italic"})
_CUTOUT_REVEAL_KEYS = frozenset({
    "id", "treatment", "start_s", "end_s", "lines", "reveal_s", "y",
})

_MIN_TEXT_BOX_DURATION = Fraction(1, 1)
_MIN_BEHIND_WORD_DURATION = Fraction(1, 4)
_MIN_REVEAL = Fraction(1, 2)
_MIN_REVEAL_TAIL = Fraction(1, 2)


def _exact(value: float) -> Fraction:
    return Fraction(str(value))


def _reject_unknown(obj: dict[str, Any], allowed: frozenset[str], location: str) -> None:
    for key in obj:
        if key not in allowed:
            raise ValidationError(f"{location}.{key}", "unknown field")


def _non_empty_str(value: Any, location: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValidationError(location, "expected a non-empty string")
    return value


def _check_copy_text(value: Any, location: str) -> str:
    text = _non_empty_str(value, location)
    if any(ch in text for ch in _FORBIDDEN_DASHES):
        raise ValidationError(location, "em and en dashes are not allowed")
    if any(ch in text for ch in _FORBIDDEN_CURLY_QUOTES):
        raise ValidationError(location, "curly quotes are not allowed")
    return text


def _check_color(value: Any, location: str) -> str:
    if type(value) is not str or _HEX_COLOR.fullmatch(value) is None:
        raise ValidationError(location, "expected a #RRGGBB color")
    return value


def _check_non_negative_int(value: Any, location: str) -> int:
    if type(value) is not int or value < 0:
        raise ValidationError(location, "expected an integer >= 0")
    return value


def _check_start_s(value: Any, location: str) -> float:
    seconds = _finite(value, location)
    if seconds < 0:
        raise ValidationError(location, "must be >= 0")
    return seconds


def _to_frame(seconds: float, fps: Fraction) -> int:
    return round(_exact(seconds) * fps)


@dataclass(frozen=True)
class Style:
    """Typography and palette defaults shared across hook treatments."""

    box_font: str = DEFAULT_BOX_FONT
    word_font: str = DEFAULT_WORD_FONT
    reveal_font: str = DEFAULT_REVEAL_FONT
    ink_color: str = DEFAULT_INK_COLOR
    text_color: str = DEFAULT_TEXT_COLOR
    accent_color: str = DEFAULT_ACCENT_COLOR

    def __post_init__(self) -> None:
        _validate_style(self, "style")

    def to_dict(self) -> dict[str, str]:
        """Return all style settings as JSON strings."""
        return {
            "box_font": self.box_font,
            "word_font": self.word_font,
            "reveal_font": self.reveal_font,
            "ink_color": self.ink_color,
            "text_color": self.text_color,
            "accent_color": self.accent_color,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Style:
        """Parse an optional-keys style object, rejecting unknown keys and bad colors."""
        obj = _object(data, "style")
        _reject_unknown(obj, _STYLE_KEYS, "style")
        return cls(
            box_font=(
                _field(obj, "box_font", str, "style") if "box_font" in obj else DEFAULT_BOX_FONT
            ),
            word_font=(
                _field(obj, "word_font", str, "style") if "word_font" in obj else DEFAULT_WORD_FONT
            ),
            reveal_font=(
                _field(obj, "reveal_font", str, "style")
                if "reveal_font" in obj
                else DEFAULT_REVEAL_FONT
            ),
            ink_color=(
                _field(obj, "ink_color", str, "style") if "ink_color" in obj else DEFAULT_INK_COLOR
            ),
            text_color=(
                _field(obj, "text_color", str, "style")
                if "text_color" in obj
                else DEFAULT_TEXT_COLOR
            ),
            accent_color=(
                _field(obj, "accent_color", str, "style")
                if "accent_color" in obj
                else DEFAULT_ACCENT_COLOR
            ),
        )


def _validate_style(style: Style, location: str) -> None:
    if not isinstance(style, Style):
        raise ValidationError(location, "expected a Style")
    for key in ("box_font", "word_font", "reveal_font"):
        _non_empty_str(getattr(style, key), f"{location}.{key}")
    for key in ("ink_color", "text_color", "accent_color"):
        _check_color(getattr(style, key), f"{location}.{key}")


@dataclass(frozen=True)
class TextBoxBeat:
    """Front-placed stacked headline lines, optionally staggered line by line."""

    id: str
    start_s: float
    end_s: float
    lines: tuple[str, ...]
    look: Look = DEFAULT_LOOK
    y: int = DEFAULT_TEXT_BOX_Y
    size_px: int = DEFAULT_SIZE_PX
    line_starts_s: tuple[float, ...] | None = None
    treatment: Literal["text_box"] = "text_box"

    def __post_init__(self) -> None:
        _validate_text_box_values(
            id=self.id,
            treatment=self.treatment,
            start_s=self.start_s,
            end_s=self.end_s,
            lines=self.lines,
            look=self.look,
            y=self.y,
            size_px=self.size_px,
            line_starts_s=self.line_starts_s,
            location="text_box",
        )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible fields for this text_box beat."""
        result: dict[str, Any] = {
            "id": self.id,
            "treatment": self.treatment,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "lines": list(self.lines),
            "look": self.look,
            "y": self.y,
            "size_px": self.size_px,
        }
        if self.line_starts_s is not None:
            result["line_starts_s"] = list(self.line_starts_s)
        return result


def _validate_text_box_values(
    *,
    id: Any,
    treatment: Any,
    start_s: Any,
    end_s: Any,
    lines: Any,
    look: Any,
    y: Any,
    size_px: Any,
    line_starts_s: Any,
    location: str,
) -> tuple[str, float, float, tuple[str, ...], Look, int, int, tuple[float, ...] | None]:
    beat_id = _non_empty_str(id, f"{location}.id")
    if treatment != "text_box":
        raise ValidationError(f"{location}.treatment", "expected text_box")
    start = _check_start_s(start_s, f"{location}.start_s")
    end = _finite(end_s, f"{location}.end_s")
    if _exact(end) <= _exact(start):
        raise ValidationError(f"{location}.end_s", "must be greater than start_s")
    if _exact(end) - _exact(start) < _MIN_TEXT_BOX_DURATION:
        raise ValidationError(
            f"{location}.end_s", f"text_box beat must be at least {MIN_TEXT_BOX_DURATION_S} s long"
        )
    if type(lines) is not tuple or not 1 <= len(lines) <= MAX_TEXT_BOX_LINES:
        raise ValidationError(f"{location}.lines", f"expected 1 to {MAX_TEXT_BOX_LINES} lines")
    checked_lines = tuple(
        _check_copy_text(line, f"{location}.lines[{i}]") for i, line in enumerate(lines)
    )
    if type(look) is not str or look not in LOOKS:
        raise ValidationError(f"{location}.look", f"expected one of {', '.join(LOOKS)}")
    checked_y = _check_non_negative_int(y, f"{location}.y")
    if type(size_px) is not int or not MIN_SIZE_PX <= size_px <= MAX_SIZE_PX:
        raise ValidationError(
            f"{location}.size_px", f"expected an integer between {MIN_SIZE_PX} and {MAX_SIZE_PX}"
        )
    checked_starts: tuple[float, ...] | None = None
    if line_starts_s is not None:
        if type(line_starts_s) is not tuple:
            raise ValidationError(f"{location}.line_starts_s", "expected a list of start times")
        if len(line_starts_s) != len(checked_lines):
            raise ValidationError(
                f"{location}.line_starts_s", "must have the same length as lines"
            )
        parsed_starts = tuple(
            _finite(value, f"{location}.line_starts_s[{i}]")
            for i, value in enumerate(line_starts_s)
        )
        if _exact(parsed_starts[0]) != _exact(start):
            raise ValidationError(f"{location}.line_starts_s[0]", "must equal start_s")
        for i, value in enumerate(parsed_starts):
            if i > 0 and _exact(value) < _exact(parsed_starts[i - 1]):
                raise ValidationError(f"{location}.line_starts_s[{i}]", "must be non-decreasing")
            if _exact(value) >= _exact(end):
                raise ValidationError(f"{location}.line_starts_s[{i}]", "must be less than end_s")
        checked_starts = parsed_starts
    return beat_id, start, end, checked_lines, look, checked_y, size_px, checked_starts


def _parse_text_box(obj: dict[str, Any], location: str) -> TextBoxBeat:
    _reject_unknown(obj, _TEXT_BOX_KEYS, location)
    raw_lines = _field(obj, "lines", list, location)
    raw_starts: tuple[Any, ...] | None = None
    if "line_starts_s" in obj:
        raw_starts = tuple(_field(obj, "line_starts_s", list, location))
    if "start_s" not in obj:
        raise ValidationError(f"{location}.start_s", "missing required key")
    if "end_s" not in obj:
        raise ValidationError(f"{location}.end_s", "missing required key")
    beat_id, start, end, lines, look, y, size_px, line_starts = _validate_text_box_values(
        id=_field(obj, "id", str, location),
        treatment=obj["treatment"],
        start_s=obj["start_s"],
        end_s=obj["end_s"],
        lines=tuple(raw_lines),
        look=_field(obj, "look", str, location) if "look" in obj else DEFAULT_LOOK,
        y=_field(obj, "y", int, location) if "y" in obj else DEFAULT_TEXT_BOX_Y,
        size_px=_field(obj, "size_px", int, location) if "size_px" in obj else DEFAULT_SIZE_PX,
        line_starts_s=raw_starts,
        location=location,
    )
    return TextBoxBeat(
        id=beat_id,
        start_s=start,
        end_s=end,
        lines=lines,
        look=look,
        y=y,
        size_px=size_px,
        line_starts_s=line_starts,
    )


@dataclass(frozen=True)
class BehindWord:
    """One timed word in a behind_words beat."""

    text: str
    start_s: float
    accent: bool = False
    italic: bool = False

    def __post_init__(self) -> None:
        _validate_behind_word_values(
            text=self.text,
            start_s=self.start_s,
            accent=self.accent,
            italic=self.italic,
            location="word",
        )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible fields for this timed word."""
        return {
            "text": self.text,
            "start_s": self.start_s,
            "accent": self.accent,
            "italic": self.italic,
        }


def _validate_behind_word_values(
    *,
    text: Any,
    start_s: Any,
    accent: Any,
    italic: Any,
    location: str,
) -> tuple[str, float, bool, bool]:
    checked_text = _check_copy_text(text, f"{location}.text")
    if any(ch.isspace() for ch in checked_text):
        raise ValidationError(f"{location}.text", "word must not contain whitespace")
    if not 1 <= len(checked_text) <= MAX_BEHIND_WORD_CHARS:
        raise ValidationError(
            f"{location}.text", f"expected 1 to {MAX_BEHIND_WORD_CHARS} characters"
        )
    checked_start = _check_start_s(start_s, f"{location}.start_s")
    if type(accent) is not bool:
        raise ValidationError(f"{location}.accent", "expected bool")
    if type(italic) is not bool:
        raise ValidationError(f"{location}.italic", "expected bool")
    return checked_text, checked_start, accent, italic


def _parse_behind_word(data: Any, location: str) -> BehindWord:
    obj = _object(data, location)
    _reject_unknown(obj, _BEHIND_WORD_KEYS, location)
    if "start_s" not in obj:
        raise ValidationError(f"{location}.start_s", "missing required key")
    text, start_s, accent, italic = _validate_behind_word_values(
        text=_field(obj, "text", str, location),
        start_s=obj["start_s"],
        accent=_field(obj, "accent", bool, location) if "accent" in obj else False,
        italic=_field(obj, "italic", bool, location) if "italic" in obj else False,
        location=location,
    )
    return BehindWord(text=text, start_s=start_s, accent=accent, italic=italic)


@dataclass(frozen=True)
class BehindWordsBeat:
    """Single words shown sequentially behind the speaker."""

    id: str
    end_s: float
    words: tuple[BehindWord, ...]
    y: int = DEFAULT_BEHIND_WORDS_Y
    treatment: Literal["behind_words"] = "behind_words"

    def __post_init__(self) -> None:
        _validate_behind_words_values(
            id=self.id,
            treatment=self.treatment,
            end_s=self.end_s,
            words=self.words,
            y=self.y,
            location="behind_words",
        )

    @property
    def start_s(self) -> float:
        """Start time of the beat, equal to the first word's start."""
        return self.words[0].start_s

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible fields for this behind_words beat."""
        return {
            "id": self.id,
            "treatment": self.treatment,
            "end_s": self.end_s,
            "y": self.y,
            "words": [word.to_dict() for word in self.words],
        }


def _validate_behind_words_values(
    *,
    id: Any,
    treatment: Any,
    end_s: Any,
    words: Any,
    y: Any,
    location: str,
) -> tuple[str, float, tuple[BehindWord, ...], int]:
    beat_id = _non_empty_str(id, f"{location}.id")
    if treatment != "behind_words":
        raise ValidationError(f"{location}.treatment", "expected behind_words")
    end = _finite(end_s, f"{location}.end_s")
    checked_y = _check_non_negative_int(y, f"{location}.y")
    if type(words) is not tuple or not 1 <= len(words) <= MAX_BEHIND_WORDS:
        raise ValidationError(f"{location}.words", f"expected 1 to {MAX_BEHIND_WORDS} words")
    for i, word in enumerate(words):
        if not isinstance(word, BehindWord):
            raise ValidationError(f"{location}.words[{i}]", "expected a BehindWord")
    for i in range(1, len(words)):
        if _exact(words[i].start_s) <= _exact(words[i - 1].start_s):
            raise ValidationError(
                f"{location}.words[{i}].start_s", "word start_s must be strictly increasing"
            )
    if _exact(end) <= _exact(words[-1].start_s):
        raise ValidationError(
            f"{location}.end_s", "must be greater than the last word's start_s"
        )
    for i, word in enumerate(words):
        word_end = words[i + 1].start_s if i + 1 < len(words) else end
        if _exact(word_end) - _exact(word.start_s) < _MIN_BEHIND_WORD_DURATION:
            raise ValidationError(
                f"{location}.words[{i}]",
                f"each word must stay on screen for at least {MIN_BEHIND_WORD_DURATION_S} s",
            )
    return beat_id, end, words, checked_y


def _parse_behind_words(obj: dict[str, Any], location: str) -> BehindWordsBeat:
    _reject_unknown(obj, _BEHIND_WORDS_KEYS, location)
    if "end_s" not in obj:
        raise ValidationError(f"{location}.end_s", "missing required key")
    raw_words = _field(obj, "words", list, location)
    if not 1 <= len(raw_words) <= MAX_BEHIND_WORDS:
        raise ValidationError(f"{location}.words", f"expected 1 to {MAX_BEHIND_WORDS} words")
    parsed_words = tuple(
        _parse_behind_word(item, f"{location}.words[{i}]") for i, item in enumerate(raw_words)
    )
    beat_id, end, words, y = _validate_behind_words_values(
        id=_field(obj, "id", str, location),
        treatment=obj["treatment"],
        end_s=obj["end_s"],
        words=parsed_words,
        y=_field(obj, "y", int, location) if "y" in obj else DEFAULT_BEHIND_WORDS_Y,
        location=location,
    )
    return BehindWordsBeat(id=beat_id, end_s=end, words=words, y=y)


@dataclass(frozen=True)
class CutoutRevealBeat:
    """Text shown in front of the speaker, then revealed behind the speaker."""

    id: str
    start_s: float
    end_s: float
    lines: tuple[str, ...]
    reveal_s: float = DEFAULT_REVEAL_S
    y: int = DEFAULT_CUTOUT_REVEAL_Y
    treatment: Literal["cutout_reveal"] = "cutout_reveal"

    def __post_init__(self) -> None:
        _validate_cutout_reveal_values(
            id=self.id,
            treatment=self.treatment,
            start_s=self.start_s,
            end_s=self.end_s,
            lines=self.lines,
            reveal_s=self.reveal_s,
            y=self.y,
            location="cutout_reveal",
        )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible fields for this cutout_reveal beat."""
        return {
            "id": self.id,
            "treatment": self.treatment,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "lines": list(self.lines),
            "reveal_s": self.reveal_s,
            "y": self.y,
        }


def _validate_cutout_reveal_values(
    *,
    id: Any,
    treatment: Any,
    start_s: Any,
    end_s: Any,
    lines: Any,
    reveal_s: Any,
    y: Any,
    location: str,
) -> tuple[str, float, float, tuple[str, ...], float, int]:
    beat_id = _non_empty_str(id, f"{location}.id")
    if treatment != "cutout_reveal":
        raise ValidationError(f"{location}.treatment", "expected cutout_reveal")
    start = _check_start_s(start_s, f"{location}.start_s")
    end = _finite(end_s, f"{location}.end_s")
    if _exact(end) <= _exact(start):
        raise ValidationError(f"{location}.end_s", "must be greater than start_s")
    if type(lines) is not tuple or not 1 <= len(lines) <= MAX_CUTOUT_REVEAL_LINES:
        raise ValidationError(
            f"{location}.lines", f"expected 1 to {MAX_CUTOUT_REVEAL_LINES} lines"
        )
    checked_lines = tuple(
        _check_copy_text(line, f"{location}.lines[{i}]") for i, line in enumerate(lines)
    )
    total_words = sum(len(line.split()) for line in checked_lines)
    if total_words > MAX_CUTOUT_REVEAL_WORDS:
        raise ValidationError(
            f"{location}.lines", f"expected at most {MAX_CUTOUT_REVEAL_WORDS} words across lines"
        )
    reveal = _finite(reveal_s, f"{location}.reveal_s")
    if _exact(reveal) < _MIN_REVEAL:
        raise ValidationError(f"{location}.reveal_s", f"must be at least {MIN_REVEAL_S} s")
    if _exact(end) - _exact(start) < _exact(reveal) + _MIN_REVEAL_TAIL:
        raise ValidationError(
            f"{location}.reveal_s",
            f"beat duration must be at least reveal_s + {MIN_REVEAL_TAIL_S} s",
        )
    checked_y = _check_non_negative_int(y, f"{location}.y")
    return beat_id, start, end, checked_lines, reveal, checked_y


def _parse_cutout_reveal(obj: dict[str, Any], location: str) -> CutoutRevealBeat:
    _reject_unknown(obj, _CUTOUT_REVEAL_KEYS, location)
    if "start_s" not in obj:
        raise ValidationError(f"{location}.start_s", "missing required key")
    if "end_s" not in obj:
        raise ValidationError(f"{location}.end_s", "missing required key")
    raw_lines = _field(obj, "lines", list, location)
    beat_id, start, end, lines, reveal_s, y = _validate_cutout_reveal_values(
        id=_field(obj, "id", str, location),
        treatment=obj["treatment"],
        start_s=obj["start_s"],
        end_s=obj["end_s"],
        lines=tuple(raw_lines),
        reveal_s=obj["reveal_s"] if "reveal_s" in obj else DEFAULT_REVEAL_S,
        y=_field(obj, "y", int, location) if "y" in obj else DEFAULT_CUTOUT_REVEAL_Y,
        location=location,
    )
    return CutoutRevealBeat(
        id=beat_id,
        start_s=start,
        end_s=end,
        lines=lines,
        reveal_s=reveal_s,
        y=y,
    )


Beat = TextBoxBeat | BehindWordsBeat | CutoutRevealBeat


@dataclass(frozen=True)
class Plan:
    """Validated hook-treatment plan document."""

    beats: tuple[Beat, ...] = ()
    style: Style = field(default_factory=Style)

    def __post_init__(self) -> None:
        _validate_style(self.style, "style")
        if type(self.beats) is not tuple:
            raise ValidationError("plan.beats", "expected a tuple of beats")
        seen_ids: set[str] = set()
        for index, beat in enumerate(self.beats):
            if not isinstance(beat, (TextBoxBeat, BehindWordsBeat, CutoutRevealBeat)):
                raise ValidationError(f"beats[{index}]", "expected a treatment beat")
            if beat.id in seen_ids:
                raise ValidationError(f"beats[{index}].id", "beat ids must be unique")
            seen_ids.add(beat.id)
        ordered = sorted(
            enumerate(self.beats),
            key=lambda item: (_exact(item[1].start_s), _exact(item[1].end_s), item[0]),
        )
        for (idx_a, beat_a), (idx_b, beat_b) in zip(ordered, ordered[1:], strict=False):
            if _exact(beat_b.start_s) < _exact(beat_a.end_s):
                later = max(idx_a, idx_b)
                earlier = min(idx_a, idx_b)
                raise ValidationError(
                    f"beats[{later}]",
                    f"beat {self.beats[later].id!r} overlaps beat {self.beats[earlier].id!r}",
                )

    def to_dict(self) -> dict[str, Any]:
        """Return the versioned hook-treatments plan document."""
        return {
            "schema": PLAN_SCHEMA,
            "style": self.style.to_dict(),
            "beats": [beat.to_dict() for beat in self.beats],
        }


def parse_plan(data: object) -> Plan:
    """Strictly parse and validate a hook-treatments plan mapping."""
    obj = _object(data, "plan")
    _reject_unknown(obj, _PLAN_KEYS, "plan")
    if _field(obj, "schema", str, "plan") != PLAN_SCHEMA:
        raise ValidationError("plan.schema", f"expected {PLAN_SCHEMA}")
    style = (
        Style.from_dict(_field(obj, "style", dict, "plan")) if "style" in obj else Style()
    )
    raw_beats = _field(obj, "beats", list, "plan")
    beats: list[Beat] = []
    for index, record in enumerate(raw_beats):
        location = f"beats[{index}]"
        beat_obj = _object(record, location)
        treatment = _field(beat_obj, "treatment", str, location)
        if treatment == "text_box":
            beats.append(_parse_text_box(beat_obj, location))
        elif treatment == "behind_words":
            beats.append(_parse_behind_words(beat_obj, location))
        elif treatment == "cutout_reveal":
            beats.append(_parse_cutout_reveal(beat_obj, location))
        else:
            raise ValidationError(
                f"{location}.treatment", f"expected one of {', '.join(TREATMENTS)}"
            )
    return Plan(beats=tuple(beats), style=style)


def load_plan(path: Path) -> Plan:
    """Read and validate a hook-treatments plan JSON file."""
    source = paths.validate_input(path)
    try:
        content = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise InputError(str(path), f"cannot read treatment plan JSON: {exc}") from exc
    except UnicodeError as exc:
        raise ValidationError(str(path), f"invalid treatment plan JSON: {exc}") from exc
    try:
        data = json.loads(content)
    except (ValueError, RecursionError) as exc:
        raise ValidationError(str(path), f"invalid treatment plan JSON: {exc}") from exc
    return parse_plan(data)


@dataclass(frozen=True)
class LayerWindow:
    """A half-open plate frame window [start_frame, end_frame) for one rendered layer."""

    beat_id: str
    layer_key: str
    start_frame: int
    end_frame: int
    placement: Placement

    def __post_init__(self) -> None:
        _non_empty_str(self.beat_id, "window.beat_id")
        _non_empty_str(self.layer_key, "window.layer_key")
        _check_non_negative_int(self.start_frame, "window.start_frame")
        if type(self.end_frame) is not int or self.end_frame <= self.start_frame:
            raise ValidationError("window.end_frame", "expected an integer > start_frame")
        if type(self.placement) is not str or self.placement not in PLACEMENTS:
            raise ValidationError("window.placement", f"expected one of {', '.join(PLACEMENTS)}")


def _make_window(
    beat_index: int,
    beat_id: str,
    layer_key: str,
    start_frame: int,
    end_frame: int,
    placement: Placement,
    total_frames: int,
    fps: Fraction,
) -> LayerWindow:
    location = f"beats[{beat_index}]"
    if end_frame <= start_frame:
        raise ValidationError(
            location,
            f"beat {beat_id!r} layer {layer_key!r} is empty after rounding at {fps} fps",
        )
    if end_frame > total_frames:
        raise ValidationError(
            location,
            f"beat {beat_id!r} layer {layer_key!r} ends at frame {end_frame}, "
            f"past total_frames ({total_frames})",
        )
    return LayerWindow(
        beat_id=beat_id,
        layer_key=layer_key,
        start_frame=start_frame,
        end_frame=end_frame,
        placement=placement,
    )


def frame_windows(
    plan: Plan,
    fps: Fraction,
    total_frames: int,
) -> tuple[LayerWindow, ...]:
    """Project plan beats into ordered half-open plate frame windows."""
    if not isinstance(plan, Plan):
        raise ValidationError("plan", "expected a Plan")
    if not isinstance(fps, Fraction) or fps <= 0:
        raise ValidationError("fps", "expected a positive Fraction")
    if type(total_frames) is not int or total_frames < 0:
        raise ValidationError("total_frames", "expected an integer >= 0")

    windows: list[LayerWindow] = []
    for beat_index, beat in enumerate(plan.beats):
        if isinstance(beat, TextBoxBeat):
            end_frame = _to_frame(beat.end_s, fps)
            starts = (
                beat.line_starts_s
                if beat.line_starts_s is not None
                else (beat.start_s,) * len(beat.lines)
            )
            for line_index, line_start in enumerate(starts):
                windows.append(
                    _make_window(
                        beat_index=beat_index,
                        beat_id=beat.id,
                        layer_key=f"{beat.id}/line{line_index}",
                        start_frame=_to_frame(line_start, fps),
                        end_frame=end_frame,
                        placement="front",
                        total_frames=total_frames,
                        fps=fps,
                    )
                )
        elif isinstance(beat, BehindWordsBeat):
            for word_index, word in enumerate(beat.words):
                next_s = (
                    beat.words[word_index + 1].start_s
                    if word_index + 1 < len(beat.words)
                    else beat.end_s
                )
                windows.append(
                    _make_window(
                        beat_index=beat_index,
                        beat_id=beat.id,
                        layer_key=f"{beat.id}/word{word_index}",
                        start_frame=_to_frame(word.start_s, fps),
                        end_frame=_to_frame(next_s, fps),
                        placement="behind_head",
                        total_frames=total_frames,
                        fps=fps,
                    )
                )
        else:
            start_frame = _to_frame(beat.start_s, fps)
            reveal_frame = round((_exact(beat.start_s) + _exact(beat.reveal_s)) * fps)
            end_frame = _to_frame(beat.end_s, fps)
            layer_key = f"{beat.id}/text"
            windows.append(
                _make_window(
                    beat_index=beat_index,
                    beat_id=beat.id,
                    layer_key=layer_key,
                    start_frame=start_frame,
                    end_frame=reveal_frame,
                    placement="front",
                    total_frames=total_frames,
                    fps=fps,
                )
            )
            windows.append(
                _make_window(
                    beat_index=beat_index,
                    beat_id=beat.id,
                    layer_key=layer_key,
                    start_frame=reveal_frame,
                    end_frame=end_frame,
                    placement="behind_head",
                    total_frames=total_frames,
                    fps=fps,
                )
            )
    return tuple(windows)
