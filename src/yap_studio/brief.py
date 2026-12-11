"""Per-video brief storage, approval state, text formatting, and memo transcription."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from yap_studio import paths
from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.project.lock import project_lock
from yap_studio.project.model import Brief, ProjectFileError, parse_document
from yap_studio.transcript import shared
from yap_studio.transcript.backends import Backend, resolve_backend

BRIEF_FILE = "plans/brief.json"
CONTENT_FIELDS = (
    "point", "audience", "hook", "ask", "platforms", "length_s", "must_say", "notes",
)
APPROVAL_FIELDS = ("point", "audience", "hook", "ask", "platforms", "length_s")
_ALL_FIELDS = (*CONTENT_FIELDS, "transcript")
_COLLAPSED_TEXT = frozenset({"point", "audience", "hook", "ask"})
_STRIPPED_TEXT = frozenset({"notes", "transcript"})
_LIST_FIELDS = frozenset({"platforms", "must_say"})
_APPROVAL_LABELS = {
    "point": "point",
    "audience": "audience",
    "hook": "hook",
    "ask": "ask",
    "platforms": "platforms",
    "length_s": "target length",
}
_TEXT_LABELS = {
    "point": "point",
    "audience": "audience",
    "hook": "hook",
    "ask": "ask",
    "platforms": "platforms",
    "platform": "platforms",
    "length": "length_s",
    "must say": "must_say",
    "notes": "notes",
}
_SECONDS_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?$", re.IGNORECASE)
_CLOCK_RE = re.compile(r"^(\d+):(\d{2}(?:\.\d+)?)$")


def load_brief(root: Path) -> Brief | None:
    """Read plans/brief.json, or return None when the project has no brief yet."""
    target = Path(root) / BRIEF_FILE
    try:
        raw = target.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ProjectFileError(BRIEF_FILE, "$", f"cannot read JSON: {exc}") from exc
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ProjectFileError(BRIEF_FILE, "$", f"cannot read JSON: {exc}") from exc
    return cast(Brief, parse_document("brief", data, filename=BRIEF_FILE))


def missing_fields(brief: Brief | None) -> list[str]:
    """Return the approval-required fields that are still unset."""
    if brief is None:
        return list(APPROVAL_FIELDS)
    return [name for name in APPROVAL_FIELDS if not getattr(brief, name)]


def _normalize_field(key: str, value: Any) -> Any:
    if key in _COLLAPSED_TEXT:
        if not isinstance(value, str):
            raise ValidationError(key, "expected text")
        return " ".join(value.split()) or None
    if key in _STRIPPED_TEXT:
        if not isinstance(value, str):
            raise ValidationError(key, "expected text")
        return value.strip() or None
    if key in _LIST_FIELDS:
        if isinstance(value, str):
            if not value.strip():
                return ()
            raise ValidationError(key, "expected a list of strings")
        if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
            raise ValidationError(key, "expected a list of strings")
        items = []
        for item in value:
            if not isinstance(item, str):
                raise ValidationError(key, "expected a list of strings")
            collapsed = " ".join(item.split())
            if collapsed:
                items.append(collapsed)
        return tuple(items)
    if key == "length_s":
        if isinstance(value, str) and not value.strip():
            return None
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValidationError("length_s", "must be a number greater than 0")
        return value
    raise ValidationError(key, "unknown brief field")


def _write_brief(root: Path, brief: Brief) -> None:
    target = root / BRIEF_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(brief.to_dict(), indent=2, ensure_ascii=False) + "\n"
    paths.atomic_write_text(target, payload)


def update_brief(root: Path, changes: Mapping[str, Any]) -> tuple[Brief, bool]:
    """Apply validated changes under the project lock; bump revision and clear approval."""
    normalized: dict[str, Any] = {}
    for key, value in changes.items():
        if key not in _ALL_FIELDS:
            raise ValidationError(str(key), "unknown brief field")
        if value is not None:
            normalized[key] = _normalize_field(key, value)
    project_root = Path(root)
    with project_lock(project_root):
        existing = load_brief(project_root)
        values: dict[str, Any] = (
            {name: getattr(existing, name) for name in _ALL_FIELDS}
            if existing is not None
            else {name: (() if name in _LIST_FIELDS else None) for name in _ALL_FIELDS}
        )
        values.update(normalized)
        if existing is not None and all(
            values[name] == getattr(existing, name) for name in _ALL_FIELDS
        ):
            return existing, False
        revision = 1 if existing is None else existing.revision + 1
        candidate = Brief(revision=revision, approved_at=None, **values)
        validated = cast(Brief, parse_document("brief", candidate.to_dict(), filename=BRIEF_FILE))
        _write_brief(project_root, validated)
        return validated, True


def approve_brief(
    root: Path, *, now: Callable[[], datetime] | None = None
) -> tuple[Brief, bool]:
    """Approve a complete brief under the project lock without changing its revision."""
    project_root = Path(root)
    with project_lock(project_root):
        existing = load_brief(project_root)
        if existing is None:
            raise ValidationError("brief", "write the brief first: yap-studio brief set DIR ...")
        missing = missing_fields(existing)
        if missing:
            names = [_APPROVAL_LABELS[name] for name in missing]
            joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            raise ValidationError("brief", f"fill in {joined} before approving")
        if existing.approved:
            return existing, False
        stamp = now() if now is not None else datetime.now(UTC)
        stamp = stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)
        approved = replace(existing, approved_at=stamp.strftime("%Y-%m-%dT%H:%M:%SZ"))
        validated = cast(Brief, parse_document("brief", approved.to_dict(), filename=BRIEF_FILE))
        _write_brief(project_root, validated)
        return validated, True


def format_brief(brief: Brief) -> str:
    """Format the editable brief fields as human-readable text."""
    lines: list[str] = []
    for label, field in (
        ("Point", "point"),
        ("Audience", "audience"),
        ("Hook", "hook"),
        ("Ask", "ask"),
    ):
        value = getattr(brief, field)
        if value:
            lines.append(f"{label}: {value}")
    if brief.platforms:
        lines.append(f"Platforms: {', '.join(brief.platforms)}")
    if brief.length_s is not None:
        lines.append(f"Length: {brief.length_s:g} s")
    if brief.must_say:
        lines.append("Must say:")
        lines.extend(f"- {item}" for item in brief.must_say)
    if brief.notes:
        lines.append(f"Notes: {brief.notes}")
    return "\n".join(lines) + "\n" if lines else ""


def _parse_length(value: str, lineno: int) -> float:
    match = _SECONDS_RE.fullmatch(value)
    if match is not None:
        seconds = float(match.group(1))
    else:
        clock = _CLOCK_RE.fullmatch(value)
        if clock is None:
            raise ValidationError("file", f"line {lineno}: invalid length {value!r}")
        secs = float(clock.group(2))
        if secs >= 60:
            raise ValidationError("file", f"line {lineno}: invalid length {value!r}")
        seconds = int(clock.group(1)) * 60 + secs
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValidationError("file", f"line {lineno}: length must be greater than 0")
    return seconds


def parse_brief_text(text: str) -> dict[str, Any]:
    """Parse readable brief text into a partial update mapping."""
    lines = text.splitlines()
    result: dict[str, Any] = {}
    in_must_say = False
    for lineno, raw in enumerate(lines, 1):
        stripped = raw.strip()
        if not stripped:
            continue
        # Handle must-say bullets before label parsing so colons inside a line stay literal.
        if in_must_say and stripped.startswith("-"):
            item = " ".join(stripped[1:].split())
            if not item:
                raise ValidationError("file", f"line {lineno}: empty must-say line")
            result["must_say"].append(item)
            continue
        if ":" not in stripped:
            raise ValidationError("file", f"line {lineno}: unexpected line {stripped!r}")
        raw_label, _, rest = stripped.partition(":")
        label = " ".join(raw_label.lower().split())
        if label not in _TEXT_LABELS:
            raise ValidationError("file", f"line {lineno}: unknown label {raw_label.strip()!r}")
        field = _TEXT_LABELS[label]
        value = rest.strip()
        in_must_say = field == "must_say"
        if field == "notes":
            note_lines = ([value] if value else []) + lines[lineno:]
            result["notes"] = "\n".join(note_lines).strip()
            break
        if field == "must_say":
            items: list[str] = []
            if value:
                item = " ".join(value.removeprefix("-").split())
                if item:
                    items.append(item)
            result["must_say"] = items
        elif field == "platforms":
            result["platforms"] = [" ".join(part.split()) for part in value.split(",")
                                   if part.strip()]
        elif field == "length_s":
            result["length_s"] = _parse_length(value, lineno) if value else ""
        else:
            result[field] = " ".join(value.split())
    return result


def transcribe_memo(memo: Path, backend: Backend | None = None) -> str:
    """Transcribe a voice memo once through the shared content-addressed cache."""
    memo_path = Path(memo)
    if not memo_path.is_file():
        raise InputError(str(memo_path))
    engine = backend if backend is not None else resolve_backend("auto")
    if engine is None:
        raise YapError(
            "No speech engine is installed.",
            error_type="dependency_error",
            code="speech_missing",
            suggested_action=(
                "Run yap-studio speech download, then try again, or type the brief with "
                "yap-studio brief set."
            ),
        )
    results = shared.transcribe(
        engine, [shared.Request(shared.take_digest(memo_path), 0, memo_path)]
    )
    transcript = results[memo_path][0] if memo_path in results else None
    text = transcript.text.strip() if transcript is not None else ""
    if not text:
        raise ValidationError("from_audio", "no speech found in the memo")
    return text
