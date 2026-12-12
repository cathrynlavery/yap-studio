"""Per-video brief storage, approval state, text formatting, and memo transcription."""

from __future__ import annotations

import decimal
import json
import math
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from yap_studio import paths
from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.project.lock import project_lock
from yap_studio.project.model import Brief, ProjectFileError, parse_document

if TYPE_CHECKING:
    from yap_studio.transcript.backends import Backend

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


def status_need(root: Path) -> str | None:
    """Return the brief action needed before cutting, or None once approved."""
    quoted = shlex.quote(str(root))
    try:
        brief = load_brief(root)
    except ProjectFileError as exc:
        return f"fix {BRIEF_FILE}: {exc}, then yap-studio brief show {quoted}"
    if brief is None:
        return (
            "write the brief: ask the creator the brief questions (point, who it is for, hook, "
            f"ask, platform, length) or take a voice memo, then yap-studio brief set {quoted} ..."
        )
    if not brief.approved:
        return (
            f"approve the brief: show it to the creator (yap-studio brief show {quoted}), "
            f"then yap-studio brief approve {quoted}"
        )
    return None


def require_approved_brief(root: Path, *, allow: bool = False) -> None:
    """Block cutting or running when a brief exists but has not been approved."""
    brief = load_brief(root)
    if brief is None or brief.approved or allow:
        return
    quoted = shlex.quote(str(root))
    raise YapError(
        f"The brief (revision {brief.revision}) is not approved yet.",
        error_type="validation_error",
        code="brief_unapproved",
        suggested_action=(
            f"Show it to the creator and run yap-studio brief approve {quoted}, "
            "or add --allow-unapproved-brief to go on without approval."
        ),
    )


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


def _format_length(value: float) -> str:
    return format(decimal.Decimal(repr(float(value))), "f").removesuffix(".0")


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
        lines.append(f"Length: {_format_length(brief.length_s)} s")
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
    from yap_studio.transcript import shared
    from yap_studio.transcript.backends import resolve_backend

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


def _project_root(project: str) -> Path:
    try:
        root = Path(project).expanduser().resolve()
    except (OSError, ValueError) as exc:
        raise InputError(str(project), "no project.json here; run yap-studio init first") from exc
    if not (root / "project.json").is_file():
        raise InputError(str(project), "no project.json here; run yap-studio init first")
    return root


def _next_step(project: str, brief: Brief | None, missing: list[str]) -> str | None:
    quoted = shlex.quote(str(project))
    if brief is None:
        return (
            "Ask the creator the brief questions (point, who it is for, hook, ask, "
            f"platform, length) or take a voice memo, then yap-studio brief set {quoted} ..."
        )
    if missing:
        joined = ", ".join(missing)
        if brief.transcript:
            return (
                f"Fill {joined} from the transcript with yap-studio brief set {quoted}, "
                "then show the brief to the creator."
            )
        return f"Add {joined} with yap-studio brief set {quoted}."
    if not brief.approved:
        return f"Show the brief to the creator, then yap-studio brief approve {quoted}."
    return None


def _brief_result(project: str, brief: Brief | None, *, changed: bool) -> dict[str, Any]:
    missing = missing_fields(brief)
    return {
        "schema": "yap-studio/brief-result@1",
        "path": BRIEF_FILE,
        "brief": brief.to_dict() if brief is not None else None,
        "revision": brief.revision if brief is not None else None,
        "approved": brief.approved if brief is not None else False,
        "approved_at": brief.approved_at if brief is not None else None,
        "missing": missing,
        "changed": changed,
        "text": format_brief(brief) if brief is not None else "",
        "next": _next_step(project, brief, missing),
    }


def brief_show(project: str) -> dict:
    """Show a video's brief and what it still needs.

    Args:
        project: Path to the project folder containing project.json.
    """
    with paths.operation():
        root = _project_root(project)
        brief = load_brief(root)
        return _brief_result(project, brief, changed=False)


def brief_set(
    project: str,
    point: str | None = None,
    audience: str | None = None,
    hook: str | None = None,
    ask: str | None = None,
    platforms: list[str] | None = None,
    length_s: float | None = None,
    must_say: list[str] | None = None,
    notes: str | None = None,
    from_file: str | None = None,
    from_audio: str | None = None,
) -> dict:
    """Create or update a video's brief; any change bumps its revision and clears approval.

    Args:
        project: Path to the project folder containing project.json.
        point: Single clear takeaway the viewer should leave with.
        audience: Who the video is made for.
        hook: Opening hook that earns attention in the first seconds.
        ask: What the viewer should do after watching.
        platforms: Target platforms such as tiktok, reels, shorts, or youtube.
        length_s: Target finished length in seconds.
        must_say: Required lines or phrases the video must include.
        notes: Freeform notes or reminders for editing and pacing.
        from_file: Path to a readable brief text file to load fields from first.
        from_audio: Path to a voice memo audio file to transcribe into the brief.
    """
    with paths.operation():
        root = _project_root(project)
        changes: dict[str, Any] = {}
        if from_file is not None:
            try:
                file_text = Path(from_file).expanduser().read_text(encoding="utf-8")
            except (OSError, UnicodeError, ValueError) as exc:
                raise InputError(str(from_file), f"cannot read brief file: {exc}") from exc
            changes.update(parse_brief_text(file_text))
        if from_audio is not None:
            changes["transcript"] = transcribe_memo(Path(from_audio).expanduser())
        for key, value in (
            ("point", point),
            ("audience", audience),
            ("hook", hook),
            ("ask", ask),
            ("platforms", platforms),
            ("length_s", length_s),
            ("must_say", must_say),
            ("notes", notes),
        ):
            if value is not None:
                changes[key] = value
        if not changes:
            raise ValidationError("brief", "give at least one field, --from-file or --from-audio")
        brief, changed = update_brief(root, changes)
        return _brief_result(project, brief, changed=changed)


def brief_approve(project: str) -> dict:
    """Approve a video's brief after the creator agrees.

    Args:
        project: Path to the project folder containing project.json.
    """
    with paths.operation():
        root = _project_root(project)
        brief, changed = approve_brief(root)
        return _brief_result(project, brief, changed=changed)
