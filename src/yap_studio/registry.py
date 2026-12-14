"""Operation registry and derived JSON parameter schemas."""

from __future__ import annotations

import inspect
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from yap_studio.brief import brief_approve, brief_set, brief_show
from yap_studio.covers.feed_library import discover
from yap_studio.disk import archive, disk, restore
from yap_studio.errors import ValidationError
from yap_studio.feedback.changes import changes_report
from yap_studio.feedback.release import version_mix, version_rollback
from yap_studio.media.usage import media_backfill, media_unused, media_used, media_where
from yap_studio.screen_blur.regions import blur_add, blur_drop, blur_list
from yap_studio.verify import verify

_EMPTY = inspect.Parameter.empty


def _json_scalar_type(annotation: Any) -> str:
    mapping = {str: "string", float: "number", int: "integer", bool: "boolean"}
    try:
        return mapping[annotation]
    except (KeyError, TypeError) as exc:
        raise TypeError(f"unsupported operation parameter type: {annotation!r}") from exc


def _type_details(annotation: Any) -> tuple[str, bool, tuple[Any, ...] | None, str | None]:
    origin = get_origin(annotation)
    args = get_args(annotation)
    nullable = False
    if origin in (Union, types.UnionType):
        non_null = tuple(item for item in args if item is not type(None))
        if len(non_null) != 1 or len(non_null) == len(args):
            raise TypeError(f"unsupported operation parameter type: {annotation!r}")
        annotation = non_null[0]
        origin = get_origin(annotation)
        args = get_args(annotation)
        nullable = True

    if origin is Literal:
        if not args:
            raise TypeError("operation Literal parameter must contain at least one value")
        json_type = _json_scalar_type(type(args[0]))
        if any(_json_scalar_type(type(value)) != json_type for value in args[1:]):
            raise TypeError(f"mixed JSON types in operation Literal: {annotation!r}")
        return json_type, nullable, tuple(args), None

    if origin is list:
        if args != (str,):
            raise TypeError(f"unsupported operation parameter type: {annotation!r}")
        return "array", nullable, None, "string"

    return _json_scalar_type(annotation), nullable, None, None


@dataclass(frozen=True)
class Param:
    """One operation parameter derived from a callable signature."""

    name: str
    json_type: str
    required: bool
    default: Any
    nullable: bool
    enum: tuple[Any, ...] | None
    items: str | None
    description: str

    def json_schema(self) -> dict:
        """Return this parameter as JSON Schema."""
        value_schema: dict[str, Any] = {"type": self.json_type}
        if self.enum is not None:
            value_schema["enum"] = list(self.enum)
        if self.items is not None:
            value_schema["items"] = {"type": self.items}

        if self.nullable:
            schema: dict[str, Any] = {
                "anyOf": [value_schema, {"type": "null"}],
                "description": self.description,
            }
        else:
            schema = {**value_schema, "description": self.description}
        if not self.required:
            schema["default"] = self.default
        return schema


@dataclass(frozen=True)
class Op:
    """A callable operation and all of its public metadata."""

    name: str
    fn: Callable[..., dict]
    summary: str
    side_effects: str
    excluded_params: frozenset[str] = frozenset()

    def params(self) -> list[Param]:
        """Derive operation parameters from the function signature and docstring."""
        signature = inspect.signature(self.fn)
        hints = get_type_hints(self.fn)
        descriptions = parse_args_block(inspect.getdoc(self.fn))
        result = []
        for name, parameter in signature.parameters.items():
            if name in self.excluded_params:
                continue
            if parameter.kind not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                raise TypeError(f"unsupported parameter kind for {name}: {parameter.kind}")
            if name not in hints:
                raise TypeError(f"operation parameter {name} has no type annotation")
            if name not in descriptions:
                raise ValueError(f"operation parameter {name} has no Args description")
            json_type, nullable, enum, items = _type_details(hints[name])
            result.append(
                Param(
                    name=name,
                    json_type=json_type,
                    required=parameter.default is _EMPTY,
                    default=parameter.default,
                    nullable=nullable,
                    enum=enum,
                    items=items,
                    description=descriptions[name],
                )
            )
        return result

    def input_schema(self) -> dict:
        """Return the complete JSON input schema for this operation."""
        params = self.params()
        return {
            "type": "object",
            "properties": {param.name: param.json_schema() for param in params},
            "required": [param.name for param in params if param.required],
            "additionalProperties": False,
        }

    def call(self, arguments: Mapping[str, Any]) -> dict:
        """Validate argument names, fill defaults, and call the operation."""
        params = self.params()
        allowed = {param.name for param in params}
        unknown = sorted(set(arguments) - allowed)
        if unknown:
            raise ValidationError("arguments", f"unknown parameter(s): {', '.join(unknown)}")

        values = {}
        for param in params:
            if param.name in arguments:
                values[param.name] = arguments[param.name]
            elif param.required:
                raise ValidationError(param.name, "is required")
            else:
                values[param.name] = param.default
        return self.fn(**values)


def parse_args_block(docstring: str | None) -> dict[str, str]:
    """Parse parameter descriptions from a Google-style ``Args:`` section."""
    if not docstring:
        return {}
    lines = inspect.cleandoc(docstring).splitlines()
    try:
        start = next(index for index, line in enumerate(lines) if line.strip() == "Args:")
    except StopIteration:
        return {}

    descriptions: dict[str, str] = {}
    current: str | None = None
    entry_indent = 0
    for line in lines[start + 1 :]:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            break
        stripped = line.strip()
        name, separator, description = stripped.partition(":")
        if separator and name.isidentifier():
            current = name
            entry_indent = indent
            descriptions[current] = description.strip()
        elif current is not None and indent > entry_indent:
            descriptions[current] = f"{descriptions[current]} {stripped}".strip()
    return descriptions


_VERIFY_DOC = inspect.getdoc(verify) or ""
_DISK_DOC = inspect.getdoc(disk) or ""
_ARCHIVE_DOC = inspect.getdoc(archive) or ""
_RESTORE_DOC = inspect.getdoc(restore) or ""
_CHANGES_DOC = inspect.getdoc(changes_report) or ""
_DISCOVER_DOC = inspect.getdoc(discover) or ""
_VERSION_ROLLBACK_DOC = inspect.getdoc(version_rollback) or ""
_VERSION_MIX_DOC = inspect.getdoc(version_mix) or ""
_MEDIA_USED_DOC = inspect.getdoc(media_used) or ""
_MEDIA_UNUSED_DOC = inspect.getdoc(media_unused) or ""
_MEDIA_WHERE_DOC = inspect.getdoc(media_where) or ""
_MEDIA_BACKFILL_DOC = inspect.getdoc(media_backfill) or ""
_BLUR_LIST_DOC = inspect.getdoc(blur_list) or ""
_BLUR_ADD_DOC = inspect.getdoc(blur_add) or ""
_BLUR_DROP_DOC = inspect.getdoc(blur_drop) or ""
REGISTRY: dict[str, Op] = {
    "verify": Op(
        "verify",
        verify,
        summary=_VERIFY_DOC.splitlines()[0],
        side_effects=(
            "Reads the video, edit list and sources. Writes only the report and artifacts paths "
            "when given."
        ),
    ),
    "brief_show": Op(
        "brief_show",
        brief_show,
        summary="Show a video's brief and what it still needs.",
        side_effects="Reads plans/brief.json only.",
    ),
    "brief_set": Op(
        "brief_set",
        brief_set,
        summary=(
            "Create or update a video's brief; any change bumps its revision and clears approval."
        ),
        side_effects=(
            "Writes plans/brief.json. With from_audio, transcribes the memo once with the local "
            "speech engine (cached)."
        ),
    ),
    "brief_approve": Op(
        "brief_approve",
        brief_approve,
        summary="Approve a video's brief after the creator agrees.",
        side_effects="Writes approved_at to plans/brief.json.",
    ),
    "disk": Op(
        "disk",
        disk,
        summary=_DISK_DOC.splitlines()[0],
        side_effects=(
            "Reads project folders and the shared cache. Removes rebuildable outputs only "
            "with clean and yes."
        ),
    ),
    "archive": Op(
        "archive",
        archive,
        summary=_ARCHIVE_DOC.splitlines()[0],
        side_effects=(
            "Reads the project folder and hashes takes. Writes a new archive zip file."
        ),
    ),
    "restore": Op(
        "restore",
        restore,
        summary=_RESTORE_DOC.splitlines()[0],
        side_effects=(
            "Reads the archive and hashes referenced takes. Extracts into a new or empty "
            "directory and updates project.json take paths when needed."
        ),
    ),
    "version_changes": Op(
        "version_changes",
        changes_report,
        summary=_CHANGES_DOC.splitlines()[0],
        side_effects=(
            "Reads the project's saved versions, feedback batches and review replies. "
            "Writes nothing."
        ),
    ),
    "discover": Op(
        "discover",
        discover,
        summary=_DISCOVER_DOC.splitlines()[0],
        side_effects=(
            "Reads the Discover library and writes tile sidecars for new images. "
            "Copies or deletes library files for add and remove."
        ),
    ),
    "version_rollback": Op(
        "version_rollback",
        version_rollback,
        summary=_VERSION_ROLLBACK_DOC.splitlines()[0],
        side_effects=(
            "Writes edit.json, removals.json, timeline lanes, project.json, the style file and "
            "plans/text-hook.json from the version's snapshots, and the current-version pointer. "
            "Renders nothing."
        ),
    ),
    "version_mix": Op(
        "version_mix",
        version_mix,
        summary=_VERSION_MIX_DOC.splitlines()[0],
        side_effects=(
            "Writes edit.json, removals.json, timeline lanes, project.json, the style file, "
            "plans/text-hook.json and versions/mix.json from the chosen versions' snapshots; "
            "never writes the current-version pointer. Renders nothing; run yap-studio run next."
        ),
    ),
    "media_used": Op(
        "media_used",
        media_used,
        summary=_MEDIA_USED_DOC.splitlines()[0],
        side_effects="Reads the local media catalog only.",
    ),
    "media_unused": Op(
        "media_unused",
        media_unused,
        summary=_MEDIA_UNUSED_DOC.splitlines()[0],
        side_effects="Reads the local media catalog only.",
    ),
    "media_where": Op(
        "media_where",
        media_where,
        summary=_MEDIA_WHERE_DOC.splitlines()[0],
        side_effects=(
            "Reads the file and the local media catalog; hashes the file when the catalog "
            "does not know it."
        ),
    ),
    "media_backfill": Op(
        "media_backfill",
        media_backfill,
        summary=_MEDIA_BACKFILL_DOC.splitlines()[0],
        side_effects=(
            "Reads saved project versions. Writes usage to the local media catalog and adds "
            "source files not catalogued yet."
        ),
    ),
    "blur_list": Op(
        "blur_list",
        blur_list,
        summary=_BLUR_LIST_DOC.splitlines()[0],
        side_effects=(
            "Reads the project and its pictures; reads screen text on this Mac (cached). "
            "Writes nothing."
        ),
    ),
    "blur_add": Op(
        "blur_add",
        blur_add,
        summary=_BLUR_ADD_DOC.splitlines()[0],
        side_effects="Writes plans/screen-blur.json.",
    ),
    "blur_drop": Op(
        "blur_drop",
        blur_drop,
        summary=_BLUR_DROP_DOC.splitlines()[0],
        side_effects="Writes plans/screen-blur.json.",
    ),
}

# Validate registered signatures at import time so unsupported future parameters fail loudly.
for _registered_op in REGISTRY.values():
    _registered_op.params()
del _registered_op
