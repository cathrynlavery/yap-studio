"""Show disk usage, clean rebuildable outputs, and archive or restore projects."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from yap_studio import disk as disk_module
from yap_studio.errors import InputError, OutputPathError, YapError

_KIND_ROWS = (
    ("decisions", "never removed"),
    ("rebuildable", "cut, layers, pilots, stills, temp: --clean removes these"),
    ("versions", "saved versions and finals, kept"),
    ("takes", "raw takes, never removed"),
)


def _format_bytes(size: int) -> str:
    """Format a byte count in B, KB, MB, or GB."""
    if size < 1000:
        return f"{size} B"
    if size < 1_000_000:
        return f"{round(size / 1000)} KB"
    if size < 1_000_000_000:
        return f"{round(size / 1_000_000)} MB"
    return f"{size / 1_000_000_000:.1f} GB"


def _render_text(result: dict[str, Any]) -> str:
    """Format a disk report or clean result for plain terminal output."""
    lines: list[str] = []
    mode = result["mode"]
    for project in result["projects"]:
        lines.append(f"{project['name']} ({project['dir']})")
        if mode == "report":
            sizes = project["bytes"]
            for kind, note in _KIND_ROWS:
                lines.append(f"  {kind:<11}  {_format_bytes(sizes[kind]):>6}  {note}")
        else:
            items = project["rebuildable"]
            verb = "removed" if mode == "cleaned" else "would remove"
            total = (
                project["removed_bytes"]
                if mode == "cleaned"
                else sum(item["bytes"] for item in items)
            )
            noun = "file" if len(items) == 1 else "files"
            lines.append(f"  {verb} {len(items)} {noun}, {_format_bytes(total)}")
            for item in items:
                lines.append(f"    {item['path']} ({_format_bytes(item['bytes'])})")
        for item in project["kept"]:
            lines.append(f"  kept: {item['path']} ({item['reason']})")

    caches = result["caches"]
    if (mode == "report" and caches) or not result["projects"]:
        lines.append("Shared caches (not cleaned):")
        if caches:
            width = max(len(item["name"]) for item in caches)
            for item in caches:
                lines.append(
                    f"  {item['name']:<{width}}  {_format_bytes(item['bytes']):>6}  {item['path']}"
                )
        else:
            lines.append("  (none)")

    if result["next"]:
        lines.append(f"next: {result['next']}")
    return "\n".join(lines)


def _render_archive(result: dict[str, Any]) -> str:
    """Format an archive result for plain terminal output."""
    noun = "file" if result["files"] == 1 else "files"
    take_noun = "take" if len(result["takes"]) == 1 else "takes"
    lines = [
        f"archived {result['archive']} ({_format_bytes(result['bytes'])}, "
        f"{result['files']} {noun}, {len(result['takes'])} {take_noun})",
    ]
    if result["final"] is not None:
        lines.append(f"  final: {result['final']['version']} ({result['final']['path']})")
    for warning in result["warnings"]:
        lines.append(f"warning: {warning}")
    if result["next"]:
        lines.append(f"next: {result['next']}")
    return "\n".join(lines)


def _render_restore(result: dict[str, Any]) -> str:
    """Format a restore result for plain terminal output."""
    take_noun = "take" if len(result["takes"]) == 1 else "takes"
    lines = [f"restored {result['dir']} ({len(result['takes'])} {take_noun} verified)"]
    if result["final"] is not None:
        lines.append(f"  final: {result['final']['version']} ({result['final']['path']})")
    if result["next"]:
        lines.append(f"next: {result['next']}")
    return "\n".join(lines)


def _handle_error(
    error: OSError | ValueError | YapError,
    *,
    json_output: bool,
    fallback_detail: str,
    fallback_action: str,
) -> int:
    exc = error if isinstance(error, YapError) else InputError("", f"{fallback_detail}: {error}")
    if not exc.suggested_action:
        exc.suggested_action = fallback_action
    if json_output:
        print(json.dumps({"error": exc.to_dict()}), file=sys.stderr)
    else:
        print(f"error: {exc.message}\nfix: {exc.suggested_action}", file=sys.stderr)
    if (
        exc.code in {"project_busy", "run_running", "project_locked"}
        or isinstance(exc, OutputPathError)
    ):
        return 3
    return 2


def _run(args: argparse.Namespace) -> int:
    try:
        result = disk_module.disk(
            projects=args.projects or None,
            clean=args.clean,
            yes=args.yes,
        )
    except (OSError, ValueError, YapError) as error:
        return _handle_error(
            error,
            json_output=args.json,
            fallback_detail="cannot inspect disk usage",
            fallback_action="Check the project paths and retry.",
        )

    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(_render_text(result))
    return 0


def _run_archive(args: argparse.Namespace) -> int:
    try:
        result = disk_module.archive(
            project=args.project,
            to=args.to,
            with_final=args.with_final,
        )
    except (OSError, ValueError, YapError) as error:
        return _handle_error(
            error,
            json_output=args.json,
            fallback_detail="cannot archive project",
            fallback_action="Check the project and destination paths and retry.",
        )

    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(_render_archive(result))
    return 0


def _run_restore(args: argparse.Namespace) -> int:
    try:
        result = disk_module.restore(
            archive=args.archive,
            directory=args.directory,
        )
    except (OSError, ValueError, YapError) as error:
        return _handle_error(
            error,
            json_output=args.json,
            fallback_detail="cannot restore archive",
            fallback_action="Check the archive and target directory and retry.",
        )

    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(_render_restore(result))
    return 0


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the disk, archive, and restore commands."""
    parser = subparsers.add_parser(
        "disk",
        help="show project and shared-cache disk usage, or clean rebuildable outputs",
    )
    parser.add_argument("projects", nargs="*", metavar="PROJECT")
    parser.add_argument(
        "--clean", action="store_true",
        help="remove rebuildable outputs (dry run without --yes)",
    )
    parser.add_argument(
        "--yes", action="store_true",
        help="remove rebuildable outputs when combined with --clean",
    )
    parser.add_argument("--json", action="store_true")
    parser.set_defaults(func=_run)

    archive_parser = subparsers.add_parser(
        "archive",
        help="pack a project's decisions and take manifest into a zip file",
    )
    archive_parser.add_argument("project", metavar="PROJECT")
    archive_parser.add_argument(
        "--to", metavar="DIR", default=None,
        help="directory where the archive zip is written (default: project parent)",
    )
    archive_parser.add_argument(
        "--with-final", action="store_true",
        help="include the approved version's rendered final video",
    )
    archive_parser.add_argument("--json", action="store_true")
    archive_parser.set_defaults(func=_run_archive)

    restore_parser = subparsers.add_parser(
        "restore",
        help="unpack an archive into a new directory after verifying raw takes",
    )
    restore_parser.add_argument("archive", metavar="ARCHIVE")
    restore_parser.add_argument("directory", metavar="DIR")
    restore_parser.add_argument("--json", action="store_true")
    restore_parser.set_defaults(func=_run_restore)
