"""Show project and shared-cache disk usage, or clean rebuildable outputs."""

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


def _run(args: argparse.Namespace) -> int:
    try:
        result = disk_module.disk(
            projects=args.projects or None,
            clean=args.clean,
            yes=args.yes,
        )
    except (OSError, ValueError, YapError) as error:
        exc = error if isinstance(error, YapError) else InputError(
            "", f"cannot inspect disk usage: {error}",
        )
        if not exc.suggested_action:
            exc.suggested_action = "Check the project paths and retry."
        if args.json:
            print(json.dumps({"error": exc.to_dict()}), file=sys.stderr)
        else:
            print(f"error: {exc.message}\nfix: {exc.suggested_action}", file=sys.stderr)
        if (
            exc.code in {"project_busy", "run_running", "project_locked"}
            or isinstance(exc, OutputPathError)
        ):
            return 3
        return 2

    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(_render_text(result))
    return 0


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the disk command."""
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
