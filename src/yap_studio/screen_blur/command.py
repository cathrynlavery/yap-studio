"""List, add, or drop on-screen secret blur boxes for a project."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from yap_studio.errors import InputError, YapError


def _format_window(start_s: float, end_s: float) -> str:
    return f"{start_s:.2f}-{end_s:.2f}s"


def _print_list(result: dict[str, Any]) -> None:
    if not result["measured"] and result["reason"]:
        print(f"Screen text not read: {result['reason']}", file=sys.stderr)
    rows = 0
    for item in result["regions"]:
        v_start, v_end = item["video_s"]
        bx, by, bw, bh = item["box"]
        status = " [dropped]" if item["dropped"] else ""
        print(
            f"{item['id']}  {item['source']}  {item['kind']}  "
            f"{_format_window(v_start, v_end)}  "
            f"box={bx:.3f},{by:.3f},{bw:.3f},{bh:.3f}{status}"
        )
        rows += 1
    for item in result["added"]:
        x, y, w, h = item["box"]
        print(
            f"{item['id']}  manual  manual  "
            f"{_format_window(item['start_s'], item['end_s'])}  "
            f"box={x},{y},{w},{h}px"
        )
        rows += 1
    if rows == 0:
        print("No blur regions.")


def _print_text(args: argparse.Namespace, result: dict[str, Any]) -> None:
    if args.blur_command == "list":
        _print_list(result)
        return
    if args.blur_command == "add":
        entry = result["added"][-1]
        x, y, w, h = entry["box"]
        print(
            f"Added {entry['id']}  {_format_window(entry['start_s'], entry['end_s'])}  "
            f"box={x},{y},{w},{h}px"
        )
    else:
        print(f"Dropped {args.id}")
    if result.get("next"):
        print(f"next: {result['next']}", file=sys.stderr)


def _run(args: argparse.Namespace) -> int:
    from yap_studio.screen_blur import regions

    try:
        if args.blur_command == "list":
            result = regions.blur_list(args.directory)
        elif args.blur_command == "add":
            x, y, width, height = args.box
            result = regions.blur_add(
                args.directory, args.start_s, args.end_s, x, y, width, height
            )
        else:
            result = regions.blur_drop(args.directory, args.id)
    except (OSError, ValueError, YapError) as error:
        exc = error if isinstance(error, YapError) else InputError(
            args.directory, f"cannot read or write blur plan: {error}"
        )
        if args.json:
            print(json.dumps({"error": exc.to_dict()}), file=sys.stderr)
        else:
            print(f"error: {exc.message}", file=sys.stderr)
            if exc.suggested_action:
                print(f"fix: {exc.suggested_action}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        _print_text(args, result)
    return 0


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register blur list, add, and drop."""
    parser = subparsers.add_parser("blur", help="list, add, or drop on-screen secret blurs")
    commands = parser.add_subparsers(dest="blur_command", required=True)

    list_cmd = commands.add_parser("list", help="list detected and manual blur boxes")
    list_cmd.add_argument("directory", nargs="?", default=".", metavar="DIR")
    list_cmd.add_argument("--json", action="store_true")
    list_cmd.set_defaults(func=_run)

    add_cmd = commands.add_parser("add", help="add a manual blur box in output pixels")
    add_cmd.add_argument("directory", nargs="?", default=".", metavar="DIR")
    add_cmd.add_argument("--start", required=True, type=float, dest="start_s", metavar="S")
    add_cmd.add_argument("--end", required=True, type=float, dest="end_s", metavar="S")
    add_cmd.add_argument(
        "--box", required=True, nargs=4, type=int, metavar=("X", "Y", "W", "H"),
    )
    add_cmd.add_argument("--json", action="store_true")
    add_cmd.set_defaults(func=_run)

    drop_cmd = commands.add_parser("drop", help="remove a manual box or drop a detected region")
    drop_cmd.add_argument("directory", metavar="DIR")
    drop_cmd.add_argument("id", metavar="ID")
    drop_cmd.add_argument("--json", action="store_true")
    drop_cmd.set_defaults(func=_run)
