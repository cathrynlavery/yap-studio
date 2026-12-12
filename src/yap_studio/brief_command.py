"""Show, update, or approve a video's brief."""

from __future__ import annotations

import argparse
import json
import sys

from yap_studio import brief
from yap_studio.errors import InputError, YapError


def _print_text(args: argparse.Namespace, result: dict) -> None:
    if args.brief_command == "set" and not result["changed"]:
        print("Brief unchanged.", file=sys.stderr)
    data = result["brief"]
    if data is None:
        print("No brief yet.", file=sys.stderr)
    else:
        if result["text"]:
            print(result["text"].rstrip("\n"))
        if result["approved"]:
            print(
                f"Revision {result['revision']}, approved at {result['approved_at']}.",
                file=sys.stderr,
            )
        else:
            print(f"Revision {result['revision']}, not approved yet.", file=sys.stderr)
        if result["missing"]:
            print("Missing: " + ", ".join(result["missing"]), file=sys.stderr)
        if args.brief_command == "set" and args.from_audio is not None and data.get("transcript"):
            print("Transcript:", file=sys.stderr)
            print(data["transcript"], file=sys.stderr)
    if result["next"]:
        print(f"next: {result['next']}", file=sys.stderr)


def _run(args: argparse.Namespace) -> int:
    try:
        if args.brief_command == "show":
            result = brief.brief_show(args.directory)
        elif args.brief_command == "set":
            result = brief.brief_set(
                args.directory,
                point=args.point,
                audience=args.audience,
                hook=args.hook,
                ask=args.ask,
                platforms=args.platforms,
                length_s=args.length_s,
                must_say=args.must_say,
                notes=args.notes,
                from_file=args.from_file,
                from_audio=args.from_audio,
            )
        else:
            result = brief.brief_approve(args.directory)
    except (OSError, ValueError, YapError) as error:
        exc = error if isinstance(error, YapError) else InputError(
            args.directory, f"cannot read or write brief: {error}")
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
    """Register brief show, set, and approve."""
    parser = subparsers.add_parser("brief", help="show, update, or approve a video's brief")
    commands = parser.add_subparsers(dest="brief_command", required=True)
    for name in ("show", "set", "approve"):
        command = commands.add_parser(name)
        command.add_argument("directory", nargs="?", default=".", metavar="DIR")
        command.add_argument("--json", action="store_true")
        if name == "set":
            command.add_argument("--point", metavar="TEXT")
            command.add_argument("--audience", metavar="TEXT")
            command.add_argument("--hook", metavar="TEXT")
            command.add_argument("--ask", metavar="TEXT")
            command.add_argument("--platform", action="append", dest="platforms",
                                 metavar="PLATFORM")
            command.add_argument("--length", type=float, dest="length_s", metavar="SECONDS")
            command.add_argument("--must-say", action="append", dest="must_say", metavar="LINE")
            command.add_argument("--notes", metavar="TEXT")
            command.add_argument("--from-file", metavar="FILE")
            command.add_argument("--from-audio", metavar="MEMO")
        command.set_defaults(func=_run)
