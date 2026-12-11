"""Propose vertical shorts from a finished project."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from yap_studio import paths, shorts
from yap_studio.errors import OutputPathError, YapError
from yap_studio.project.model import ProjectFileError


def _run(args: argparse.Namespace) -> int:
    try:
        with paths.operation():
            result = shorts.propose(Path(args.directory), count=args.count, force=args.force)
    except (OSError, ValueError, YapError) as error:
        exc = error if isinstance(error, YapError) else ProjectFileError(
            "project.json", "$", "cannot read project; restore valid JSON and retry",
        )
        if not exc.suggested_action:
            exc.suggested_action = "Use a cut project folder with writable output and retry."
        if args.json:
            print(json.dumps({"error": exc.to_dict()}), file=sys.stderr)
        else:
            print(f"error: {exc.message}\nfix: {exc.suggested_action}", file=sys.stderr)
        return 3 if isinstance(exc, OutputPathError) else 2
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(f"proposals: {result['proposals']}")
        print(f"sentences: {result['sentences']}, windows: {result['windows']}")
        print(f"next: {result['next']}")
    return 0


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the shorts command."""
    parser = subparsers.add_parser("shorts", help="propose vertical shorts from a finished video")
    parser.add_argument("directory", metavar="DIR")
    parser.add_argument("--count", type=int, default=3, metavar="N")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.set_defaults(func=_run)
