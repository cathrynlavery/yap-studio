"""Propose and build vertical shorts from a finished project."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from yap_studio import paths, shorts
from yap_studio.errors import OutputPathError, ValidationError, YapError
from yap_studio.project.model import ProjectFileError


def _run(args: argparse.Namespace) -> int:
    try:
        with paths.operation():
            if args.make:
                if args.count is not None or args.force:
                    raise ValidationError(
                        "--make", "cannot be combined with --count or --force"
                    )
                result = shorts.make(Path(args.directory))
            else:
                count = 3 if args.count is None else args.count
                result = shorts.propose(Path(args.directory), count=count, force=args.force)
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
    elif args.make:
        for child in result["children"]:
            crops = ", ".join(
                f"{take}={value:g}" for take, value in child["crop_x"].items()
            ) or "-"
            print(
                f"{child['state']}: {child['dir']} "
                f"({child['start_s']:.3f}s-{child['end_s']:.3f}s, crop_x: {crops})"
            )
            for warning in child["warnings"]:
                print(f"warning ({child['id']}): {warning}")
        for command in result["next"]:
            print(f"next: {command}")
    else:
        print(f"proposals: {result['proposals']}")
        print(f"sentences: {result['sentences']}, windows: {result['windows']}")
        print(f"next: {result['next']}")
    return 0


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the shorts command."""
    parser = subparsers.add_parser("shorts", help="propose vertical shorts from a finished video")
    parser.add_argument("directory", metavar="DIR")
    parser.add_argument("--make", action="store_true")
    parser.add_argument("--count", type=int, default=None, metavar="N")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.set_defaults(func=_run)
