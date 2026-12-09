"""CLI validation and rendering for opt-in hook treatments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from yap_studio.errors import OutputPathError, YapError
from yap_studio.treatments.render import check_treatments, render_treatments


def _run(args: argparse.Namespace) -> int:
    try:
        plan = Path(args.plan).expanduser()
        words = Path(args.words).expanduser() if args.words else None
        if args.treatments_command == "check":
            report = check_treatments(
                plan, plate=Path(args.plate).expanduser() if args.plate else None, words=words,
            )
        else:
            report = render_treatments(
                Path(args.plate).expanduser(), plan, Path(args.out).expanduser(),
                matte_dir=Path(args.matte).expanduser() if args.matte else None,
                words=words, caption_top=args.caption_top,
                receipt=Path(args.receipt).expanduser() if args.receipt else None,
            )
    except YapError as exc:
        if args.json:
            print(json.dumps({"error": exc.to_dict()}), file=sys.stderr)
        else:
            print(f"error: {exc.message}", file=sys.stderr)
            if exc.suggested_action:
                print(f"fix: {exc.suggested_action}", file=sys.stderr)
        return 3 if isinstance(exc, OutputPathError) or exc.code == "unsafe_path" else 2
    if args.json:
        print(json.dumps(report, allow_nan=False))
    elif args.treatments_command == "check":
        print(f"Treatments: {report['message']} ({report['beats']} beat(s)).")
    else:
        print(f"Treatments: {report['output']['frames']} frames, {len(report['beats'])} beat(s).")
        for warning in report["warnings"]:
            print(f"warning: {warning}")
        print(f"Wrote {args.out}")
        print(f"Wrote {args.receipt or str(args.out) + '.treatments.json'}")
    return 0


def add_treatments_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register treatments check and render with matte-compatible output and exit codes."""
    parser = subparsers.add_parser("treatments", help="check or render opt-in hook treatments")
    commands = parser.add_subparsers(dest="treatments_command", required=True)
    checking = commands.add_parser("check", help="validate a treatment plan without rendering")
    checking.add_argument("plan", metavar="PLAN")
    checking.add_argument("--plate", metavar="PLATE")
    checking.add_argument("--words", metavar="W")
    checking.add_argument("--json", action="store_true")
    checking.set_defaults(func=_run)
    rendering = commands.add_parser("render", help="composite treatment text onto a plate")
    rendering.add_argument("plate", metavar="PLATE")
    rendering.add_argument("plan", metavar="PLAN")
    rendering.add_argument("--out", required=True, metavar="OUT")
    rendering.add_argument("--matte", metavar="DIR")
    rendering.add_argument("--words", metavar="W")
    rendering.add_argument("--caption-top", type=int, metavar="PX")
    rendering.add_argument("--receipt", metavar="R")
    rendering.add_argument("--json", action="store_true")
    rendering.set_defaults(func=_run)
