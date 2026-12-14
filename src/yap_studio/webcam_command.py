"""Inspect screen activity in each corner across a project's webcam windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_CORNERS = ("bottom_right", "bottom_left", "top_right", "top_left")
_FPS = 30


def _corners(directory: str) -> dict[str, Any]:
    from yap_studio import webcam
    from yap_studio.errors import YapError
    from yap_studio.project.status import ProjectContext
    from yap_studio.stages import green_screen

    root = Path(directory).expanduser().resolve()
    context = ProjectContext(root)
    project = getattr(context, "project", None)
    if project is not None and not any(take.webcam for take in project.takes):
        raise YapError(
            "This project has no webcam recording.",
            error_type="validation_error",
            code="webcam_missing",
            suggested_action=(
                "Start the project with --webcam FILE, or add takes[].webcam to project.json."
            ),
        )
    cut = root / "cut/cut.mp4"
    if project is not None and not cut.is_file():
        raise YapError(
            "This project has no cut yet.",
            error_type="input_error",
            code="missing_cut",
            suggested_action="Run yap-studio cut DIR first.",
        )
    timeline = context.resolved_timeline()
    if timeline.webcam is None:
        raise YapError(
            "This project has no webcam recording.",
            error_type="validation_error",
            code="webcam_missing",
            suggested_action=(
                "Start the project with --webcam FILE, or add takes[].webcam to project.json."
            ),
        )
    if not cut.is_file():
        raise YapError(
            "This project has no cut yet.",
            error_type="input_error",
            code="missing_cut",
            suggested_action="Run yap-studio cut DIR first.",
        )
    windows: list[dict[str, Any]] = []
    for start, end, layout, corner in green_screen.webcam_windows(timeline):
        if layout != "corner":
            continue
        scores = webcam.corner_scores(cut, start, end, timeline.webcam)
        windows.append({
            "start_frame": start,
            "end_frame": end,
            "corner": corner,
            "scores": scores,
            "suggest": webcam.quiet_corner(scores),
        })
    return {"windows": windows}


def _run(args: argparse.Namespace) -> int:
    from yap_studio import paths
    from yap_studio.errors import OutputPathError, YapError
    from yap_studio.project.model import ProjectFileError

    try:
        with paths.operation():
            result = _corners(args.directory)
    except (OSError, ValueError, YapError) as error:
        exc = error if isinstance(error, YapError) else ProjectFileError(
            "project.json", "$", "cannot read project; restore valid JSON and retry",
        )
        if not exc.suggested_action:
            exc.suggested_action = "Use a cut project folder with a webcam recording and retry."
        if args.json:
            print(json.dumps({"error": exc.to_dict()}), file=sys.stderr)
        else:
            print(f"error: {exc.message}\nfix: {exc.suggested_action}", file=sys.stderr)
        return 3 if isinstance(exc, OutputPathError) else 2
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        for window in result["windows"]:
            score_text = " ".join(
                f"{name}={window['scores'][name]:.2f}" for name in _CORNERS
            )
            print(
                f"frames {window['start_frame']}-{window['end_frame']} "
                f"({window['start_frame'] / _FPS:.2f}-{window['end_frame'] / _FPS:.2f} s): "
                f"{window['corner']} now; scores {score_text}; suggest {window['suggest']}"
            )
    return 0


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register webcam inspection commands."""
    parser = subparsers.add_parser("webcam", help="inspect webcam corner placement")
    commands = parser.add_subparsers(dest="webcam_command", required=True)
    corners = commands.add_parser(
        "corners", help="score screen corners for every corner webcam window",
    )
    corners.add_argument("directory", metavar="DIR")
    corners.add_argument("--json", action="store_true")
    corners.set_defaults(func=_run)
