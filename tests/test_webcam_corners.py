"""Corner screen-activity scoring, quiet-corner tolerance, and webcam corners CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_timeline import add, publish_cut, write
from test_timeline import project as project

from yap_studio import cli, ffmpeg, webcam


def _moving_bottom_right_clip(path: Path, *, frames: int = 60) -> Path:
    """Render a 1920x1080 black clip with a moving white square in bottom_right only."""
    ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1920x1080:r=30",
            "-f", "lavfi", "-i", "color=c=white:s=120x120:r=30",
            "-filter_complex",
            "[0:v][1:v]overlay=x=1440+n*4:y=840:shortest=1,format=yuv420p[v]",
            "-map", "[v]", "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "ultrafast", "-bf", "0", "-crf", "18",
            "-pix_fmt", "yuv420p", str(path),
        ],
        timeout_s=60,
    )
    return path


def _uniform_clip(path: Path, *, frames: int = 30, color: str = "0x303030") -> Path:
    """Render a static uniform 1920x1080 clip."""
    ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s=1920x1080:r=30",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "ultrafast", "-bf", "0", "-crf", "18",
            "-pix_fmt", "yuv420p", str(path),
        ],
        timeout_s=60,
    )
    return path


def test_corner_scores_moving_bottom_right_suggests_other_corner(tmp_path: Path) -> None:
    clip = _moving_bottom_right_clip(tmp_path / "moving.mp4", frames=60)
    scores = webcam.corner_scores(clip, 0, 60, (1920, 1080))
    assert list(scores) == ["bottom_right", "bottom_left", "top_right", "top_left"]
    assert scores["bottom_right"] > webcam.CORNER_TOLERANCE
    assert scores["bottom_left"] == 0.0
    assert scores["top_right"] == 0.0
    assert scores["top_left"] == 0.0
    assert scores["bottom_right"] > max(
        scores[name] for name in ("bottom_left", "top_right", "top_left")
    )
    assert webcam.quiet_corner(scores) != "bottom_right"

    # A single-frame window has zero temporal motion but still measures spatial gradient.
    single = webcam.corner_scores(clip, 0, 1, (1920, 1080))
    assert 0.0 < single["bottom_right"] < scores["bottom_right"]
    assert single["bottom_left"] == 0.0


def test_corner_scores_uniform_clip_suggests_bottom_right(tmp_path: Path) -> None:
    clip = _uniform_clip(tmp_path / "uniform.mp4", frames=30)
    scores = webcam.corner_scores(clip, 0, 30, (1920, 1080))
    assert scores == {
        "bottom_right": 0.0,
        "bottom_left": 0.0,
        "top_right": 0.0,
        "top_left": 0.0,
    }
    assert webcam.quiet_corner(scores) == "bottom_right"


def test_quiet_corner_tolerance_edge_cases() -> None:
    tol = webcam.CORNER_TOLERANCE
    assert tol == 4.0

    # Equal to tolerance keeps bottom_right, including binary-float tricky decimals.
    assert webcam.quiet_corner({
        "bottom_right": 10.0, "bottom_left": 10.0 - tol, "top_right": 9.0, "top_left": 9.0,
    }) == "bottom_right"
    assert webcam.quiet_corner({
        "bottom_right": 4.4, "bottom_left": 0.4, "top_right": 4.0, "top_left": 4.0,
    }) == "bottom_right"

    # Strictly better than bottom_right by more than tolerance switches to the quietest corner.
    assert webcam.quiet_corner({
        "bottom_right": 10.0, "bottom_left": 10.0 - tol - 0.01, "top_right": 9.0, "top_left": 9.0,
    }) == "bottom_left"
    assert webcam.quiet_corner({
        "bottom_right": 12.0, "bottom_left": 6.0, "top_right": 1.25, "top_left": 3.5,
    }) == "top_right"

    # Below tolerance keeps bottom_right.
    assert webcam.quiet_corner({
        "bottom_right": 5.0, "bottom_left": 2.0, "top_right": 3.0, "top_left": 4.0,
    }) == "bottom_right"


def test_webcam_corners_cli_text_json_and_refusals(
    project: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # Refuses cleanly when the project has no webcam.
    assert cli.main(["webcam", "corners", str(project)]) == 2
    err = capsys.readouterr().err
    assert "error:" in err and "no webcam" in err.lower() and "fix:" in err

    assert cli.main(["webcam", "corners", str(project), "--json"]) == 2
    err_payload = json.loads(capsys.readouterr().err)
    assert err_payload["error"]["code"] == "webcam_missing"

    # Enable a horizontal screen_recording webcam take, still without cut/cut.mp4.
    data = json.loads((project / "project.json").read_bytes())
    data["shape"] = "horizontal"
    data["video_type"] = "screen_recording"
    data["takes"][0]["webcam"] = "source.mov"
    data["takes"][0]["webcam_offset_s"] = 0.0
    write(project / "project.json", data)
    publish_cut(project, total_frames=60)

    assert cli.main(["webcam", "corners", str(project)]) == 2
    err = capsys.readouterr().err
    assert "error:" in err and "no cut" in err.lower() and "fix:" in err

    assert cli.main(["webcam", "corners", str(project), "--json"]) == 2
    err_payload = json.loads(capsys.readouterr().err)
    assert err_payload["error"]["code"] == "missing_cut"

    # Add cut/cut.mp4 plus a full window (skipped) and an explicit top_left corner window.
    _moving_bottom_right_clip(project / "cut/cut.mp4", frames=60)
    add(project, {
        "id": "agent-cam-full", "kind": "webcam", "lane": "agent",
        "start": {"time": 1}, "end": {"time": 1.5}, "layout": "full",
    }, lane="agent").require_valid()
    add(project, {
        "id": "agent-cam-tl", "kind": "webcam", "lane": "agent",
        "start": {"time": 1.5}, "end": {"time": 2}, "layout": "corner", "corner": "top_left",
    }, lane="agent").require_valid()

    assert cli.main(["webcam", "corners", str(project)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert len(lines) == 2

    assert cli.main(["webcam", "corners", str(project), "--json"]) == 0
    json_out = capsys.readouterr()
    assert json_out.err == ""
    payload = json.loads(json_out.out)
    assert set(payload) == {"windows"}
    assert len(payload["windows"]) == 2

    first, second = payload["windows"]
    assert (first["start_frame"], first["end_frame"], first["corner"]) == (0, 30, "bottom_right")
    assert (second["start_frame"], second["end_frame"], second["corner"]) == (45, 60, "top_left")
    for item in (first, second):
        assert set(item) == {"start_frame", "end_frame", "corner", "scores", "suggest"}
        assert item["scores"]["bottom_right"] > webcam.CORNER_TOLERANCE
        assert item["suggest"] == "bottom_left"

    expected_lines = [
        (
            f"frames {item['start_frame']}-{item['end_frame']} "
            f"({item['start_frame'] / 30:.2f}-{item['end_frame'] / 30:.2f} s): "
            f"{item['corner']} now; scores "
            f"bottom_right={item['scores']['bottom_right']:.2f} "
            f"bottom_left={item['scores']['bottom_left']:.2f} "
            f"top_right={item['scores']['top_right']:.2f} "
            f"top_left={item['scores']['top_left']:.2f}; "
            f"suggest {item['suggest']}"
        )
        for item in payload["windows"]
    ]
    assert lines == expected_lines


def test_webcam_parser_keeps_implementation_imports_lazy() -> None:
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import sys\n"
            "from yap_studio.cli import _parser\n"
            "args = _parser().parse_args(['webcam', 'corners', 'project', '--json'])\n"
            "assert args.webcam_command == 'corners'\n"
            "assert args.directory == 'project' and args.json\n"
            "assert 'yap_studio.webcam' not in sys.modules\n",
        ],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
