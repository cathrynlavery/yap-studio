"""Verification tests for the privacy.secret on-screen secret check."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import synth

from yap_studio import ffmpeg, tools
from yap_studio.checks.model import CHECK_IDS
from yap_studio.errors import ProcessingError, ValidationError, YapError
from yap_studio.project.model import Project, Take
from yap_studio.registry import REGISTRY
from yap_studio.report import _CHECK_LABELS
from yap_studio.screen_blur import patterns, reader, regions
from yap_studio.screen_blur.reader import ImageText, TextLine
from yap_studio.stages import assemble
from yap_studio.stages import cut as cut_stage
from yap_studio.verify import _verify, verify


def _fake_key(tag: str = "0") -> str:
    return "s" + "k-test-FAKE" + (tag * 24)[:24]


def _monospace_font() -> str | None:
    for candidate in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


@pytest.fixture(scope="module")
def short_render(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a tiny 2-second synthetic render for fake-reader verify tests."""
    return synth.calib_source(
        tmp_path_factory.mktemp("verify-privacy") / "final.mov",
        seconds=2,
        size="160x90",
    )


def test_readable_fake_key_fails_with_time_box_and_no_secret_in_report(
    short_render: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _fake_key("1")
    line_text = f"API_KEY={secret}"
    line = TextLine(line_text, 0.98, (0.1, 0.2, 0.4, 0.05))
    empty = ImageText(1280, 720, ())
    seen: list[Path] = []

    def fake_read_video(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5,
    ) -> list[tuple[float, ImageText]]:
        del start_s, end_s, every
        seen.append(Path(path))
        return [
            (0.0, empty),
            (0.5, ImageText(1280, 720, (line,))),
            (1.0, ImageText(1280, 720, (line,))),
            (1.5, empty),
        ]

    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(reader, "read_video", fake_read_video)

    result = verify(str(short_render), asr="none", loudness="note", screen_text=True)

    assert seen == [short_render.resolve()]
    assert result["status"] == "fail"
    assert result["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "fail",
        "reason": None,
    }
    findings = [row for row in result["findings"] if row["check"] == "privacy.secret"]
    assert len(findings) == 1
    finding = findings[0]
    assert finding["severity"] == "fail"
    assert finding["time_s"] == pytest.approx(0.5 - 1 / 30, abs=1e-5)
    assert "assignment" in finding["message"]
    assert "0:00.4" in finding["message"]
    assert "0:01.5" in finding["message"]

    evidence = finding["evidence"]
    assert set(evidence) == {"kind", "start_s", "end_s", "box"}
    assert evidence["kind"] == "assignment"
    assert evidence["start_s"] == pytest.approx(0.5 - 1 / 30, abs=1e-5)
    assert evidence["end_s"] == pytest.approx(1.5 + 1 / 30, abs=1e-5)
    box = evidence["box"]
    assert len(box) == 4 and all(type(coord) is int for coord in box)
    # 0.1*1280=128, 0.2*720=144, 0.4*1280=512, 0.05*720=36 -> pad=10.8 -> [117, 133, 534, 58].
    assert box == [117, 133, 534, 58]
    assert finding["suggested_action"] == (
        "Blur it: yap-studio blur add PROJECT --start 0.47 --end 1.53 "
        "--box 117 133 534 58, then run again."
    )

    serialized = json.dumps(result)
    assert secret not in serialized
    assert "FAKE" not in serialized
    assert "API_KEY" not in serialized
    assert patterns.text_sha256(secret) not in serialized
    assert patterns.text_sha256(line_text) not in serialized


@pytest.mark.parametrize("hash_target", ["assignment", "key"])
def test_allowed_text_hash_passes_without_findings(
    short_render: Path, monkeypatch: pytest.MonkeyPatch, hash_target: str,
) -> None:
    secret = _fake_key("2")
    line_text = f"API_KEY={secret}"
    line = TextLine(line_text, 0.99, (0.1, 0.2, 0.4, 0.05))
    allowed_hash = patterns.text_sha256(line_text if hash_target == "assignment" else secret)

    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(
        reader,
        "read_video",
        lambda *_a, **_kw: [(0.5, ImageText(1280, 720, (line,)))],
    )

    result = _verify(
        str(short_render),
        asr="none",
        loudness="note",
        screen_text=True,
        allowed_text=frozenset({allowed_hash}),
    )
    assert result["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "pass",
        "reason": None,
    }
    assert [row for row in result["findings"] if row["check"] == "privacy.secret"] == []


def test_project_plan_dropped_hashes_and_broken_plan_fallback(
    short_render: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _fake_key("3")
    line_text = f"API_KEY={secret}"
    digest = patterns.text_sha256(line_text)
    line = TextLine(line_text, 0.99, (0.1, 0.2, 0.4, 0.05))

    project_root = tmp_path / "demo"
    (project_root / "final").mkdir(parents=True)
    take = project_root / "take.mov"
    take.write_bytes(b"take")
    (project_root / "project.json").write_text(
        json.dumps(Project(name="demo", takes=(Take(id="t1", path="take.mov"),)).to_dict()),
        encoding="utf-8",
    )
    render_path = project_root / "final" / "demo.mov"
    render_path.write_bytes(short_render.read_bytes())

    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(
        reader,
        "read_video",
        lambda *_a, **_kw: [(0.5, ImageText(1280, 720, (line,)))],
    )

    # Dropped hash in plans/screen-blur.json allows the secret in public verify().
    regions.save_plan(
        project_root,
        {
            "schema": regions.PLAN_SCHEMA,
            "added": [],
            "dropped": [{"id": "sb-0123abcd", "text_sha256": digest}],
        },
    )
    allowed_result = verify(str(render_path), asr="none", loudness="note")
    assert allowed_result["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "pass",
        "reason": None,
    }
    assert [row for row in allowed_result["findings"] if row["check"] == "privacy.secret"] == []

    # Passing an explicit empty allowed_text overrides project-plan discovery.
    override_result = _verify(
        str(render_path), asr="none", loudness="note", allowed_text=frozenset(),
    )
    assert override_result["checks"]["privacy.secret"]["status"] == "fail"

    # A broken plan file is treated as empty and never crashes verify().
    (project_root / regions.PLAN_FILE).write_text("{broken json", encoding="utf-8")
    broken_result = verify(str(render_path), asr="none", loudness="note")
    assert broken_result["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "fail",
        "reason": None,
    }


def test_assemble_extracts_allowed_text_from_retained_snapshot() -> None:
    empty_snapshot = SimpleNamespace(small_files={})
    assert assemble._allowed_screen_text(empty_snapshot) == frozenset()

    digest = patterns.text_sha256(_fake_key("4"))
    plan_bytes = json.dumps(
        {
            "schema": regions.PLAN_SCHEMA,
            "added": [],
            "dropped": [{"id": "sb-deadbeef", "text_sha256": digest}],
        }
    ).encode("utf-8")
    with_plan = SimpleNamespace(small_files={regions.PLAN_FILE: plan_bytes})
    assert assemble._allowed_screen_text(with_plan) == frozenset({digest})


def test_unavailable_reader_skips_privacy_check_with_reason_and_no_finding(
    short_render: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    reason = "reading screen text uses the macOS Vision framework; this computer runs Linux"
    monkeypatch.setattr(reader, "unavailable_reason", lambda: reason)
    monkeypatch.setattr(
        reader,
        "read_video",
        lambda *_a, **_kw: pytest.fail("read_video must not run when unavailable"),
    )

    result = verify(str(short_render), asr="none", loudness="note", screen_text=True)
    assert result["checks"]["privacy.secret"] == {
        "ran": False,
        "status": "skipped",
        "reason": f"screen text not read: {reason}",
    }
    assert [row for row in result["findings"] if row["check"] == "privacy.secret"] == []
    assert f"  Secrets readable on screen: screen text not read: {reason}" in (
        result["summary"]["text"]
    )


def test_verify_fails_closed_when_screen_text_helper_fails(
    short_render: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = (
        "Couldn't read the screen text to check for secrets; "
        "run it again when the Mac is less busy."
    )
    helper = tmp_path / "failing-helper"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.write('Vision failed at image 0: CRImageReaderError error 1\\n')\n"
        "sys.exit(4)\n",
        encoding="utf-8",
    )
    helper.chmod(0o700)
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(reader, "helper_executable", lambda: helper)

    with pytest.raises(ProcessingError) as caught:
        verify(str(short_render), asr="none", loudness="note", screen_text=True)
    assert isinstance(caught.value, YapError)
    assert caught.value.message == expected
    assert caught.value.returncode == 4
    assert caught.value.suggested_action is not None
    assert "again" in caught.value.suggested_action.lower()


def test_advise_mode_warns_on_secret_and_skips_on_reader_error(
    short_render: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _fake_key("5")
    line = TextLine(f"API_KEY={secret}", 0.99, (0.1, 0.2, 0.4, 0.05))
    empty = ImageText(1280, 720, ())

    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(
        reader,
        "read_video",
        lambda *_a, **_kw: [
            (0.0, empty),
            (0.5, ImageText(1280, 720, (line,))),
            (1.0, empty),
        ],
    )

    advised = _verify(
        str(short_render), asr="none", loudness="note", screen_text=True, secrets="advise"
    )
    assert advised["status"] == "warn"
    assert advised["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "warn",
        "reason": None,
    }
    findings = [row for row in advised["findings"] if row["check"] == "privacy.secret"]
    assert len(findings) == 1
    finding = findings[0]
    assert finding["severity"] == "warn"
    assert finding["time_s"] == pytest.approx(0.5 - 1 / 30, abs=1e-5)
    assert finding["evidence"]["box"] == [117, 133, 534, 58]
    assert "Assembly blurs" in finding["message"]
    assert "blur box" in finding["message"]

    checked = _verify(
        str(short_render), asr="none", loudness="note", screen_text=True, secrets="check"
    )
    assert checked["status"] == "fail"
    assert checked["checks"]["privacy.secret"]["status"] == "fail"

    # A reader failure in advise mode becomes ran=False with the plain sentence and no exception.
    expected = (
        "Couldn't read the screen text to check for secrets; "
        "run it again when the Mac is less busy."
    )
    helper = tmp_path / "failing-helper-advise"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.write('Vision failed at image 0\\n')\n"
        "sys.exit(4)\n",
        encoding="utf-8",
    )
    helper.chmod(0o700)
    monkeypatch.undo()
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(reader, "helper_executable", lambda: helper)

    skipped = _verify(
        str(short_render), asr="none", loudness="note", screen_text=True, secrets="advise"
    )
    assert skipped["status"] != "fail"
    assert skipped["checks"]["privacy.secret"] == {
        "ran": False,
        "status": "skipped",
        "reason": expected,
    }
    assert [row for row in skipped["findings"] if row["check"] == "privacy.secret"] == []

    with pytest.raises(ProcessingError) as caught:
        _verify(str(short_render), asr="none", loudness="note", screen_text=True, secrets="check")
    assert caught.value.message == expected

    with pytest.raises(ValidationError) as bad_mode:
        _verify(str(short_render), asr="none", loudness="note", secrets="invalid")  # type: ignore[arg-type]
    assert bad_mode.value.parameter == "secrets"


def test_cut_stage_does_not_block_on_unblurred_secret(
    short_render: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_cut import make_project, write_edit

    root = make_project(tmp_path / "cut-proj", [short_render])
    project_data = json.loads((root / "project.json").read_text(encoding="utf-8"))
    project_data["video_type"] = "screen_recording"
    (root / "project.json").write_text(json.dumps(project_data), encoding="utf-8")
    write_edit(
        root,
        [{"id": "s1", "take": "t1", "from": {"word": "t1:0"}, "to": {"word": "t1:2"}}],
    )

    secret = _fake_key("6")
    line = TextLine(f"API_KEY={secret}", 0.99, (0.1, 0.2, 0.4, 0.05))
    empty = ImageText(1280, 720, ())
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(
        reader,
        "read_video",
        lambda *_a, **_kw: [
            (0.0, empty),
            (0.5, ImageText(1280, 720, (line,))),
            (1.0, empty),
        ],
    )

    result = cut_stage.cut(root)
    assert result["status"] == "verified"
    verify_report = json.loads((root / "cut/verify.json").read_text(encoding="utf-8"))
    assert verify_report["status"] != "fail"
    assert verify_report["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "warn",
        "reason": None,
    }
    secret_findings = [
        row for row in verify_report["findings"] if row["check"] == "privacy.secret"
    ]
    assert len(secret_findings) == 1
    assert secret_findings[0]["severity"] == "warn"


def test_verify_two_secrets_on_same_line_allowing_one_still_fails_on_other(
    short_render: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_a = _fake_key("a")
    secret_b = _fake_key("b")
    line = TextLine(f"{secret_a} {secret_b}", 0.99, (0.1, 0.2, 0.6, 0.05))
    empty = ImageText(1280, 720, ())

    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(
        reader,
        "read_video",
        lambda *_a, **_kw: [
            (0.0, empty),
            (0.5, ImageText(1280, 720, (line,))),
            (1.0, empty),
        ],
    )

    result = _verify(
        str(short_render),
        asr="none",
        loudness="note",
        screen_text=True,
        allowed_text=frozenset({patterns.text_sha256(secret_a)}),
    )
    assert result["checks"]["privacy.secret"]["status"] == "fail"
    findings = [row for row in result["findings"] if row["check"] == "privacy.secret"]
    assert len(findings) == 1


def test_public_verify_signature_registry_schema_and_lazy_import() -> None:
    assert "privacy.secret" in CHECK_IDS
    assert _CHECK_LABELS["privacy.secret"] == "Secrets readable on screen"

    public_params = list(inspect.signature(verify).parameters)
    assert "allowed_text" not in public_params
    assert "secrets" not in public_params
    assert "screen_ranges" not in public_params
    assert public_params == [
        "media",
        "edl",
        "source",
        "asr",
        "asr_model",
        "loudness_target",
        "strict",
        "report",
        "artifacts",
        "detail",
        "platform",
        "loudness",
        "screen_text",
    ]
    private_params = inspect.signature(_verify).parameters
    assert private_params["allowed_text"].kind is inspect.Parameter.KEYWORD_ONLY
    assert private_params["allowed_text"].default is None
    assert private_params["secrets"].kind is inspect.Parameter.KEYWORD_ONLY
    assert private_params["secrets"].default == "check"
    assert private_params["screen_ranges"].kind is inspect.Parameter.KEYWORD_ONLY
    assert private_params["screen_ranges"].default is None

    schema = REGISTRY["verify"].input_schema()
    assert list(schema["properties"]) == public_params
    assert "allowed_text" not in schema["properties"]
    assert "secrets" not in schema["properties"]
    assert "screen_ranges" not in schema["properties"]

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, yap_studio.verify; "
                "assert not any(name.startswith('yap_studio.screen_blur') for name in sys.modules)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr


_REAL_HELPER = pytest.mark.skipif(
    sys.platform != "darwin" or tools.find_tool("xcrun") is None,
    reason="real Vision helper needs macOS and xcrun",
)


@pytest.mark.helpers
@_REAL_HELPER
def test_real_helper_fails_on_drawn_fake_key_and_passes_when_delogo_blurs_it(
    tmp_path: Path,
) -> None:
    assert reader.unavailable_reason() is None
    secret = _fake_key("9")
    line_text = f"API_KEY={secret}"
    font = _monospace_font()
    font_opt = f"fontfile={font}:" if font else ""
    draw = (
        f"drawtext={font_opt}text='{line_text}':fontcolor=black:"
        "fontsize=36:x=100:y=140"
    )

    unblurred = tmp_path / "unblurred.mp4"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=white:size=1280x720:rate=30:duration=1.5",
            "-vf",
            draw,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(unblurred),
        ],
        timeout_s=30,
    )

    failed = verify(str(unblurred), asr="none", loudness="note", screen_text=True)
    assert failed["status"] == "fail"
    assert failed["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "fail",
        "reason": None,
    }
    findings = [row for row in failed["findings"] if row["check"] == "privacy.secret"]
    assert len(findings) >= 1
    evidence = findings[0]["evidence"]
    x, y, w, h = evidence["box"]
    assert x <= 140 and x + w >= 600
    assert y <= 160 and y + h >= 160

    serialized = json.dumps(failed)
    assert secret not in serialized
    assert "FAKE" not in serialized
    assert patterns.text_sha256(secret) not in serialized
    assert patterns.text_sha256(line_text) not in serialized

    left = max(1, x)
    top = max(1, y)
    clamped_w = min(1280 - 1, x + w) - left
    clamped_h = min(720 - 1, y + h) - top
    blurred = tmp_path / "blurred.mp4"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(unblurred),
            "-vf",
            f"delogo=x={left}:y={top}:w={clamped_w}:h={clamped_h}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(blurred),
        ],
        timeout_s=30,
    )

    passed = verify(str(blurred), asr="none", loudness="note", screen_text=True)
    assert passed["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "pass",
        "reason": None,
    }
    assert [row for row in passed["findings"] if row["check"] == "privacy.secret"] == []


def test_standalone_skips_by_default_and_reads_with_screen_text_and_cli_flag(
    short_render: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from yap_studio.cli import main

    calls: list[tuple[Path, float, float | None]] = []

    def fake_read_video(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5,
    ) -> list[tuple[float, ImageText]]:
        del every
        calls.append((Path(path), start_s, end_s))
        return [(0.0, ImageText(1280, 720, ()))]

    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(reader, "read_video", fake_read_video)

    skipped = verify(str(short_render), asr="none", loudness="note")
    assert calls == []
    assert skipped["checks"]["privacy.secret"] == {
        "ran": False,
        "status": "skipped",
        "reason": "not a project video; pass --secrets to read screen text",
    }

    checked = verify(str(short_render), asr="none", loudness="note", screen_text=True)
    assert calls == [(short_render.resolve(), 0.0, None)]
    assert checked["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "pass",
        "reason": None,
    }

    calls.clear()
    code = main([
        "verify", str(short_render), "--asr", "none", "--loudness", "note", "--secrets", "--json",
    ])
    assert code == 0
    cli_report = json.loads(capsys.readouterr().out)
    assert calls == [(short_render.resolve(), 0.0, None)]
    assert cli_report["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "pass",
        "reason": None,
    }


def _make_project_final(
    tmp_path: Path,
    name: str,
    render_source: Path,
    *,
    video_type: str,
) -> tuple[Path, Path]:
    root = tmp_path / name
    (root / "final").mkdir(parents=True)
    take = root / "take.mov"
    take.write_bytes(b"take")
    (root / "project.json").write_text(
        json.dumps(
            Project(
                name=name,
                takes=(Take(id="t1", path="take.mov"),),
                video_type=video_type,
            ).to_dict()
        ),
        encoding="utf-8",
    )
    final = root / "final" / f"{name}.mov"
    final.write_bytes(render_source.read_bytes())
    return root, final


def test_talking_head_camera_only_skips_and_screen_recording_and_screenshot_read_ranges(
    short_render: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    from test_screen_blur_regions import _write_catalog

    from yap_studio.stages.timeline import ResolvedElement, ResolvedTimeline

    config_dir = tmp_path / "config"
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(config_dir))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    # 1. Talking-head project with only known catalog camera-clip inserts never calls read_video.
    th_root, th_final = _make_project_final(
        tmp_path, "th-cam", short_render, video_type="talking_head"
    )
    cam_clip = th_root / "broll/camera.mp4"
    cam_clip.parent.mkdir(parents=True)
    cam_bytes = b"camera-clip"
    cam_clip.write_bytes(cam_bytes)
    _write_catalog(
        config_dir,
        [(hashlib.sha256(cam_bytes).hexdigest(), "clip", len(cam_bytes))],
    )
    cam_timeline = ResolvedTimeline(
        elements=(
            ResolvedElement(
                id="ins-cam",
                kind="insert",
                lane="broll",
                start_frame=30,
                end_frame=90,
                layer="front",
                payload={"media": {"path": "broll/camera.mp4", "sha256": "a" * 64}},
            ),
        ),
        findings=(),
        snapped_anchors=(),
        total_frames=180,
        end_hold_frames=0,
    )
    monkeypatch.setattr(
        "yap_studio.project.status.ProjectContext.resolved_timeline",
        lambda self, **kwargs: cam_timeline,
    )
    monkeypatch.setattr(
        reader,
        "read_video",
        lambda *_a, **_kw: pytest.fail("read_video must not run for camera-only talking head"),
    )

    th_report = verify(str(th_final), asr="none", loudness="note")
    assert th_report["checks"]["privacy.secret"] == {
        "ran": False,
        "status": "skipped",
        "reason": "no screen shown in this video",
    }

    # 2. screen_recording project reads the whole video.
    sr_root, sr_final = _make_project_final(
        tmp_path, "sr-proj", short_render, video_type="screen_recording"
    )
    sr_timeline = ResolvedTimeline((), (), (), total_frames=60, end_hold_frames=0)
    monkeypatch.setattr(
        "yap_studio.project.status.ProjectContext.resolved_timeline",
        lambda self, **kwargs: sr_timeline,
    )
    sr_calls: list[tuple[Path, float, float | None]] = []

    def fake_sr_read(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5,
    ) -> list[tuple[float, ImageText]]:
        del every
        sr_calls.append((Path(path), start_s, end_s))
        return [(0.0, ImageText(1280, 720, ()))]

    monkeypatch.setattr(reader, "read_video", fake_sr_read)
    sr_report = verify(str(sr_final), asr="none", loudness="note")
    assert sr_calls == [(sr_final.resolve(), 0.0, 2.0)]
    assert sr_report["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "pass",
        "reason": None,
    }

    # 3. Project with a screenshot insert at 2-4 s reads only that range.
    shot_root, shot_final = _make_project_final(
        tmp_path, "shot-proj", short_render, video_type="talking_head"
    )
    shot = shot_root / "broll/screen.png"
    shot.parent.mkdir(parents=True)
    shot.write_bytes(b"png-bytes")
    shot_timeline = ResolvedTimeline(
        elements=(
            ResolvedElement(
                id="ins-shot",
                kind="insert",
                lane="broll",
                start_frame=60,
                end_frame=120,
                layer="front",
                payload={"media": {"path": "broll/screen.png", "sha256": "b" * 64}},
            ),
        ),
        findings=(),
        snapped_anchors=(),
        total_frames=180,
        end_hold_frames=0,
    )
    monkeypatch.setattr(
        "yap_studio.project.status.ProjectContext.resolved_timeline",
        lambda self, **kwargs: shot_timeline,
    )
    secret = _fake_key("7")
    shot_calls: list[tuple[Path, float, float | None]] = []

    def fake_shot_read(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5,
    ) -> list[tuple[float, ImageText]]:
        del every
        shot_calls.append((Path(path), start_s, end_s))
        line = TextLine(f"API_KEY={secret}", 0.99, (0.1, 0.2, 0.4, 0.05))
        return [(2.5, ImageText(1280, 720, (line,)))]

    monkeypatch.setattr(reader, "read_video", fake_shot_read)
    shot_report = verify(str(shot_final), asr="none", loudness="note")
    assert shot_calls == [(shot_final.resolve(), 2.0, 4.0)]
    assert shot_report["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "fail",
        "reason": None,
    }
    shot_findings = [row for row in shot_report["findings"] if row["check"] == "privacy.secret"]
    assert len(shot_findings) == 1
    assert shot_findings[0]["evidence"]["start_s"] == pytest.approx(2.5 - 1 / 30, abs=1e-5)
    assert shot_findings[0]["evidence"]["end_s"] == pytest.approx(4.0, abs=1e-5)

    # 4. Uncataloged insert named like a camera file ("IMG_1234.mov") still fails safe and is read.
    camname_root, camname_final = _make_project_final(
        tmp_path, "camname-proj", short_render, video_type="talking_head"
    )
    camname_clip = camname_root / "broll/IMG_1234.mov"
    camname_clip.parent.mkdir(parents=True)
    camname_clip.write_bytes(b"uncataloged-screen-recording-named-like-camera")
    camname_timeline = ResolvedTimeline(
        elements=(
            ResolvedElement(
                id="ins-img",
                kind="insert",
                lane="broll",
                start_frame=45,
                end_frame=105,
                layer="front",
                payload={"media": {"path": "broll/IMG_1234.mov", "sha256": "c" * 64}},
            ),
        ),
        findings=(),
        snapped_anchors=(),
        total_frames=180,
        end_hold_frames=0,
    )
    monkeypatch.setattr(
        "yap_studio.project.status.ProjectContext.resolved_timeline",
        lambda self, **kwargs: camname_timeline,
    )
    camname_calls: list[tuple[Path, float, float | None]] = []

    def fake_camname_read(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5,
    ) -> list[tuple[float, ImageText]]:
        del every
        camname_calls.append((Path(path), start_s, end_s))
        line = TextLine(f"API_KEY={secret}", 0.99, (0.1, 0.2, 0.4, 0.05))
        return [(2.0, ImageText(1280, 720, (line,)))]

    monkeypatch.setattr(reader, "read_video", fake_camname_read)
    camname_report = verify(str(camname_final), asr="none", loudness="note")
    assert camname_calls == [(camname_final.resolve(), 1.5, 3.5)]
    assert camname_report["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "fail",
        "reason": None,
    }
