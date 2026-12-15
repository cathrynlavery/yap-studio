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

    result = verify(str(short_render), asr="none", loudness="note")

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

    result = verify(str(short_render), asr="none", loudness="note")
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
        verify(str(short_render), asr="none", loudness="note")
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

    advised = _verify(str(short_render), asr="none", loudness="note", secrets="advise")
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

    checked = _verify(str(short_render), asr="none", loudness="note", secrets="check")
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

    skipped = _verify(str(short_render), asr="none", loudness="note", secrets="advise")
    assert skipped["status"] != "fail"
    assert skipped["checks"]["privacy.secret"] == {
        "ran": False,
        "status": "skipped",
        "reason": expected,
    }
    assert [row for row in skipped["findings"] if row["check"] == "privacy.secret"] == []

    with pytest.raises(ProcessingError) as caught:
        _verify(str(short_render), asr="none", loudness="note", secrets="check")
    assert caught.value.message == expected

    with pytest.raises(ValidationError) as bad_mode:
        _verify(str(short_render), asr="none", loudness="note", secrets="invalid")  # type: ignore[arg-type]
    assert bad_mode.value.parameter == "secrets"


def test_cut_stage_does_not_block_on_unblurred_secret(
    short_render: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_cut import make_project, write_edit

    root = make_project(tmp_path / "cut-proj", [short_render])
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
    ]
    private_params = inspect.signature(_verify).parameters
    assert private_params["allowed_text"].kind is inspect.Parameter.KEYWORD_ONLY
    assert private_params["allowed_text"].default is None
    assert private_params["secrets"].kind is inspect.Parameter.KEYWORD_ONLY
    assert private_params["secrets"].default == "check"

    schema = REGISTRY["verify"].input_schema()
    assert list(schema["properties"]) == public_params
    assert "allowed_text" not in schema["properties"]
    assert "secrets" not in schema["properties"]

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

    failed = verify(str(unblurred), asr="none", loudness="note")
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

    passed = verify(str(blurred), asr="none", loudness="note")
    assert passed["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "pass",
        "reason": None,
    }
    assert [row for row in passed["findings"] if row["check"] == "privacy.secret"] == []
