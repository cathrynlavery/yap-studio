"""End-to-end integration of brief checks in yap-studio verify."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import synth

from yap_studio.brief import approve_brief, update_brief
from yap_studio.checks.brief_checks import SCHEMA as BRIEF_SCHEMA
from yap_studio.checks.model import CHECK_IDS
from yap_studio.report import TOP_LEVEL_KEYS, summarize
from yap_studio.verify import _verify, verify


def _write_json(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _make_project(
    root: Path,
    render: Path,
    *,
    words: list[tuple[str, float, float]] | None = None,
) -> Path:
    _write_json(
        root / "project.json",
        {
            "schema": "yap-studio/project@1",
            "name": "sample-video",
            "style": "styles/local.json",
            "takes": [{"id": "t1", "path": "takes/t1.mp4"}],
        },
    )
    cut_media = root / "cut" / "cut.mp4"
    cut_media.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(render, cut_media)
    if words is not None:
        _write_json(
            root / "cut" / "cut-words.json",
            {
                "schema": "yap-studio/cut-words@1",
                "time_base": "output",
                "words_sha256": {"t1": "a" * 64},
                "words": [
                    {
                        "id": f"t1:{index}",
                        "segment": "s1",
                        "text": text,
                        "start": start,
                        "end": end,
                        "conf": 0.95,
                    }
                    for index, (text, start, end) in enumerate(words)
                ],
            },
        )
    return cut_media


@pytest.fixture(scope="module")
def short_vertical_render(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a fast 4 s vertical synthetic render suitable for YouTube Shorts."""
    return synth.calib_source(
        tmp_path_factory.mktemp("verify-brief") / "vertical.mp4",
        seconds=4,
        size="180x320",
    )


@pytest.fixture(scope="module")
def short_horizontal_render(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a fast 4 s horizontal synthetic render that fails YouTube Shorts shape."""
    return synth.calib_source(
        tmp_path_factory.mktemp("verify-brief-horizontal") / "horizontal.mp4",
        seconds=4,
        size="320x180",
    )


def test_verify_runs_brief_checks_reports_missing_must_say_and_roundtrips(
    short_vertical_render: Path, tmp_path: Path
) -> None:
    root = tmp_path / "project"
    words = [
        ("Stop", 0.1, 0.5),
        ("wasting", 0.5, 1.0),
        ("hours", 1.0, 1.5),
        ("on", 1.5, 1.8),
        ("rough", 1.8, 2.2),
        ("cuts.", 2.2, 2.6),
        ("try", 2.8, 3.2),
        ("today", 3.2, 3.8),
    ]
    cut_media = _make_project(root, short_vertical_render, words=words)

    update_brief(
        root,
        {
            "point": "Review cuts faster on your phone",
            "audience": "Solo creators",
            "hook": "Stop wasting hours on rough cuts",
            "ask": "Try it today",
            "platforms": ["YouTube Shorts"],
            "length_s": 5,
            "must_say": ["Review on your phone"],
        },
    )
    update_brief(root, {"notes": "Second revision"})
    approve_brief(root)

    report = verify(str(cut_media), asr="none", loudness="note")

    assert list(report) == TOP_LEVEL_KEYS
    assert set(report["checks"]) == set(CHECK_IDS)
    brief = report["brief"]
    assert brief["schema"] == BRIEF_SCHEMA
    assert brief["ran"] is True
    assert brief["source"] == "plans/brief.json"
    assert brief["revision"] == 2
    assert brief["approved"] is True
    assert brief["met"] == 4
    assert brief["total"] == 5
    assert brief["missing"] == ["must-say 'Review on your phone'"]

    must_say_findings = [row for row in report["findings"] if row["check"] == "brief.must_say"]
    assert len(must_say_findings) == 1
    assert must_say_findings[0]["severity"] == "warn"
    assert "Review on your phone" in must_say_findings[0]["message"]
    assert report["status"] == "warn"

    # Platform presets ran via brief.platform when platform="none".
    for check in ("platform.shape", "platform.duration", "platform.resolution", "platform.fps"):
        assert report["checks"][check]["ran"] is True
        assert report["checks"][check]["status"] == "pass"

    # JSON round-trips cleanly.
    encoded = json.dumps(report, allow_nan=False)
    assert json.loads(encoded) == report

    summary = report["summary"]["text"]
    assert summary == summarize(report)
    assert (
        "  Brief (revision 2, approved): 4 of 5 met. Missing: must-say 'Review on your phone'"
        in summary
    )
    assert "Review on your phone" in summary
    assert "Platform fit: no platform chosen" not in summary


def test_verify_all_brief_checks_met_including_text_hook(
    short_vertical_render: Path, tmp_path: Path
) -> None:
    root = tmp_path / "project"
    words = [
        ("Review", 0.5, 1.0),
        ("on", 1.0, 1.3),
        ("your", 1.3, 1.6),
        ("phone.", 1.6, 2.2),
        ("try", 2.8, 3.2),
        ("today", 3.2, 3.8),
    ]
    cut_media = _make_project(root, short_vertical_render, words=words)
    _write_json(
        root / "plans" / "text-hook.json",
        {
            "schema": "yap-studio/text-hook@1",
            "ideas": [],
            "chosen": "Stop wasting hours on rough cuts",
            "source": "typed",
        },
    )
    update_brief(
        root,
        {
            "point": "Review cuts faster on your phone",
            "audience": "Solo creators",
            "hook": "Stop wasting hours on rough cuts",
            "ask": "Try it today",
            "platforms": ["YouTube Shorts"],
            "length_s": 5,
            "must_say": ["Review on your phone"],
        },
    )

    report = verify(str(cut_media), asr="none", loudness="note")
    assert report["status"] == "pass"
    assert report["brief"]["ran"] is True
    assert report["brief"]["revision"] == 1
    assert report["brief"]["approved"] is False
    assert report["brief"]["met"] == 5
    assert report["brief"]["total"] == 5
    assert report["brief"]["checks"]["brief.hook"]["text_hook"] is True
    assert "  Brief (revision 1, not approved): all 5 met" in report["summary"]["text"]


def test_verify_explicit_platform_does_not_duplicate_platform_findings(
    short_vertical_render: Path, tmp_path: Path
) -> None:
    root = tmp_path / "project"
    cut_media = _make_project(root, short_vertical_render, words=[])
    update_brief(
        root,
        {
            "platforms": ["YouTube Shorts"],
            "length_s": 5,
        },
    )

    matching = verify(str(cut_media), asr="none", loudness="note", platform="shorts")
    assert matching["brief"]["checks"]["brief.platform"]["met"] is True
    assert not [row for row in matching["findings"] if row["check"] == "brief.platform"]

    mismatched = verify(str(cut_media), asr="none", loudness="note", platform="youtube")
    assert mismatched["brief"]["checks"]["brief.platform"]["met"] is False
    info_findings = [row for row in mismatched["findings"] if row["check"] == "brief.platform"]
    assert len(info_findings) == 1
    assert info_findings[0]["severity"] == "info"
    assert "YouTube Shorts" in info_findings[0]["message"]


def test_verify_brief_platform_mismatch_warns_without_platform_and_fails_with_explicit_platform(
    short_horizontal_render: Path, tmp_path: Path
) -> None:
    root = tmp_path / "project"
    cut_media = _make_project(root, short_horizontal_render, words=[])
    update_brief(
        root,
        {
            "platforms": ["YouTube Shorts"],
            "length_s": 5,
        },
    )

    unpinned = verify(str(cut_media), asr="none", loudness="note")
    assert unpinned["status"] != "fail"
    shape_findings = [row for row in unpinned["findings"] if row["check"] == "platform.shape"]
    assert len(shape_findings) == 1
    assert shape_findings[0]["severity"] == "warn"
    assert unpinned["brief"]["checks"]["brief.platform"]["met"] is False

    explicit = verify(str(cut_media), asr="none", loudness="note", platform="shorts")
    assert explicit["status"] == "fail"
    explicit_shape = [row for row in explicit["findings"] if row["check"] == "platform.shape"]
    assert len(explicit_shape) == 1
    assert explicit_shape[0]["severity"] == "fail"


def test_verify_render_outside_project_skips_brief_silently(synth_media) -> None:
    report = verify(str(synth_media.path("clean")), asr="none", loudness="note")
    assert list(report) == TOP_LEVEL_KEYS
    assert report["brief"]["ran"] is False
    assert report["brief"]["reason"] == "no project next to this render"
    assert report["brief"]["met"] == 0
    assert report["brief"]["total"] == 0
    assert "Brief" not in report["summary"]["text"]


def test_verify_project_without_brief_skips_silently(
    short_vertical_render: Path, tmp_path: Path
) -> None:
    cut_media = _make_project(tmp_path / "project", short_vertical_render)
    report = verify(str(cut_media), asr="none", loudness="note")
    assert report["brief"]["ran"] is False
    assert report["brief"]["reason"] == "no brief"
    assert "Brief" not in report["summary"]["text"]


def test_verify_corrupt_brief_is_reported_under_not_checked(
    short_vertical_render: Path, tmp_path: Path
) -> None:
    root = tmp_path / "project"
    cut_media = _make_project(root, short_vertical_render)
    bad = root / "plans" / "brief.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{not valid json", encoding="utf-8")

    report = verify(str(cut_media), asr="none", loudness="note")
    assert report["brief"]["ran"] is False
    assert report["brief"]["source"] == "plans/brief.json"
    assert report["brief"]["reason"].startswith("cannot read the brief:")
    assert "Not checked:" in report["summary"]["text"]
    assert f"  Brief: {report['brief']['reason']}" in report["summary"]["text"]


def test_verify_with_explicit_project_dir_runs_brief_for_assemble_work_render(
    short_vertical_render: Path, tmp_path: Path
) -> None:
    root = tmp_path / "project"
    words = [
        ("Stop", 0.1, 0.5),
        ("wasting", 0.5, 1.0),
        ("hours.", 1.0, 1.5),
        ("try", 2.8, 3.2),
        ("today", 3.2, 3.8),
    ]
    _make_project(root, short_vertical_render, words=words)
    update_brief(
        root,
        {
            "hook": "Stop wasting hours",
            "ask": "Try it today",
            "platforms": ["YouTube Shorts"],
            "length_s": 5,
        },
    )
    update_brief(root, {"notes": "Second revision"})

    temp_render = root / ".yap" / "work" / "assemble-test" / "sample-video.mp4"
    temp_render.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(short_vertical_render, temp_render)

    report = _verify(str(temp_render), asr="none", loudness="note", project_dir=root)
    assert report["brief"]["ran"] is True
    assert report["brief"]["revision"] == 2
    assert report["brief"]["source"] == "plans/brief.json"
    assert report["brief"]["met"] == 4
    assert report["brief"]["total"] == 4

    standalone = verify(str(temp_render), asr="none", loudness="note")
    assert standalone["brief"]["ran"] is False
    assert standalone["brief"]["reason"] == "no project next to this render"
