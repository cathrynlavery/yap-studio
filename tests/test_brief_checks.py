"""Deterministic brief checks and render-to-brief input discovery."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from yap_studio.brief import approve_brief, update_brief
from yap_studio.checks.brief_checks import (
    SCHEMA,
    brief_inputs,
    brief_line,
    brief_report,
    check_brief,
    skipped_section,
)
from yap_studio.checks.model import BRIEF_CHECK_IDS, CHECK_IDS, Finding
from yap_studio.ffmpeg import MediaInfo
from yap_studio.project.model import Brief, CutWord
from yap_studio.receipt import sha256_file


def _info(
    *,
    width: int = 1080,
    height: int = 1920,
    duration_s: float = 60.0,
    fps: Fraction = Fraction(30, 1),
) -> MediaInfo:
    orientation = "horizontal" if width > height else "vertical" if height > width else "square"
    return MediaInfo(
        path="render.mp4",
        format_name="mov,mp4,m4a,3gp,3g2,mj2",
        duration_s=duration_s,
        format_start_s=0.0,
        has_video=True,
        video_index=0,
        video_codec="h264",
        fps=fps,
        width=width,
        height=height,
        coded_width=width,
        coded_height=height,
        rotation=0,
        orientation=orientation,
        video_frames=round(duration_s * float(fps)),
        video_start_s=0.0,
        video_offset_s=0.0,
        video_duration_s=duration_s,
        has_audio=True,
        audio_index=1,
        audio_codec="aac",
        sample_rate=48000,
        channels=1,
        audio_start_s=0.0,
        audio_offset_s=0.0,
        audio_duration_s=duration_s,
    )


def _words(items: list[tuple[str, float, float]]) -> tuple[CutWord, ...]:
    return tuple(
        CutWord(id=f"t1:{index}", segment="s1", text=text, start=start, end=end, conf=0.95)
        for index, (text, start, end) in enumerate(items)
    )


def _brief(**overrides) -> Brief:
    defaults = {
        "revision": 2,
        "approved_at": "2026-10-05T22:00:00Z",
        "point": "Review cuts faster on your phone",
        "audience": "Solo creators",
        "hook": "Stop wasting hours on rough cuts",
        "ask": "Try it today",
        "platforms": ("YouTube Shorts", "Instagram Reels"),
        "length_s": 60,
        "must_say": ("Review on your phone",),
    }
    defaults.update(overrides)
    return Brief(**defaults)


def _write_json(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _write_version_snapshot(
    root: Path,
    version_id: str,
    *,
    brief_data: dict | None,
    words: list[dict],
) -> Path:
    version_dir = root / "versions" / version_id
    version_dir.mkdir(parents=True, exist_ok=True)
    media_path = version_dir / "media.mp4"
    media_path.write_bytes(b"synthetic-mp4-" + version_id.encode())

    def snap(name: str, payload: object) -> dict[str, str]:
        target = _write_json(version_dir / name, payload)
        return {"file": name, "sha256": sha256_file(target)}

    snapshots: dict[str, object] = {
        "edit": snap(
            "edit.json",
            {
                "schema": "yap-studio/edit@1",
                "words_sha256": {"t1": "a" * 64},
                "segments": [],
                "end_hold_s": 0,
            },
        ),
        "removals": None,
        "spans": snap(
            "spans.json",
            {"sources": {"t1": "../takes/t1.mp4"}, "fps": "30/1", "segments": []},
        ),
        "cut_words": snap(
            "cut-words.json",
            {
                "schema": "yap-studio/cut-words@1",
                "time_base": "output",
                "words_sha256": {"t1": "a" * 64},
                "words": words,
            },
        ),
        "cut_pieces": snap(
            "cut-pieces.json",
            {
                "schema": "yap-studio/version-pieces@1",
                "fps": "30/1",
                "total_frames": 60,
                "pieces": [
                    {
                        "segment": "s1",
                        "take": "t1",
                        "out_f0": 0,
                        "n_frames": 60,
                        "src_t0": "0",
                        "src_t1": "2",
                    }
                ],
            },
        ),
        "timeline": None,
        "layers": None,
        "style": None,
        "taste": None,
    }
    if brief_data is not None:
        snapshots["brief"] = snap("brief.json", brief_data)

    number = int(version_id[1:])
    _write_json(
        version_dir / "manifest.json",
        {
            "schema": "yap-studio/version@1",
            "project": "sample-video",
            "id": version_id,
            "parent": f"v{number - 1}" if number > 1 else None,
            "created_at": "2026-10-05T22:00:00Z",
            "note": None,
            "media": {
                "file": "media.mp4",
                "source": "cut/cut.mp4",
                "sha256": sha256_file(media_path),
                "fps": "30/1",
                "frame_count": 60,
                "duration_s": 2.0,
            },
            "qa": None,
            "snapshots": snapshots,
        },
    )
    return media_path


def test_brief_check_ids_allowed_in_finding_and_not_in_check_ids() -> None:
    assert BRIEF_CHECK_IDS == (
        "brief.length",
        "brief.platform",
        "brief.must_say",
        "brief.ask",
        "brief.hook",
    )
    assert not set(BRIEF_CHECK_IDS).intersection(CHECK_IDS)
    for check_id in BRIEF_CHECK_IDS:
        finding = Finding(check_id, "warn", "Example")
        assert finding.check == check_id


def test_all_five_checks_met_and_section_shape() -> None:
    brief = _brief()
    words = _words([
        ("Stop", 0.1, 0.5),
        ("wasting", 0.6, 1.0),
        ("hours", 1.1, 1.5),
        ("Review", 10.0, 10.4),
        ("on", 10.5, 10.7),
        ("your", 10.8, 11.0),
        ("phone", 11.1, 11.5),
        ("Try", 50.0, 50.4),
        ("it", 50.5, 50.7),
        ("today", 50.8, 51.3),
    ])
    findings, section = check_brief(
        brief,
        words,
        duration_s=61.2,
        info=_info(duration_s=61.2),
        platform="none",
        source="plans/brief.json",
    )
    assert findings == []
    assert section == {
        "schema": SCHEMA,
        "ran": True,
        "reason": None,
        "source": "plans/brief.json",
        "revision": 2,
        "approved": True,
        "met": 5,
        "total": 5,
        "missing": [],
        "checks": {
            "brief.length": {
                "ran": True,
                "met": True,
                "reason": None,
                "duration_s": 61.2,
                "target_s": 60,
                "tolerance_s": 6.0,
            },
            "brief.platform": {
                "ran": True,
                "met": True,
                "reason": None,
                "given": "none",
                "platforms": ["shorts", "reels"],
                "unknown": [],
            },
            "brief.must_say": {
                "ran": True,
                "met": True,
                "reason": None,
                "missing": [],
            },
            "brief.ask": {
                "ran": True,
                "met": True,
                "reason": None,
                "window_start_s": 45.9,
                "found": ["try", "today"],
                "missing": [],
            },
            "brief.hook": {
                "ran": True,
                "met": True,
                "reason": None,
                "found": ["stop", "wasting", "hours"],
                "missing": ["rough", "cuts"],
                "text_hook": False,
            },
        },
    }
    assert brief_line(section) == "all 5 met"
    assert json.loads(json.dumps(section, allow_nan=False)) == section


@pytest.mark.parametrize(
    ("target_s", "duration_s", "expected_met", "expected_tol"),
    [
        (60, 66.0, True, 6.0),
        (60, 54.0, True, 6.0),
        (60, 66.1, False, 6.0),
        (60, 53.9, False, 6.0),
        (20, 25.0, True, 5.0),
        (20, 15.0, True, 5.0),
        (20, 25.1, False, 5.0),
        (20, 14.9, False, 5.0),
    ],
)
def test_length_tolerance_edges(
    target_s: float, duration_s: float, expected_met: bool, expected_tol: float
) -> None:
    brief = Brief(revision=1, approved_at=None, length_s=target_s)
    findings, section = check_brief(brief, None, duration_s=duration_s, info=None)
    row = section["checks"]["brief.length"]
    assert row["ran"] is True
    assert row["met"] is expected_met
    assert row["tolerance_s"] == expected_tol
    if expected_met:
        assert findings == []
        assert section["missing"] == []
    else:
        assert len(findings) == 1
        assert findings[0].check == "brief.length"
        assert findings[0].severity == "warn"
        assert section["missing"] == ["length"]


def test_platform_none_runs_presets_for_brief_platforms_and_returns_findings() -> None:
    brief = Brief(revision=1, approved_at=None, platforms=("YouTube Shorts", "Instagram Reels"))
    # Horizontal 1920x1080 at 24 fps fails Shorts shape and warns Reels fps.
    info = _info(width=1920, height=1080, duration_s=30.0, fps=Fraction(24, 1))
    findings, section = check_brief(brief, None, duration_s=30.0, info=info, platform="none")
    row = section["checks"]["brief.platform"]
    assert row == {
        "ran": True,
        "met": False,
        "reason": None,
        "given": "none",
        "platforms": ["shorts", "reels"],
        "unknown": [],
    }
    assert {item.check for item in findings} == {"platform.shape", "platform.fps"}
    assert all(item.severity != "fail" for item in findings)
    assert section["missing"] == ["platform"]


def test_platform_none_downgrades_preset_fail_to_warn() -> None:
    brief = Brief(revision=1, approved_at=None, platforms=("YouTube Shorts",))
    info = _info(width=1920, height=1080, duration_s=30.0)
    findings, section = check_brief(brief, None, duration_s=30.0, info=info, platform="none")
    shape_findings = [item for item in findings if item.check == "platform.shape"]
    assert len(shape_findings) == 1
    assert shape_findings[0].severity == "warn"
    assert all(item.severity != "fail" for item in findings)
    assert section["checks"]["brief.platform"]["met"] is False


def test_platform_given_in_brief_decides_met_without_duplicating_findings() -> None:
    brief = Brief(revision=1, approved_at=None, platforms=("YT Shorts", "IG Reels"))
    ok_info = _info(width=1080, height=1920, duration_s=45.0, fps=Fraction(30, 1))
    findings, section = check_brief(brief, None, duration_s=45.0, info=ok_info, platform="shorts")
    assert findings == []
    assert section["checks"]["brief.platform"]["met"] is True
    assert section["checks"]["brief.platform"]["platforms"] == ["shorts", "reels"]

    bad_info = _info(width=1920, height=1080, duration_s=45.0, fps=Fraction(30, 1))
    findings, section = check_brief(brief, None, duration_s=45.0, info=bad_info, platform="shorts")
    assert findings == []
    assert section["checks"]["brief.platform"]["met"] is False
    assert section["missing"] == ["platform"]


def test_platform_given_not_in_brief_emits_info_note() -> None:
    brief = Brief(revision=1, approved_at=None, platforms=("YouTube Shorts", "Instagram Reels"))
    info = _info(width=1920, height=1080, duration_s=45.0)
    findings, section = check_brief(brief, None, duration_s=45.0, info=info, platform="youtube")
    assert len(findings) == 1
    assert findings[0].check == "brief.platform"
    assert findings[0].severity == "info"
    assert "YouTube" in findings[0].message
    assert "YouTube Shorts" in findings[0].message
    assert "Instagram Reels" in findings[0].message
    assert section["checks"]["brief.platform"]["met"] is False
    assert section["missing"] == ["platform"]


def test_platform_unknown_names_and_aliases() -> None:
    unknown_only = Brief(revision=1, approved_at=None, platforms=("LinkedIn", "Threads"))
    findings, section = check_brief(
        unknown_only, None, duration_s=30.0, info=_info(duration_s=30.0), platform="none"
    )
    assert findings == []
    assert section["checks"]["brief.platform"] == {
        "ran": False,
        "met": None,
        "reason": "no platform preset for LinkedIn, Threads",
    }

    mixed = Brief(
        revision=1, approved_at=None, platforms=("tiktok", "IG", "reel", "Substack")
    )
    findings, section = check_brief(
        mixed, None, duration_s=30.0, info=_info(duration_s=30.0), platform="none"
    )
    assert findings == []
    assert section["checks"]["brief.platform"] == {
        "ran": True,
        "met": True,
        "reason": None,
        "given": "none",
        "platforms": ["tiktok", "reels"],
        "unknown": ["Substack"],
    }


def test_platform_skipped_when_no_brief_platform_or_no_media_info() -> None:
    no_plat = Brief(revision=1, approved_at=None, length_s=30)
    _, section = check_brief(no_plat, None, duration_s=30.0, info=_info(duration_s=30.0))
    assert section["checks"]["brief.platform"] == {
        "ran": False,
        "met": None,
        "reason": "the brief names no platform",
    }

    with_plat = Brief(revision=1, approved_at=None, platforms=("tiktok",))
    _, section = check_brief(with_plat, None, duration_s=30.0, info=None)
    assert section["checks"]["brief.platform"] == {
        "ran": False,
        "met": None,
        "reason": "no media facts",
    }


def test_must_say_fuzzy_spelling_punctuation_case_and_missing() -> None:
    brief = Brief(
        revision=1,
        approved_at=None,
        must_say=(
            "Review on your phone",
            "Don’t skip this step!",
            "Link in the description",
        ),
    )
    words = _words([
        ("You", 1.0, 1.2),
        ("can", 1.3, 1.5),
        ("review", 1.6, 2.0),
        ("on", 2.1, 2.2),
        ("your", 2.3, 2.5),
        ("fone,", 2.6, 3.0),
        ("seriously.", 3.1, 3.5),
        ("DON'T", 4.0, 4.3),
        ("skip", 4.4, 4.7),
        ("this", 4.8, 5.0),
        ("step", 5.1, 5.4),
    ])
    findings, section = check_brief(brief, words, duration_s=10.0, info=None)
    row = section["checks"]["brief.must_say"]
    assert row == {
        "ran": True,
        "met": False,
        "reason": None,
        "missing": ["Link in the description"],
    }
    assert section["missing"] == ["must-say 'Link in the description'"]
    assert len(findings) == 1
    assert findings[0].check == "brief.must_say"
    assert findings[0].severity == "warn"
    assert "Link in the description" in findings[0].message


def test_must_say_matches_split_and_merged_token_windows() -> None:
    brief = Brief(
        revision=1,
        approved_at=None,
        must_say=("YouTube Studio", "review on your phone"),
    )
    # "You Tube Studio" (n+1 tokens) and "review your phone" (n-1 tokens).
    words = _words([
        ("Open", 0.5, 0.8),
        ("You", 0.9, 1.1),
        ("Tube", 1.2, 1.5),
        ("Studio", 1.6, 2.0),
        ("then", 2.1, 2.3),
        ("review", 2.4, 2.8),
        ("your", 2.9, 3.1),
        ("phone", 3.2, 3.6),
    ])
    findings, section = check_brief(brief, words, duration_s=10.0, info=None)
    assert findings == []
    assert section["checks"]["brief.must_say"]["met"] is True


@pytest.mark.parametrize(("line", "met"), [
    ("Now it’s done.", False),
    ("Please comment done.", True),
    ("Comment done.", True),
    ("Can you comment done?", True),
    ("If you finished, please comment done.", True),
    ("If you finished, comment done.", True),
    ("No pressure, comment done.", True),
    ("Don't worry, comment done.", True),
    ("Thanks for watching can you comment done", True),
    ("People comment done all the time.", False),
    ("Many viewers comment done.", False),
    ("You comment done every week.", False),
    ("I saw people comment done.", False),
    ("Don't comment done.", False),
    ("Do not comment done.", False),
    ("Comment not done.", False),
    ("The comment was done.", False),
    ("Comment later. Now it’s done.", False),
    ("Comment below and I'm done.", False),
    ("Comment the word done.", True),
    ("Write done below.", False),
    ("Comment something else.", False),
])
def test_closing_action_and_object(line: str, met: bool) -> None:
    brief = Brief(revision=1, approved_at=None, ask="Comment done")
    words = _words([(text, i, i + .5) for i, text in enumerate(line.split())])
    findings, section = check_brief(brief, words, duration_s=10, info=None)
    assert section["checks"]["brief.ask"]["met"] is met
    if met:
        assert not findings
    else:
        warning, = findings
        assert warning.severity == "warn"
        assert line.split(".")[0] in warning.message


@pytest.mark.parametrize(("ask", "line"), [
    ("Send feedback", "Send it to me for feedback"),
    ("Send it to me", "Send it to them"),
    ("Comment X", "Comment Y"),
    ("Share this video", "Share my video"),
])
def test_request_requires_the_specified_object(ask: str, line: str) -> None:
    brief = Brief(revision=1, approved_at=None, ask=ask)
    words = _words([(text, i, i + .5) for i, text in enumerate(line.split())])
    findings, section = check_brief(brief, words, duration_s=10, info=None)
    assert findings and not section["checks"]["brief.ask"]["met"]


@pytest.mark.parametrize("ask", ["Share this video", "Send it to me", "Download your guide"])
def test_spoken_request_uses_the_same_words_as_the_brief(ask: str) -> None:
    brief = Brief(revision=1, approved_at=None, ask=ask)
    words = _words([(text, i, i + .5) for i, text in enumerate(ask.split())])
    findings, section = check_brief(brief, words, duration_s=10, info=None)
    assert not findings and section["checks"]["brief.ask"]["met"]


def test_negation_still_counts_across_a_pause() -> None:
    brief = Brief(revision=1, approved_at=None, ask="Comment done")
    words = _words([("Do", 0, .3), ("not", .3, .6), ("comment", 1.5, 1.9), ("done", 2, 2.3)])
    findings, section = check_brief(brief, words, duration_s=10, info=None)
    assert findings and not section["checks"]["brief.ask"]["met"]


@pytest.mark.parametrize("gap", [0.0, 1.0])
def test_ask_cannot_borrow_an_object_from_a_different_statement(gap: float) -> None:
    brief = Brief(revision=1, approved_at=None, ask="Comment done")
    words = _words([("Comment", 0, .3), ("below", .3, .6),
                    ("I'm", .6 + gap, .9 + gap), ("done", .9 + gap, 1.3 + gap)])
    words = words[:2] + tuple(replace(w, segment="s2") for w in words[2:])
    findings, section = check_brief(brief, words, duration_s=10, info=None)
    assert findings and not section["checks"]["brief.ask"]["met"]


def test_ask_after_a_pause_can_span_an_edit() -> None:
    brief = Brief(revision=1, approved_at=None, ask="Download the checklist below")
    words = _words([("Thanks", 0, .3), ("download", 1, 1.3), ("the", 1.3, 1.4),
                    ("checklist", 1.4, 1.9), ("below", 2, 2.3)])
    for closing in (words, words[:3] + tuple(replace(w, segment="s2") for w in words[3:])):
        findings, section = check_brief(brief, closing, duration_s=10, info=None)
        assert not findings and section["checks"]["brief.ask"]["met"]


def test_intentional_no_ask_does_not_count_toward_the_score() -> None:
    brief = Brief(revision=1, approved_at=None, ask="No ask", length_s=10)
    findings, section = check_brief(brief, [], duration_s=10, info=None)
    assert not findings
    assert section["checks"]["brief.ask"]["ran"] is False
    assert section["total"] == section["met"] == 1


def test_ask_in_tail_window_met_and_too_early_missed() -> None:
    brief = Brief(revision=1, approved_at=None, ask="Download the checklist below")
    # duration=60 -> window_start = max(0, min(45, 45)) = 45.0
    early_words = _words([
        ("Download", 10.0, 10.5),
        ("the", 10.6, 10.8),
        ("checklist", 10.9, 11.4),
        ("below", 11.5, 11.9),
        ("Thanks", 55.0, 55.5),
    ])
    findings, section = check_brief(brief, early_words, duration_s=60.0, info=None)
    row = section["checks"]["brief.ask"]
    assert row["ran"] is True
    assert row["met"] is False
    assert row["window_start_s"] == 45.0
    assert row["found"] == []
    assert row["missing"] == ["download", "checklist", "below"]
    assert len(findings) == 1
    assert findings[0].check == "brief.ask"
    assert findings[0].severity == "warn"
    assert findings[0].time_s == 45.0
    assert section["missing"] == ["ask"]

    # Two of three keywords in tail window (including a fuzzy match "checklists") -> met.
    tail_words = _words([
        ("Intro", 1.0, 1.5),
        ("Download", 46.0, 46.5),
        ("checklists", 46.6, 47.2),
    ])
    findings, section = check_brief(brief, tail_words, duration_s=60.0, info=None)
    assert findings == []
    assert section["checks"]["brief.ask"]["met"] is True
    assert section["checks"]["brief.ask"]["found"] == ["download", "checklist"]
    assert section["checks"]["brief.ask"]["missing"] == ["below"]


def test_ask_fifteen_second_floor_on_short_video() -> None:
    brief = Brief(revision=1, approved_at=None, ask="Subscribe now")
    # 12 s video: last 25% would be 9..12, but 15 s floor sets window_start = 0.0.
    words = _words([
        ("Subscribe", 1.0, 1.5),
        ("right", 2.0, 2.3),
        ("away", 2.4, 2.8),
    ])
    findings, section = check_brief(brief, words, duration_s=12.0, info=None)
    assert findings == []
    assert section["checks"]["brief.ask"]["window_start_s"] == 0.0
    assert section["checks"]["brief.ask"]["met"] is True

    # 40 s video: last 25% is 30..40 (10 s), but 15 s floor gives 25..40.
    words_40 = _words([("Subscribe", 26.0, 26.5)])
    findings, section = check_brief(brief, words_40, duration_s=40.0, info=None)
    assert findings == []
    assert section["checks"]["brief.ask"]["window_start_s"] == 25.0
    assert section["checks"]["brief.ask"]["met"] is True


def test_hook_first_five_seconds_text_hook_and_info_miss() -> None:
    brief = Brief(revision=1, approved_at=None, hook="Stop wasting hours editing")

    # Spoken in first 5 s -> met.
    spoken = _words([
        ("Stop", 0.2, 0.5),
        ("wasting", 0.6, 1.0),
        ("time", 1.1, 1.4),
    ])
    findings, section = check_brief(brief, spoken, duration_s=30.0, info=None)
    assert findings == []
    assert section["checks"]["brief.hook"]["met"] is True
    assert section["checks"]["brief.hook"]["text_hook"] is False

    # Spoken only at 5.0 s or later -> missed with info finding at time_s 0.
    late = _words([
        ("Hello", 0.2, 0.5),
        ("Stop", 5.0, 5.4),
        ("wasting", 5.5, 5.9),
        ("hours", 6.0, 6.4),
    ])
    findings, section = check_brief(brief, late, duration_s=30.0, info=None)
    assert len(findings) == 1
    assert findings[0].check == "brief.hook"
    assert findings[0].severity == "info"
    assert findings[0].time_s == 0.0
    assert section["checks"]["brief.hook"]["met"] is False
    assert section["checks"]["brief.hook"]["text_hook"] is False
    assert section["missing"] == ["hook"]

    # Same late spoken words, but chosen text hook carries the hook -> met.
    findings, section = check_brief(
        brief, late, duration_s=30.0, info=None, hook_text="Stop wasting hours on edits"
    )
    assert findings == []
    assert section["checks"]["brief.hook"]["met"] is True
    assert section["checks"]["brief.hook"]["text_hook"] is True


def test_no_words_skips_transcript_checks_only() -> None:
    brief = _brief()
    findings, section = check_brief(
        brief, None, duration_s=60.0, info=_info(duration_s=60.0), platform="none"
    )
    assert findings == []
    assert section["ran"] is True
    assert section["met"] == 2
    assert section["total"] == 2
    assert section["checks"]["brief.length"]["ran"] is True
    assert section["checks"]["brief.platform"]["ran"] is True
    for check_id in ("brief.must_say", "brief.ask", "brief.hook"):
        assert section["checks"][check_id] == {
            "ran": False,
            "met": None,
            "reason": "no transcript",
        }
    assert brief_line(section) == "all 2 met"


def test_unset_brief_fields_have_expected_skip_reasons() -> None:
    empty = Brief(revision=1, approved_at=None, point="Only a point")
    findings, section = check_brief(empty, _words([]), duration_s=30.0, info=_info())
    assert findings == []
    assert section["ran"] is False
    assert section["met"] == 0
    assert section["total"] == 0
    assert brief_line(section) is None
    assert section["checks"] == {
        "brief.length": {"ran": False, "met": None, "reason": "the brief has no length"},
        "brief.platform": {"ran": False, "met": None, "reason": "the brief names no platform"},
        "brief.must_say": {"ran": False, "met": None, "reason": "the brief has no must-say lines"},
        "brief.ask": {"ran": False, "met": None, "reason": "the brief has no ask"},
        "brief.hook": {"ran": False, "met": None, "reason": "the brief has no hook"},
    }


def test_ask_stopwords_fallback_and_short_token_exact_match() -> None:
    # All tokens are stopwords -> falls back to all tokens.
    brief = Brief(revision=1, approved_at=None, ask="Just do it")
    words = _words([("Just", 8.0, 8.3), ("do", 8.4, 8.6)])
    findings, section = check_brief(brief, words, duration_s=10.0, info=None)
    assert findings == []
    assert section["checks"]["brief.ask"]["met"] is True
    assert section["checks"]["brief.ask"]["found"] == ["just", "do"]

    # Tokens shorter than 4 chars require exact equality (no fuzzy match for "try" vs "dry").
    short_ask = Brief(revision=1, approved_at=None, ask="Try it")
    near_words = _words([("dry", 8.0, 8.4)])
    findings, section = check_brief(short_ask, near_words, duration_s=10.0, info=None)
    assert len(findings) == 1
    assert findings[0].severity == "warn"
    assert section["checks"]["brief.ask"]["met"] is False


def test_brief_findings_are_never_fail() -> None:
    brief = _brief(
        length_s=60,
        platforms=("YouTube Shorts",),
        must_say=("First required line", "Second required line"),
        ask="Subscribe today",
        hook="Stop wasting hours",
    )
    words = _words([("unrelated", 1.0, 1.5), ("chatter", 50.0, 50.5)])
    findings, section = check_brief(
        brief,
        words,
        duration_s=95.0,
        info=_info(width=1920, height=1080, duration_s=95.0),
        platform="youtube",
    )
    assert [(item.check, item.severity) for item in findings] == [
        ("brief.length", "warn"),
        ("brief.platform", "info"),
        ("brief.must_say", "warn"),
        ("brief.must_say", "warn"),
        ("brief.ask", "warn"),
        ("brief.hook", "info"),
    ]
    assert all(item.severity != "fail" for item in findings)
    assert section["met"] == 0
    assert section["total"] == 5
    assert section["missing"] == [
        "length",
        "platform",
        "must-say 'First required line'",
        "must-say 'Second required line'",
        "ask",
        "hook",
    ]
    assert brief_line(section) == (
        "0 of 5 met. Missing: length, platform, "
        "must-say 'First required line', must-say 'Second required line', ask, hook"
    )


def test_skipped_section_and_brief_line() -> None:
    section = skipped_section("no brief")
    assert section == {
        "schema": SCHEMA,
        "ran": False,
        "reason": "no brief",
        "source": None,
        "revision": None,
        "approved": None,
        "met": 0,
        "total": 0,
        "missing": [],
        "checks": {
            check_id: {"ran": False, "met": None, "reason": "no brief"}
            for check_id in BRIEF_CHECK_IDS
        },
    }
    assert brief_line(section) is None


def test_brief_inputs_discovery_live_version_and_errors(tmp_path: Path) -> None:
    # 1. No project next to this render.
    standalone = tmp_path / "loose" / "clip.mp4"
    standalone.parent.mkdir(parents=True)
    standalone.write_bytes(b"mp4")
    assert brief_inputs(standalone) == (
        None,
        None,
        None,
        None,
        "no project next to this render",
    )

    # 2. Project with no brief yet.
    root = tmp_path / "proj"
    _write_json(
        root / "project.json",
        {
            "schema": "yap-studio/project@1",
            "name": "sample-video",
            "takes": [{"id": "t1", "path": "takes/t1.mp4"}],
        },
    )
    cut_media = root / "cut" / "cut.mp4"
    cut_media.parent.mkdir(parents=True)
    cut_media.write_bytes(b"cut")
    assert brief_inputs(cut_media) == (None, None, None, None, "no brief")

    # 3. Live brief without cut-words yet returns words=None.
    update_brief(
        root,
        {
            "point": "Ship fast",
            "audience": "Creators",
            "hook": "Original live hook",
            "ask": "Try it today",
            "platforms": ["YouTube Shorts"],
            "length_s": 45,
        },
    )
    approve_brief(root)
    brief, words, hook_text, source, skip_reason = brief_inputs(cut_media)
    assert skip_reason is None
    assert source == "plans/brief.json"
    assert brief is not None and brief.approved
    assert words is None and hook_text is None

    # Adding cut words and chosen text hook loads both.
    _write_json(
        root / "cut" / "cut-words.json",
        {
            "schema": "yap-studio/cut-words@1",
            "time_base": "output",
            "words_sha256": {"t1": "a" * 64},
            "words": [
                {
                    "id": "t1:0", "segment": "s1", "text": "Live",
                    "start": 0.1, "end": 0.5, "conf": 0.9,
                }
            ],
        },
    )
    _write_json(
        root / "plans" / "text-hook.json",
        {
            "schema": "yap-studio/text-hook@1",
            "ideas": [],
            "chosen": "Ship faster today",
            "source": "typed",
        },
    )
    brief, words, hook_text, source, skip_reason = brief_inputs(cut_media)
    assert skip_reason is None
    assert source == "plans/brief.json"
    assert brief is not None and brief.hook == "Original live hook" and brief.approved
    assert words is not None and [w.text for w in words] == ["Live"]
    assert hook_text == "Ship faster today"

    # Invalid text-hook.json is ignored rather than failing brief checks.
    (root / "plans" / "text-hook.json").write_text("{broken json", encoding="utf-8")
    brief, words, hook_text, source, skip_reason = brief_inputs(cut_media)
    assert skip_reason is None and brief is not None and hook_text is None

    # 4. Version folder uses its own immutable brief & cut-words snapshot, not later live edits.
    v1_brief = {
        "schema": "yap-studio/brief@1",
        "revision": 1,
        "approved_at": "2026-10-05T22:00:00Z",
        "hook": "Snapshot v1 hook",
        "length_s": 30,
    }
    v1_media = _write_version_snapshot(
        root,
        "v1",
        brief_data=v1_brief,
        words=[
            {
                "id": "t1:0", "segment": "s1", "text": "Snapshot",
                "start": 0.2, "end": 0.6, "conf": 0.9,
            }
        ],
    )
    update_brief(root, {"hook": "Edited live hook"})
    brief, words, hook_text, source, skip_reason = brief_inputs(v1_media)
    assert skip_reason is None
    assert source == "versions/v1/brief.json"
    assert brief is not None and brief.hook == "Snapshot v1 hook" and brief.revision == 1
    assert words is not None and [w.text for w in words] == ["Snapshot"]

    # Version without a brief snapshot reports "no brief" instead of falling back to live brief.
    v2_media = _write_version_snapshot(root, "v2", brief_data=None, words=[])
    assert brief_inputs(v2_media) == (None, None, None, None, "no brief")

    # 5. Corrupt live brief returns a "cannot read the brief: ..." skip reason.
    (root / "plans" / "brief.json").write_text("{not valid json", encoding="utf-8")
    brief, words, hook_text, source, skip_reason = brief_inputs(cut_media)
    assert brief is None and words is None and hook_text is None
    assert source == "plans/brief.json"
    assert skip_reason is not None and skip_reason.startswith("cannot read the brief: ")


def test_brief_inputs_explicit_project_dir(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    _write_json(
        root / "project.json",
        {
            "schema": "yap-studio/project@1",
            "name": "sample-video",
            "takes": [{"id": "t1", "path": "takes/t1.mp4"}],
        },
    )
    update_brief(
        root,
        {
            "hook": "Explicit project hook",
            "ask": "Try it today",
            "length_s": 45,
        },
    )
    _write_json(
        root / "cut" / "cut-words.json",
        {
            "schema": "yap-studio/cut-words@1",
            "time_base": "output",
            "words_sha256": {"t1": "a" * 64},
            "words": [
                {
                    "id": "t1:0", "segment": "s1", "text": "Explicit",
                    "start": 0.1, "end": 0.5, "conf": 0.9,
                }
            ],
        },
    )
    temp_media = root / ".yap" / "work" / "assemble-test" / "sample-video.mp4"
    temp_media.parent.mkdir(parents=True)
    temp_media.write_bytes(b"mp4")

    # Without project_dir, four levels below root does not reach project.json.
    assert brief_inputs(temp_media) == (
        None,
        None,
        None,
        None,
        "no project next to this render",
    )

    brief, words, hook_text, source, skip_reason = brief_inputs(temp_media, project_dir=root)
    assert skip_reason is None
    assert source == "plans/brief.json"
    assert brief is not None and brief.hook == "Explicit project hook"
    assert words is not None and [w.text for w in words] == ["Explicit"]
    assert hook_text is None

    # Media outside root also resolves live brief when project_dir is provided.
    outside = tmp_path / "elsewhere" / "clip.mp4"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"mp4")
    brief, words, hook_text, source, skip_reason = brief_inputs(outside, project_dir=root)
    assert skip_reason is None
    assert source == "plans/brief.json"
    assert brief is not None and brief.hook == "Explicit project hook"
    assert words is not None and [w.text for w in words] == ["Explicit"]

    # Folder without project.json returns the standard skip reason.
    not_a_project = tmp_path / "empty"
    not_a_project.mkdir()
    assert brief_inputs(temp_media, project_dir=not_a_project) == (
        None,
        None,
        None,
        None,
        "no project next to this render",
    )


def test_brief_report_skips_without_brief_and_matches_check_brief(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    _write_json(
        root / "project.json",
        {
            "schema": "yap-studio/project@1",
            "name": "sample-video",
            "takes": [{"id": "t1", "path": "takes/t1.mp4"}],
        },
    )
    _write_json(
        root / "cut" / "cut-words.json",
        {
            "schema": "yap-studio/cut-words@1",
            "time_base": "output",
            "words_sha256": {"t1": "a" * 64},
            "words": [
                {
                    "id": "t1:0", "segment": "s1", "text": "Stop",
                    "start": 0.1, "end": 0.5, "conf": 0.9,
                },
                {
                    "id": "t1:1", "segment": "s1", "text": "today",
                    "start": 3.0, "end": 3.5, "conf": 0.9,
                },
            ],
        },
    )
    media = root / "cut" / "cut.mp4"
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(b"mp4")
    info = _info(duration_s=4.0)

    # Project without a brief returns the skipped "no brief" section.
    findings, section = brief_report(media, info, platform="none")
    assert findings == []
    assert section == skipped_section("no brief", source=None)

    # Project with a brief matches check_brief exactly.
    update_brief(
        root,
        {
            "point": "Show brief_report matches check_brief",
            "audience": "Solo creators",
            "hook": "Stop scrolling",
            "ask": "Try today",
            "platforms": ["YouTube Shorts"],
            "length_s": 5,
            "must_say": ["Stop today"],
        },
    )
    approve_brief(root)
    brief, words, hook_text, source, reason = brief_inputs(media)
    assert brief is not None and reason is None
    expected_findings, expected_section = check_brief(
        brief,
        words,
        duration_s=info.duration_s,
        info=info,
        platform="none",
        hook_text=hook_text,
        source=source,
    )
    assert brief_report(media, info, platform="none") == (expected_findings, expected_section)

    # None info passes duration_s=None cleanly.
    expected_no_info = check_brief(
        brief,
        words,
        duration_s=None,
        info=None,
        platform="none",
        hook_text=hook_text,
        source=source,
    )
    assert brief_report(media, None, platform="none") == expected_no_info
