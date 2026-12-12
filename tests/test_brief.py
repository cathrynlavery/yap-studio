"""Per-video brief contract, updates, approval state, text round-trips, and memo speech."""

from __future__ import annotations

import json
import shlex
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from test_status import _edit, _finish_cut, _finish_fillers, _finish_ingest
from test_status import project as status_project

from yap_studio import brief as brief_mod
from yap_studio import cli
from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.project.model import (
    SCHEMAS_DIR,
    Brief,
    Project,
    ProjectFileError,
    Take,
    parse_document,
)
from yap_studio.project.status import status as project_status
from yap_studio.transcript import Transcript, Word

__all__ = ["status_project"]


def _schema() -> dict[str, Any]:
    return json.loads((SCHEMAS_DIR / "brief.schema.json").read_bytes())


def _full_brief_data() -> dict[str, Any]:
    return {
        "schema": "yap-studio/brief@1",
        "revision": 2,
        "approved_at": "2026-04-10T15:30:00Z",
        "point": "One clear takeaway for the viewer.",
        "audience": "Solo founders shipping daily videos",
        "hook": "Stop re-recording the same intro five times.",
        "ask": "Try the checklist on your next shoot.",
        "platforms": ["tiktok", "reels", "LinkedIn"],
        "length_s": 45,
        "must_say": ["Ship before it feels ready.", "Keep one point per clip."],
        "notes": "Keep energy conversational.\nShow the timer on screen.",
        "transcript": "Hey so the main point of this video is one clear takeaway.",
    }


def _complete_fields() -> dict[str, Any]:
    return {
        "point": "One clear takeaway for the viewer.",
        "audience": "Solo founders",
        "hook": "Stop re-recording your intro.",
        "ask": "Grab the template in the link.",
        "platforms": ["tiktok", "reels"],
        "length_s": 45,
    }


class CountingBackend:
    name = "parakeet-mlx"
    model = "test-model"
    engine_version: str | None = "test-version"
    notice: str | None = None

    def __init__(self, text: str = "Keep the story focused on one clear idea.") -> None:
        self.calls: list[list[Path]] = []
        self.words = [
            Word(token, 0.1 + i * 0.2, 0.25 + i * 0.2)
            for i, token in enumerate(text.split())
        ]

    def version(self) -> str | None:
        return self.engine_version

    def download_notice(self) -> str | None:
        return self.notice

    def prefetch(self) -> None:
        pass

    def transcribe_many(self, paths, *, language=None) -> dict[Path, Transcript]:
        del language
        self.calls.append(list(paths))
        return {
            path: Transcript(list(self.words), "en", self.name, self.model, 2.0)
            for path in paths
        }


def test_brief_schema_validates_full_and_rejects_invalid() -> None:
    schema = _schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    full = _full_brief_data()
    jsonschema.validate(full, schema)
    model = parse_document("brief", full)
    assert isinstance(model, Brief)
    assert model.approved is True
    with pytest.raises(FrozenInstanceError):
        model.revision = 9  # type: ignore[misc]

    bad_cases = [
        {**full, "extra": "nope"},
        {**full, "revision": 0},
        {**full, "revision": True},
        {**full, "point": ""},
        {**full, "point": "   \t  "},
        {**full, "approved_at": "2026-04-10"},
        {**full, "platforms": ["tiktok", "tiktok"]},
        {**full, "platforms": []},
        {**full, "length_s": 0},
        {**full, "length_s": 7201},
        {**full, "length_s": True},
        {**full, "must_say": []},
        {**full, "notes": "   \n  "},
    ]
    for bad in bad_cases:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, schema)
        with pytest.raises(ProjectFileError):
            parse_document("brief", bad)


def test_brief_to_dict_round_trip() -> None:
    full = parse_document("brief", _full_brief_data())
    assert isinstance(full, Brief)
    dumped = full.to_dict()
    assert dumped == _full_brief_data()
    assert parse_document("brief", dumped) == full
    jsonschema.validate(dumped, _schema())

    minimal = Brief(revision=1, approved_at=None)
    assert minimal.approved is False
    assert minimal.to_dict() == {
        "schema": "yap-studio/brief@1",
        "revision": 1,
        "approved_at": None,
    }
    assert parse_document("brief", minimal.to_dict()) == minimal
    jsonschema.validate(minimal.to_dict(), _schema())


def test_load_brief_missing_and_corrupt(tmp_path: Path) -> None:
    assert brief_mod.load_brief(tmp_path) is None
    target = tmp_path / brief_mod.BRIEF_FILE
    target.parent.mkdir(parents=True)
    target.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProjectFileError) as caught:
        brief_mod.load_brief(tmp_path)
    assert brief_mod.BRIEF_FILE in str(caught.value)

    target.write_text('{"schema": "yap-studio/brief@1", "revision": 0, "approved_at": null}')
    with pytest.raises(ProjectFileError) as caught:
        brief_mod.load_brief(tmp_path)
    assert brief_mod.BRIEF_FILE in str(caught.value)


def test_update_approve_edit_and_noop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    created, changed = brief_mod.update_brief(
        tmp_path,
        {
            **_complete_fields(),
            "point": "  One   clear\ntakeaway  for the viewer. ",
            "must_say": ["  First  line  ", "   ", "Second line"],
            "notes": "  Line one.\n\n  Line two.  \n",
            "transcript": "  Raw memo\nline two  ",
        },
    )
    assert changed is True
    assert created.revision == 1
    assert created.approved is False
    assert created.approved_at is None
    assert created.point == "One clear takeaway for the viewer."
    assert created.must_say == ("First line", "Second line")
    assert created.notes == "Line one.\n\n  Line two."
    assert created.transcript == "Raw memo\nline two"
    assert brief_mod.load_brief(tmp_path) == created

    fixed_time = datetime(2026, 4, 15, 18, 5, 9, tzinfo=timezone(timedelta(hours=2)))
    approved, did_approve = brief_mod.approve_brief(tmp_path, now=lambda: fixed_time)
    assert did_approve is True
    assert approved.revision == 1
    assert approved.approved is True
    assert approved.approved_at == "2026-04-15T16:05:09Z"

    # Approving an already-approved brief is a no-op with no write.
    def fail_write(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("should not write on no-op")

    monkeypatch.setattr("yap_studio.paths.atomic_write_text", fail_write)
    same, did_approve = brief_mod.approve_brief(
        tmp_path, now=lambda: datetime(2026, 5, 1, tzinfo=UTC)
    )
    assert did_approve is False
    assert same == approved

    # An identical update is a no-op: no write, revision unchanged, approval kept.
    same, changed = brief_mod.update_brief(
        tmp_path, {"point": "One   clear takeaway for the viewer.", "hook": None}
    )
    assert changed is False
    assert same == approved
    assert same.revision == 1
    assert same.approved_at == "2026-04-15T16:05:09Z"

    # Editing an approved brief bumps revision and clears approval.
    monkeypatch.undo()
    edited, changed = brief_mod.update_brief(tmp_path, {"hook": "Start with the result."})
    assert changed is True
    assert edited.revision == 2
    assert edited.approved is False
    assert edited.approved_at is None
    assert edited.hook == "Start with the result."
    assert brief_mod.load_brief(tmp_path) == edited


def test_update_clears_fields_and_rejects_bad_inputs(tmp_path: Path) -> None:
    brief_mod.update_brief(
        tmp_path,
        {**_complete_fields(), "must_say": ["say this"], "notes": "note", "transcript": "spoken"},
    )
    cleared, changed = brief_mod.update_brief(
        tmp_path,
        {"notes": "", "must_say": [], "platforms": "", "length_s": "", "point": "   "},
    )
    assert changed is True
    assert cleared.revision == 2
    assert cleared.notes is None
    assert cleared.must_say == ()
    assert cleared.platforms == ()
    assert cleared.length_s is None
    assert cleared.point is None
    assert cleared.audience == "Solo founders"
    assert brief_mod.missing_fields(cleared) == ["point", "platforms", "length_s"]

    for bad_changes in (
        {"unknown": "x"},
        {"length_s": True},
        {"length_s": 0},
        {"length_s": -10},
        {"length_s": float("nan")},
        {"length_s": "45"},
        {"platforms": "tiktok"},
        {"platforms": ["tiktok", "tiktok"]},
        {"point": 123},
    ):
        with pytest.raises(ValidationError):
            brief_mod.update_brief(tmp_path, bad_changes)


def test_approve_refuses_when_missing_brief_or_fields(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match=r"yap-studio brief set DIR"):
        brief_mod.approve_brief(tmp_path)

    brief_mod.update_brief(tmp_path, {"point": "One point.", "audience": "Creators"})
    with pytest.raises(ValidationError) as caught:
        brief_mod.approve_brief(tmp_path)
    message = str(caught.value)
    for word in ("hook", "ask", "platforms", "length"):
        assert word in message
    assert "point" not in message and "audience" not in message


def test_format_and_parse_brief_round_trip(tmp_path: Path) -> None:
    original = Brief(
        revision=1,
        approved_at=None,
        point="Teach one habit per video.",
        audience="Busy makers",
        hook="Why your checklists fail by Wednesday.",
        ask="Comment your hardest habit.",
        platforms=("tiktok", "reels"),
        length_s=45.0,
        must_say=("Rule 1: keep it under a minute.", "Show the real notebook."),
        notes="Keep cuts snappy.\n\nLeave room for captions at the bottom.",
        transcript="This transcript must never appear in formatted text.",
    )
    formatted = brief_mod.format_brief(original)
    assert formatted == (
        "Point: Teach one habit per video.\n"
        "Audience: Busy makers\n"
        "Hook: Why your checklists fail by Wednesday.\n"
        "Ask: Comment your hardest habit.\n"
        "Platforms: tiktok, reels\n"
        "Length: 45 s\n"
        "Must say:\n"
        "- Rule 1: keep it under a minute.\n"
        "- Show the real notebook.\n"
        "Notes: Keep cuts snappy.\n"
        "\n"
        "Leave room for captions at the bottom.\n"
    )
    assert "transcript" not in formatted.lower()

    parsed = brief_mod.parse_brief_text(formatted)
    assert parsed == {
        "point": "Teach one habit per video.",
        "audience": "Busy makers",
        "hook": "Why your checklists fail by Wednesday.",
        "ask": "Comment your hardest habit.",
        "platforms": ["tiktok", "reels"],
        "length_s": 45.0,
        "must_say": ["Rule 1: keep it under a minute.", "Show the real notebook."],
        "notes": "Keep cuts snappy.\n\nLeave room for captions at the bottom.",
    }
    saved, changed = brief_mod.update_brief(tmp_path, parsed)
    assert changed is True
    for field in brief_mod.CONTENT_FIELDS:
        assert getattr(saved, field) == getattr(original, field)

    assert brief_mod.format_brief(Brief(revision=1, approved_at=None)) == ""


@pytest.mark.parametrize(
    ("length_s", "expected_line"),
    [
        (45, "Length: 45 s"),
        (45.0, "Length: 45 s"),
        (45.5, "Length: 45.5 s"),
        (45.1234567, "Length: 45.1234567 s"),
        (0.00001, "Length: 0.00001 s"),
        (7199.999999999, "Length: 7199.999999999 s"),
    ],
)
def test_format_and_parse_brief_preserves_exact_length(
    length_s: float, expected_line: str,
) -> None:
    formatted = brief_mod.format_brief(Brief(revision=1, approved_at=None, length_s=length_s))
    assert formatted == f"{expected_line}\n"
    parsed = brief_mod.parse_brief_text(formatted)
    assert parsed == {"length_s": float(length_s)}
    assert parsed["length_s"] == length_s


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("45", 45.0),
        ("45 s", 45.0),
        ("45s", 45.0),
        ("45 seconds", 45.0),
        ("1:30", 90.0),
        ("02:05.5", 125.5),
    ],
)
def test_parse_brief_text_lengths_and_aliases(raw: str, expected: float) -> None:
    parsed = brief_mod.parse_brief_text(f"\nplatform: youtube\n\nLENGTH: {raw}\n")
    assert parsed == {"platforms": ["youtube"], "length_s": expected}


@pytest.mark.parametrize(
    ("text", "expected_line"),
    [
        ("Point: hi\nBudget: $500\n", "line 2"),
        ("Point: hi\n\nstray text here\n", "line 3"),
        ("Point: hi\n- orphan bullet\n", "line 2"),
        ("Length: 1:75\n", "line 1"),
        ("Length: soon\n", "line 1"),
        ("Must say:\n-\n", "line 2"),
    ],
)
def test_parse_brief_text_errors_include_line_number(text: str, expected_line: str) -> None:
    with pytest.raises(ValidationError) as caught:
        brief_mod.parse_brief_text(text)
    assert caught.value.parameter == "file"
    assert expected_line in str(caught.value)


def test_transcribe_memo_caches_and_handles_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    memo = tmp_path / "memo.m4a"
    memo.write_bytes(b"synthetic memo audio payload")

    backend = CountingBackend("  Share the three-step workflow clearly.  ")
    first = brief_mod.transcribe_memo(memo, backend=backend)
    second = brief_mod.transcribe_memo(memo, backend=backend)
    assert first == "Share the three-step workflow clearly."
    assert second == first
    assert len(backend.calls) == 1

    silent_memo = tmp_path / "silent.m4a"
    silent_memo.write_bytes(b"synthetic silent audio")
    with pytest.raises(ValidationError, match="no speech found in the memo") as caught:
        brief_mod.transcribe_memo(silent_memo, backend=CountingBackend(""))
    assert caught.value.parameter == "from_audio"

    with pytest.raises(InputError):
        brief_mod.transcribe_memo(tmp_path / "missing.m4a", backend=backend)

    monkeypatch.setattr("yap_studio.transcript.backends.resolve_backend", lambda _name="auto": None)
    with pytest.raises(YapError) as missing:
        brief_mod.transcribe_memo(memo)
    assert missing.value.code == "speech_missing"
    assert missing.value.error_type == "dependency_error"
    assert "yap-studio speech download" in (missing.value.suggested_action or "")


def _project_file(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    target = root / "project.json"
    target.write_text(json.dumps(Project("story", (Take("t1", "take.mov"),)).to_dict()))
    return target


def test_brief_cli_show_empty_and_missing_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    missing_dir = tmp_path / "not-a-project"
    missing_dir.mkdir()
    assert cli.main(["brief", "show", str(missing_dir)]) == 2
    err = capsys.readouterr().err
    assert "no project.json here; run yap-studio init first" in err
    assert "fix:" in err

    assert cli.main(["brief", "show", str(missing_dir), "--json"]) == 2
    err_json = json.loads(capsys.readouterr().err)
    assert err_json["error"]["code"] == "invalid_input"
    assert "no project.json here" in err_json["error"]["message"]

    project_dir = tmp_path / "video"
    _project_file(project_dir)
    assert cli.main(["brief", "show", str(project_dir)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "No brief yet." in captured.err
    assert "next: Ask the creator the brief questions" in captured.err

    assert cli.main(["brief", "show", str(project_dir), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["schema"] == "yap-studio/brief-result@1"
    assert data["path"] == "plans/brief.json"
    assert data["brief"] is None
    assert data["revision"] is None
    assert data["approved"] is False
    assert data["approved_at"] is None
    assert data["missing"] == list(brief_mod.APPROVAL_FIELDS)
    assert data["changed"] is False
    assert data["text"] == ""
    assert "yap-studio brief set" in data["next"]


def test_brief_cli_set_flags_show_approve_and_edit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    project_dir = tmp_path / "video"
    _project_file(project_dir)

    assert cli.main(["brief", "set", str(project_dir)]) == 2
    err = capsys.readouterr().err
    assert "give at least one field, --from-file or --from-audio" in err

    assert cli.main([
        "brief", "set", str(project_dir),
        "--point", "One clear takeaway.",
        "--audience", "Solo founders",
        "--hook", "Stop re-recording your intro.",
        "--ask", "Grab the checklist.",
        "--platform", "tiktok",
        "--platform", "reels",
        "--length", "45",
        "--must-say", "Keep it tight.",
        "--must-say", "One idea per clip.",
        "--notes", "Conversational tone.",
    ]) == 0
    captured = capsys.readouterr()
    assert "Point: One clear takeaway." in captured.out
    assert "Platforms: tiktok, reels" in captured.out
    assert "Revision 1, not approved yet." in captured.err
    assert "Missing:" not in captured.err
    assert "next: Show the brief to the creator, then yap-studio brief approve" in captured.err

    # Identical set reports unchanged.
    assert cli.main(["brief", "set", str(project_dir), "--point", "One clear takeaway."]) == 0
    unchanged = capsys.readouterr()
    assert "Point: One clear takeaway." in unchanged.out
    assert unchanged.err.startswith("Brief unchanged.\n")
    assert "Revision 1, not approved yet." in unchanged.err

    assert cli.main(["brief", "show", str(project_dir), "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["schema"] == "yap-studio/brief-result@1"
    assert shown["revision"] == 1
    assert shown["approved"] is False
    assert shown["approved_at"] is None
    assert shown["missing"] == []
    assert shown["changed"] is False
    assert shown["brief"]["platforms"] == ["tiktok", "reels"]
    assert shown["brief"]["must_say"] == ["Keep it tight.", "One idea per clip."]
    assert shown["brief"]["length_s"] == 45.0
    assert shown["brief"]["notes"] == "Conversational tone."

    assert cli.main(["brief", "approve", str(project_dir)]) == 0
    approved_cap = capsys.readouterr()
    assert "Point: One clear takeaway." in approved_cap.out
    assert "Revision 1, approved at " in approved_cap.err
    assert "next:" not in approved_cap.err

    assert cli.main(["brief", "show", str(project_dir), "--json"]) == 0
    approved_json = json.loads(capsys.readouterr().out)
    assert approved_json["approved"] is True
    assert approved_json["approved_at"] is not None
    assert approved_json["next"] is None

    # Editing after approval bumps revision and clears approval.
    assert cli.main([
        "brief", "set", str(project_dir), "--hook", "Start with the finished result.", "--json",
    ]) == 0
    edited = json.loads(capsys.readouterr().out)
    assert edited["changed"] is True
    assert edited["revision"] == 2
    assert edited["approved"] is False
    assert edited["approved_at"] is None
    assert edited["brief"]["hook"] == "Start with the finished result."
    assert "yap-studio brief approve" in edited["next"]


def test_brief_cli_from_file_and_approve_missing_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    project_dir = tmp_path / "video"
    _project_file(project_dir)

    assert cli.main([
        "brief", "set", str(project_dir), "--from-file", str(tmp_path / "no.txt"),
    ]) == 2
    assert "cannot read brief file" in capsys.readouterr().err

    draft = tmp_path / "brief.txt"
    draft.write_text(
        "Point: Focus on one clear habit.\n"
        "Audience: Busy builders\n"
        "Platforms: youtube, shorts\n"
        "Length: 1:00\n"
        "Must say:\n"
        "- Measure what matters.\n"
        "Notes: Keep energy calm.\n",
        encoding="utf-8",
    )
    assert cli.main([
        "brief", "set", str(project_dir),
        "--from-file", str(draft),
        "--point", "Focus on one habit per week.",
        "--json",
    ]) == 0
    loaded = json.loads(capsys.readouterr().out)
    assert loaded["revision"] == 1
    assert loaded["brief"]["point"] == "Focus on one habit per week."
    assert loaded["brief"]["audience"] == "Busy builders"
    assert loaded["brief"]["platforms"] == ["youtube", "shorts"]
    assert loaded["brief"]["length_s"] == 60.0
    assert loaded["brief"]["must_say"] == ["Measure what matters."]
    assert loaded["missing"] == ["hook", "ask"]
    assert "Add hook, ask with yap-studio brief set" in loaded["next"]

    assert cli.main(["brief", "approve", str(project_dir)]) == 2
    err = capsys.readouterr().err
    assert "hook" in err and "ask" in err


@pytest.mark.parametrize("with_notes", [False, True])
@pytest.mark.parametrize(
    ("length_s", "expected_length"),
    [
        (45, "Length: 45 s"),
        (45.1234567, "Length: 45.1234567 s"),
    ],
)
def test_brief_cli_show_stdout_round_trips_through_from_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    with_notes: bool,
    length_s: float,
    expected_length: str,
) -> None:
    project_dir = tmp_path / "video"
    _project_file(project_dir)
    fields = {**_complete_fields(), "length_s": length_s}
    if with_notes:
        fields["notes"] = "Keep energy conversational.\nShow the timer on screen."
    brief_mod.update_brief(project_dir, fields)
    approved, did_approve = brief_mod.approve_brief(project_dir)
    assert did_approve is True

    brief_path = project_dir / brief_mod.BRIEF_FILE
    before_bytes = brief_path.read_bytes()

    assert cli.main(["brief", "show", str(project_dir)]) == 0
    show_cap = capsys.readouterr()
    assert f"{expected_length}\n" in show_cap.out
    assert "Revision 1, approved at " in show_cap.err
    assert "Revision " not in show_cap.out

    exported = tmp_path / "exported_brief.txt"
    exported.write_text(show_cap.out, encoding="utf-8")

    assert cli.main(["brief", "set", str(project_dir), "--from-file", str(exported)]) == 0
    set_cap = capsys.readouterr()
    assert set_cap.err.startswith("Brief unchanged.\n")
    assert brief_path.read_bytes() == before_bytes
    after = brief_mod.load_brief(project_dir)
    assert after is not None
    assert after.revision == approved.revision
    assert after.approved is True
    assert after.approved_at == approved.approved_at


def test_brief_cli_from_audio_stores_and_prints_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    project_dir = tmp_path / "video"
    _project_file(project_dir)
    memo = tmp_path / "memo.m4a"
    memo.write_bytes(b"synthetic voice memo bytes")

    backend = CountingBackend("This video teaches solo founders one quick hook formula.")
    monkeypatch.setattr(
        "yap_studio.transcript.backends.resolve_backend", lambda _name="auto": backend
    )

    assert cli.main(["brief", "set", str(project_dir), "--from-audio", str(memo)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "No brief yet." not in captured.err
    assert "Revision 1, not approved yet." in captured.err
    assert "Missing: point, audience, hook, ask, platforms, length_s" in captured.err
    assert "Transcript:\nThis video teaches solo founders one quick hook formula." in captured.err
    assert (
        "next: Fill point, audience, hook, ask, platforms, length_s from the transcript with "
        "yap-studio brief set"
    ) in captured.err

    # Showing the brief does not repeat the raw transcript in text output, while JSON retains it.
    assert cli.main(["brief", "show", str(project_dir)]) == 0
    show_cap = capsys.readouterr()
    assert "Transcript:" not in show_cap.out
    assert "Transcript:" not in show_cap.err

    assert cli.main(["brief", "show", str(project_dir), "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert (
        shown["brief"]["transcript"] == "This video teaches solo founders one quick hook formula."
    )
    assert len(backend.calls) == 1


def test_status_brief_needs_transitions_and_summary(status_project: Path) -> None:
    quoted = shlex.quote(str(status_project.resolve()))

    # Before ingest, status does not ask for the brief yet.
    initial = project_status(status_project)
    assert initial["brief"] is None
    assert initial["next"].startswith("yap-studio ingest ")
    assert initial["needs"] == []

    # After ingest with no brief, status puts "write the brief" first.
    _finish_ingest(status_project)
    after_ingest = project_status(status_project)
    expected_write = (
        "write the brief: ask the creator the brief questions (point, who it is for, hook, "
        f"ask, platform, length) or take a voice memo, then yap-studio brief set {quoted} ..."
    )
    assert after_ingest["brief"] is None
    assert after_ingest["needs"][0] == expected_write
    assert after_ingest["next"] == expected_write

    # With an unapproved brief, status asks for approval and overrides edit/fillers/cut next.
    brief_mod.update_brief(status_project, _complete_fields())
    expected_approve = (
        f"approve the brief: show it to the creator (yap-studio brief show {quoted}), "
        f"then yap-studio brief approve {quoted}"
    )
    unapproved = project_status(status_project)
    assert unapproved["brief"] == {"revision": 1, "approved": False}
    assert unapproved["needs"][0] == expected_approve
    assert unapproved["next"] == expected_approve

    # Even once edit.json exists (fillers ready) and after fillers (cut ready), brief comes first.
    _edit(status_project)
    assert project_status(status_project)["next"] == expected_approve
    _finish_fillers(status_project)
    assert project_status(status_project)["next"] == expected_approve

    # Approving the brief restores the normal next action.
    brief_mod.approve_brief(status_project)
    approved = project_status(status_project)
    assert approved["brief"] == {"revision": 1, "approved": True}
    assert approved["needs"] == []
    assert approved["next"].startswith("yap-studio cut ")


def test_status_broken_brief_reports_fix_and_cut_receipt_clears_brief_need(
    status_project: Path,
) -> None:
    quoted = shlex.quote(str(status_project.resolve()))
    _finish_ingest(status_project)

    target = status_project / brief_mod.BRIEF_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{broken json", encoding="utf-8")

    broken = project_status(status_project)
    assert broken["brief"] is None
    assert broken["needs"][0].startswith("fix plans/brief.json: ")
    assert broken["needs"][0].endswith(f", then yap-studio brief show {quoted}")
    assert broken["next"] == broken["needs"][0]

    # Once cut has a receipt, status stops surfacing brief needs even without an approved brief.
    target.unlink()
    _edit(status_project)
    _finish_cut(status_project)
    after_cut = project_status(status_project)
    assert after_cut["brief"] is None
    assert not any("brief" in item for item in after_cut["needs"])
    assert after_cut["next"] is None or "brief" not in after_cut["next"]


def test_cut_and_run_gate_unapproved_brief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    project_dir = tmp_path / "video"
    _project_file(project_dir)

    # Projects without a brief file are never blocked.
    assert brief_mod.require_approved_brief(project_dir) is None

    # Create an unapproved brief.
    brief_mod.update_brief(project_dir, _complete_fields())

    def fail_cut(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("cut must not run when brief is unapproved")

    monkeypatch.setattr("yap_studio.stages.cut.cut", fail_cut)
    assert cli.main(["cut", str(project_dir)]) == 2
    err = capsys.readouterr().err
    assert "The brief (revision 1) is not approved yet." in err
    assert "fix:" in err
    assert "yap-studio brief approve" in err
    assert "--allow-unapproved-brief" in err

    assert cli.main(["cut", str(project_dir), "--json"]) == 2
    err_json = json.loads(capsys.readouterr().err)["error"]
    assert err_json["type"] == "validation_error"
    assert err_json["code"] == "brief_unapproved"

    # edit check is never blocked by the brief gate.
    edit_check_calls: list[Path] = []

    def stub_edit_check(root: Path) -> dict[str, Any]:
        edit_check_calls.append(root)
        return {
            "pieces": [], "segments": [], "total_frames": 0, "total_samples": 0,
            "duration_s": 0.0, "end_hold_s": 0.0, "end_hold_source": "default",
            "listen_joins": [], "warnings": [],
        }

    monkeypatch.setattr("yap_studio.stages.cut.edit_check", stub_edit_check)
    assert cli.main(["edit", "check", str(project_dir)]) == 0
    capsys.readouterr()
    assert edit_check_calls == [project_dir]

    # --allow-unapproved-brief skips the gate for cut.
    cut_calls: list[tuple[Path, bool]] = []

    def stub_cut(root: Path, *, force: bool = False) -> dict[str, Any]:
        cut_calls.append((root, force))
        return {"noop": True, "status": "verified", "out": "cut/cut.mp4", "warnings": []}

    monkeypatch.setattr("yap_studio.stages.cut.cut", stub_cut)
    assert cli.main(["cut", str(project_dir), "--allow-unapproved-brief"]) == 0
    capsys.readouterr()
    assert cut_calls == [(project_dir, False)]

    # run refuses an unapproved brief before calling stages.run.run.
    def fail_run(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("run must not start when brief is unapproved")

    monkeypatch.setattr("yap_studio.stages.run.run", fail_run)
    assert cli.main(["run", str(project_dir)]) == 2
    err = capsys.readouterr().err
    assert "The brief (revision 1) is not approved yet." in err
    assert "fix:" in err
    assert "--allow-unapproved-brief" in err

    # run --detach refuses up front before run_detach.start is called.
    def fail_detach_start(*_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("run_detach.start must not run when brief is unapproved")

    monkeypatch.setattr("yap_studio.stages.run_detach.start", fail_detach_start)
    assert cli.main(["run", str(project_dir), "--detach"]) == 2
    err = capsys.readouterr().err
    assert "The brief (revision 1) is not approved yet." in err
    assert "fix:" in err

    # --allow-unapproved-brief skips the gate for run and run --detach.
    run_calls: list[Path] = []

    def stub_run(root: Path, **_kwargs: Any) -> dict[str, Any]:
        run_calls.append(root)
        return {
            "stopped": None, "warnings": [], "notices": [],
            "final": "out/final.mp4", "version": "v1", "next": "none",
        }

    monkeypatch.setattr("yap_studio.stages.run.run", stub_run)
    assert cli.main(["run", str(project_dir), "--allow-unapproved-brief"]) == 0
    capsys.readouterr()
    assert run_calls == [project_dir]

    detach_calls: list[str] = []

    def stub_detach_start(ns: Any) -> int:
        detach_calls.append(ns.directory)
        return 0

    monkeypatch.setattr("yap_studio.stages.run_detach.start", stub_detach_start)
    assert cli.main(["run", str(project_dir), "--detach", "--allow-unapproved-brief"]) == 0
    assert detach_calls == [str(project_dir)]

    # A broken brief file surfaces ProjectFileError instead of being swallowed.
    (project_dir / brief_mod.BRIEF_FILE).write_text("{bad json", encoding="utf-8")
    with pytest.raises(ProjectFileError):
        brief_mod.require_approved_brief(project_dir)
    assert cli.main(["cut", str(project_dir)]) == 2
    assert brief_mod.BRIEF_FILE in capsys.readouterr().err
