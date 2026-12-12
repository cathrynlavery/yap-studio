"""Current pointers, snapshot rollback, approval reports and concurrent edit guards."""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
from test_feedback_batch import _cut
from test_feedback_batch import feedback_project as feedback_project
from test_feedback_versions import NOW, _json, _render_media, _update_cut
from test_feedback_versions import project as project

from yap_studio.errors import InputError
from yap_studio.feedback import release
from yap_studio.feedback.release import (
    PARTS,
    _plan_restore,
    _write_restore,
    approval_record,
    approve,
    approved_version,
    clear_approval,
    rollback,
)
from yap_studio.feedback.versions import (
    VersionError,
    current_version,
    load_version,
    save_version,
)
from yap_studio.project.lock import project_lock


def _changed_rollback_project(project: Path) -> tuple:
    _json(project / "removals.json", {"schema": "yap-studio/removals@1", "removals": []})
    first = save_version(project)
    _json(project / "edit.json", {"schema": "yap-studio/edit@1", "words_sha256": {},
                                 "segments": [], "end_hold_s": 0.5})
    _json(project / "removals.json", {"schema": "yap-studio/removals@1", "removals": [{
        "id": "r1", "take": "t1", "start": 1, "end": 2, "kind": "manual", "status": "applied",
    }]})
    _update_cut(project)
    second = save_version(project)
    _json(project / "versions" / "current.json", {
        "schema": "yap-studio/version-pointer@1", "current": second.id,
        "set_at": "2026-10-05T22:00:00Z", "reason": "rollback",
    })
    return first, second


def test_regression_rollback_second_replacement_failure_restores_all_inputs(
    project: Path, monkeypatch,
) -> None:
    _, second = _changed_rollback_project(project)
    watched = [project / "edit.json", project / "removals.json",
               project / "versions" / "current.json"]
    before = {file: file.read_bytes() for file in watched}
    original = os.replace
    count = 0

    def fail_second(source, target):
        nonlocal count
        if Path(target) in watched[:2]:
            count += 1
            if count == 2:
                raise OSError("second replacement failed")
        return original(source, target)

    monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(OSError, match="second replacement"):
        rollback(project, "v1")
    assert {file: file.read_bytes() for file in watched} == before
    assert current_version(project) == second
    assert not (project / "versions" / ".rollback.json").exists()
    assert not (project / "versions" / ".rollback").exists()


def test_regression_interrupted_rollback_completes_forward(project: Path, monkeypatch) -> None:
    first, _ = _changed_rollback_project(project)
    original = os.replace
    count = 0

    class ProcessDied(BaseException):
        pass

    def die_second(source, target):
        nonlocal count
        if Path(target) in {project / "edit.json", project / "removals.json"}:
            count += 1
            if count == 2:
                raise ProcessDied()
        return original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", die_second)
        with pytest.raises(ProcessDied):
            rollback(project, "v1")
    # Older code has no recovery entry point and leaves the second input unrestored.
    complete = getattr(release, "complete_pending_rollback", lambda _: None)
    result = complete(project)
    for name in ("edit.json", "removals.json"):
        assert json.loads((project / name).read_text()) == json.loads(
            (first.path / name).read_text(),
        )
    assert result["version"] == "v1" and current_version(project) == first
    assert complete(project) is None
    assert not (project / "versions" / ".rollback.json").exists()
    assert not (project / "versions" / ".rollback").exists()


def test_regression_rollback_pointer_failure_restores_all_inputs(
    project: Path, monkeypatch,
) -> None:
    _changed_rollback_project(project)
    watched = [project / "edit.json", project / "removals.json",
               project / "versions" / "current.json"]
    before = {file: file.read_bytes() for file in watched}
    original = release.write_json_cas

    def pointer_failed(path, data, *, base_sha256):
        result = original(path, data, base_sha256=base_sha256)
        if path.name == "current.json":
            raise OSError("pointer publication failed")
        return result

    monkeypatch.setattr(release, "write_json_cas", pointer_failed)
    with pytest.raises(OSError, match="pointer publication"):
        rollback(project, "v1")
    assert {file: file.read_bytes() for file in watched} == before
    assert not (project / "versions" / ".rollback.json").exists()


def _leave_pending_rollback(project: Path, monkeypatch) -> None:
    original = os.replace

    class ProcessDied(BaseException):
        pass

    def interrupted(source, target):
        if Path(target) == project / "removals.json":
            raise ProcessDied()
        return original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupted)
        with pytest.raises(ProcessDied):
            rollback(project, "v1")


def test_pending_rollback_conflict_restores_other_inputs(project: Path, monkeypatch) -> None:
    _changed_rollback_project(project)
    edit = (project / "edit.json").read_bytes()
    pointer = (project / "versions" / "current.json").read_bytes()
    _leave_pending_rollback(project, monkeypatch)
    removals = json.loads((project / "removals.json").read_text())
    removals["removals"][0]["end"] = 3
    _json(project / "removals.json", removals)
    conflict = (project / "removals.json").read_bytes()
    with pytest.raises(VersionError, match="conflicts: removals.json"):
        release.complete_pending_rollback(project)
    assert (project / "edit.json").read_bytes() == edit
    assert (project / "removals.json").read_bytes() == conflict
    assert (project / "versions" / "current.json").read_bytes() == pointer
    assert not (project / "versions" / ".rollback.json").exists()
    assert not (project / "versions" / ".rollback").exists()


@pytest.mark.parametrize("action", ["rollback", "save", "approve", "review"])
def test_project_actions_complete_pending_rollback(project: Path, monkeypatch, action) -> None:
    from yap_studio.review.launch import version_video
    from yap_studio.review.store import ReviewStore

    first, _ = _changed_rollback_project(project)
    _leave_pending_rollback(project, monkeypatch)
    if action == "rollback":
        rollback(project, "v1")
    elif action == "save":
        with pytest.raises(VersionError, match="edit.json changed"):
            save_version(project)
    elif action == "approve":
        with pytest.raises(VersionError, match="no check report"):
            approve(project, "v1")
    else:
        version_video([str(project)], ReviewStore(project.parent / "reviews"), lambda _: [])
    assert current_version(project) == first
    assert json.loads((project / "removals.json").read_text()) == {
        "schema": "yap-studio/removals@1", "removals": [],
    }
    assert not (project / "versions" / ".rollback.json").exists()


@pytest.mark.parametrize("qa,verify", [({}, {"status": "pass"}),
                                     ({"status": "unknown"}, {"status": "pass"}),
                                     ({"status": "pass"}, {}),
                                     ({"status": "pass"}, {"status": "fail"})])
def test_regression_approval_requires_valid_status_from_every_report(
    project: Path, qa: dict, verify: dict,
) -> None:
    _json(project / "qa" / "report.json", qa)
    _json(project / "cut" / "verify.json", verify)
    save_version(project)
    with pytest.raises(VersionError, match="no valid status|failed its checks"):
        approve(project, "v1")
    assert approved_version(project) is None


def test_regression_approval_records_worst_present_status(project: Path) -> None:
    _json(project / "qa" / "report.json", {"status": "PASS"})
    _json(project / "cut" / "verify.json", {"status": "WaRn"})
    save_version(project)
    assert approve(project, "v1")["report_status"] == "warn"


def test_rollback_restores_inputs_reports_lanes_and_preserves_noop(project: Path) -> None:
    removals = {"schema": "yap-studio/removals@1", "removals": [{
        "id": "r1", "take": "t1", "start": 1, "end": 2, "kind": "manual", "status": "applied",
    }]}
    _json(project / "removals.json", removals)
    _json(project / "timeline" / "agent.json", {"elements": []})
    _json(project / "timeline" / "broll.json", {"elements": []})
    first = save_version(project)
    _json(project / "edit.json", {"schema": "yap-studio/edit@1", "words_sha256": {},
                                 "segments": [], "end_hold_s": 0.5})
    _json(project / "removals.json", {"schema": "yap-studio/removals@1", "removals": []})
    _json(project / "timeline" / "agent.json", {"elements": ["changed"]})
    _json(project / "timeline" / "extra.json", {"elements": []})
    _update_cut(project)
    second = save_version(project)
    assert current_version(project) == second
    report = rollback(project, "v1", now=lambda: NOW)
    assert report == {
        "version": "v1",
        "restored": [
            "edit.json",
            "removals.json",
            "timeline/agent.json",
            "timeline/broll.json",
            "timeline/extra.json",
            "project.json",
            "styles/local.json",
        ],
        "not_restored": [
            "text hook: v1 saved none",
            "music: v1 saved none",
            "grade: v1 saved none",
        ],
        "cut_stale": True,
    }
    assert json.loads((project / "edit.json").read_text()) == json.loads(
        (first.path / "edit.json").read_text(),
    )
    assert json.loads((project / "removals.json").read_text()) == removals
    assert json.loads((project / "timeline" / "agent.json").read_text()) == {
        "elements": [],
    }
    assert json.loads((project / "timeline" / "broll.json").read_text()) == {
        "elements": [],
    }
    assert not (project / "timeline" / "extra.json").exists()
    pointer = project / "versions" / "current.json"
    assert json.loads(pointer.read_text()) == {"schema": "yap-studio/version-pointer@1",
                                             "current": "v1", "set_at": "2026-10-05T22:00:00Z",
                                             "reason": "rollback"}
    assert current_version(project) == first
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in (
        pointer,
        project / "edit.json",
        project / "removals.json",
        project / "timeline" / "agent.json",
        project / "timeline" / "broll.json",
        project / "project.json",
        project / "styles" / "local.json",
    )}
    noop_report = {
        **report,
        "restored": [item for item in report["restored"] if item != "timeline/extra.json"],
    }
    assert rollback(project, "v1", now=lambda: NOW + timedelta(hours=1)) == noop_report
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in before} == before
    _update_cut(project, label="third render")
    third = save_version(project)
    assert current_version(project) == third and not pointer.exists()


def test_rollback_without_removals_snapshot_clears_current_removals(project: Path) -> None:
    save_version(project)
    _json(project / "removals.json", {"schema": "yap-studio/removals@1", "removals": [{
        "id": "r1", "take": "t1", "start": 1, "end": 2, "kind": "manual", "status": "applied",
    }]})
    assert rollback(project, "v1")["restored"] == [
        "edit.json", "removals.json", "project.json", "styles/local.json",
    ]
    assert json.loads((project / "removals.json").read_text()) == {
        "schema": "yap-studio/removals@1", "removals": [],
    }


def test_rollback_can_restore_corrupt_current_json(project: Path) -> None:
    first = save_version(project)
    (project / "edit.json").write_text('{broken\n')
    assert rollback(project, "v1")["restored"] == [
        "edit.json", "project.json", "styles/local.json",
    ]
    assert json.loads((project / "edit.json").read_text()) == json.loads(
        (first.path / "edit.json").read_text(),
    )


def test_rollback_refuses_concurrent_edit_before_pointer_write(project: Path, monkeypatch) -> None:
    save_version(project)
    _json(project / "edit.json", {"schema": "yap-studio/edit@1", "words_sha256": {},
                                 "segments": [], "end_hold_s": 0.5})
    _update_cut(project)
    second = save_version(project)
    original = Path.write_bytes

    def concurrent(path, data):
        if path.name == "edit.json.staged":
            _json(project / "edit.json", {
                "schema": "yap-studio/edit@1", "words_sha256": {}, "segments": [],
                         "end_hold_s": 1.0})
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", concurrent)
    with pytest.raises(VersionError, match="targets changed: edit.json"):
        rollback(project, "v1")
    assert current_version(project) == second
    assert json.loads((project / "edit.json").read_text())["end_hold_s"] == 1.0
    assert not (project / "versions" / "current.json").exists()


@pytest.mark.parametrize("snapshot", ["edit.json", "removals.json", "timeline/agent.json",
                                      "style.json", "verify.json", "qa-report.json"])
def test_rollback_refuses_corrupt_snapshot_before_writing(project: Path, snapshot: str) -> None:
    _json(project / "removals.json", {"schema": "yap-studio/removals@1", "removals": []})
    _json(project / "timeline" / "agent.json", {"elements": []})
    _json(project / "cut" / "verify.json", {"status": "pass"})
    _json(project / "qa" / "report.json", {"status": "pass"})
    first = save_version(project)
    _json(project / "edit.json", {"schema": "yap-studio/edit@1", "words_sha256": {},
                                 "segments": [], "end_hold_s": 0.5})
    _json(project / "timeline" / "agent.json", {"elements": ["changed"]})
    _json(project / "styles" / "local.json", {"schema": "yap-studio/style@1", "color": "red"})
    (first.path / snapshot).write_text('{}\n')
    watched = [project / "edit.json", project / "timeline" / "agent.json",
               project / "styles" / "local.json"]
    before = {path: path.read_bytes() for path in watched}
    with pytest.raises(InputError, match="snapshot changed"):
        rollback(project, "v1")
    assert {path: path.read_bytes() for path in watched} == before
    assert not (project / "versions" / "current.json").exists()


def test_approve_missing_and_failed_reports_and_replace_approval(project: Path) -> None:
    assert current_version(project) is None and approved_version(project) is None
    first = save_version(project)
    with pytest.raises(VersionError, match="This version has no check report; run the checks"):
        approve(project, "v1")
    _json(project / "cut" / "verify.json", {"status": "FAIL", "findings": [
        {"message": "A required check failed"},
    ]})
    _update_cut(project)
    save_version(project)
    with pytest.raises(VersionError, match="This version failed its checks: A required check"):
        approve(project, "v2")
    _json(project / "cut" / "verify.json", {"status": "WARN"})
    _update_cut(project, label="third render")
    third = save_version(project)
    assert approve(project, "v3", now=lambda: NOW) == {
        "schema": "yap-studio/version-approval@1", "version": "v3",
        "media_sha256": third.media["sha256"], "approved_at": "2026-10-05T22:00:00Z",
        "report_status": "warn",
    }
    assert approved_version(project) == third
    _json(project / "cut" / "verify.json", {"status": "PASS"})
    _update_cut(project, label="fourth render")
    fourth = save_version(project)
    approve(project, "v4")
    assert approved_version(project) == fourth
    assert first.id == "v1"
    clear_approval(project)
    assert approved_version(project) is None
    clear_approval(project)


@pytest.mark.parametrize("changed", ["record", "media"])
def test_approval_hash_mismatch_is_not_approved(project: Path, changed: str) -> None:
    _json(project / "cut" / "verify.json", {"status": "pass"})
    first = save_version(project)
    approve(project, "v1")
    if changed == "record":
        path = project / "versions" / "approval.json"
        data = json.loads(path.read_text())
        _json(path, {**data, "media_sha256": "f" * 64})
    else:
        first.media_path.write_bytes(b"changed")
    assert approved_version(project) is None


def test_approval_readers_can_skip_media_hash_but_still_match_manifest(
    project: Path, monkeypatch,
) -> None:
    _json(project / "cut" / "verify.json", {"status": "pass"})
    first = save_version(project)
    approved = approve(project, "v1")
    media_hash_calls = []
    original = release.sha256_file

    def counted_hash(path):
        if path == first.media_path:
            media_hash_calls.append(path)
        return original(path)

    monkeypatch.setattr(release, "sha256_file", counted_hash)
    assert approval_record(project, verify_media=False) == approved
    assert approved_version(project, verify_media=False) == first
    assert len(media_hash_calls) == 0
    assert approval_record(project) == approved
    assert approved_version(project) == first
    assert media_hash_calls == [first.media_path] * 2
    _json(project / "versions" / "approval.json", {**approved, "media_sha256": "f" * 64})
    assert approval_record(project, verify_media=False) is None
    assert approved_version(project, verify_media=False) is None
    assert media_hash_calls == [first.media_path] * 2


def _full_final_versions(root: Path) -> tuple:
    music_dir = root / "music"
    music_dir.mkdir(exist_ok=True)
    (music_dir / "track-a.wav").write_bytes(b"track a v1")
    (music_dir / "track-b.wav").write_bytes(b"track b v1")

    style_a = root / "styles" / "a.json"
    _json(style_a, {
        "schema": "yap-studio/style@1",
        "theme": "warm",
        "captions": {"font": "Geist", "size_px": 64},
    })
    _json(root / "timeline" / "agent.json", {
        "schema": "yap-studio/timeline@1",
        "elements": [{"id": "t1", "kind": "title", "start": {"time": 0.0},
                      "hold_s": 2.0, "lines": ["v1 title"]}],
    })
    _json(root / "timeline" / "broll.json", {
        "schema": "yap-studio/timeline@1",
        "elements": [{"id": "b1", "kind": "insert", "start": {"time": 1.0}, "hold_s": 1.0,
                      "media": {"path": "assets/clip.mp4", "sha256": "a" * 64}}],
    })
    _json(root / "removals.json", {
        "schema": "yap-studio/removals@1",
        "removals": [{"id": "r1", "take": "t1", "start": 1, "end": 2,
                      "kind": "manual", "status": "applied"}],
    })
    _json(root / "plans" / "text-hook.json", {
        "schema": "yap-studio/text-hook@1",
        "ideas": ["Hook one", "Hook two", "Hook three"],
        "chosen": "Hook one",
        "source": "idea",
        "whole_video": True,
    })
    _json(root / "plans" / "brief.json", {
        "schema": "yap-studio/brief@1",
        "revision": 1,
        "approved_at": None,
        "point": "v1 brief",
    })
    project_data = json.loads((root / "project.json").read_text(encoding="utf-8"))
    project_data.update({
        "style": "styles/a.json",
        "music": {"mode": "file", "file": "music/track-a.wav", "tags": ["chill"],
                  "generate": False},
        "grade": {"look": "film", "strength": 0.4},
    })
    _json(root / "project.json", project_data)
    _cut(root, label="cut v1")

    final = root / "final" / "sample-video.mp4"
    final.parent.mkdir(exist_ok=True)
    _render_media(final, 120, label="final v1")
    v1 = save_version(root, media=final, now=lambda: NOW)

    # Change every part for v2.
    _json(style_a, {"schema": "yap-studio/style@1", "theme": "mutated-a",
                    "captions": {"font": "Inter", "size_px": 50}})
    _json(root / "styles" / "b.json", {
        "schema": "yap-studio/style@1",
        "theme": "cool",
        "captions": {"font": "Inter", "size_px": 72},
    })
    _json(root / "timeline" / "agent.json", {
        "schema": "yap-studio/timeline@1",
        "elements": [{"id": "t2", "kind": "title", "start": {"time": 0.5},
                      "hold_s": 1.5, "lines": ["v2 title"]}],
    })
    (root / "timeline" / "broll.json").unlink()
    _json(root / "timeline" / "extra.json", {
        "schema": "yap-studio/timeline@1",
        "elements": [],
    })
    _json(root / "edit.json", {
        "schema": "yap-studio/edit@1", "words_sha256": {}, "segments": [], "end_hold_s": 0.5,
    })
    _json(root / "removals.json", {"schema": "yap-studio/removals@1", "removals": []})
    _json(root / "plans" / "text-hook.json", {
        "schema": "yap-studio/text-hook@1",
        "ideas": ["Hook one", "Hook two", "Hook three"],
        "chosen": "Hook two",
        "source": "idea",
    })
    _json(root / "plans" / "brief.json", {
        "schema": "yap-studio/brief@1",
        "revision": 2,
        "approved_at": None,
        "point": "v2 brief stays",
    })
    project_data.update({
        "style": "styles/b.json",
        "music": {"mode": "file", "file": "music/track-b.wav", "tags": ["chill"],
                  "generate": False},
        "grade": {"look": "eyedropper", "color": "#112233", "strength": 0.7},
    })
    _json(root / "project.json", project_data)
    _cut(root, label="cut v2")
    _render_media(final, 135, label="final v2")
    v2 = save_version(root, media=final, now=lambda: NOW + timedelta(minutes=5))
    return v1, v2


def test_rollback_full_round_trip_restores_every_part_and_keeps_brief(
    feedback_project: Path,  # noqa: F811
) -> None:
    root = feedback_project
    v1, _ = _full_final_versions(root)
    brief_before = (root / "plans" / "brief.json").read_bytes()
    _json(root / "versions" / "mix.json", {"parts": {"cut": "v1", "style": "v2"}})

    report = rollback(root, "v1", now=lambda: NOW + timedelta(minutes=10))
    assert report == {
        "version": "v1",
        "restored": [
            "edit.json",
            "removals.json",
            "timeline/agent.json",
            "timeline/broll.json",
            "timeline/extra.json",
            "project.json",
            "styles/a.json",
            "plans/text-hook.json",
        ],
        "not_restored": [],
        "cut_stale": True,
    }
    assert json.loads((root / "edit.json").read_text()) == json.loads(
        (v1.path / "edit.json").read_text(),
    )
    assert json.loads((root / "removals.json").read_text()) == json.loads(
        (v1.path / "removals.json").read_text(),
    )
    assert (root / "styles" / "a.json").read_bytes() == (v1.path / "style.json").read_bytes()
    assert (root / "timeline" / "agent.json").read_bytes() == (
        v1.path / "timeline" / "agent.json"
    ).read_bytes()
    assert (root / "timeline" / "broll.json").read_bytes() == (
        v1.path / "timeline" / "broll.json"
    ).read_bytes()
    assert not (root / "timeline" / "extra.json").exists()
    project_after = json.loads((root / "project.json").read_text())
    assert project_after["style"] == "styles/a.json"
    assert project_after["music"] == {
        "mode": "file",
        "file": "music/track-a.wav",
        "description": None,
        "tags": ["chill"],
        "generate": False,
    }
    assert project_after["grade"] == {"look": "film", "strength": 0.4}
    assert json.loads((root / "plans" / "text-hook.json").read_text()) == {
        "schema": "yap-studio/text-hook@1",
        "ideas": ["Hook one", "Hook two", "Hook three"],
        "chosen": "Hook one",
        "source": "idea",
        "whole_video": True,
    }
    assert (root / "plans" / "brief.json").read_bytes() == brief_before
    assert not (root / "versions" / "mix.json").exists()
    assert current_version(root) == v1


def test_rollback_old_manifest_restores_saved_parts_and_notes_missing(
    feedback_project: Path,  # noqa: F811
) -> None:
    root = feedback_project
    v1, _ = _full_final_versions(root)
    v1_doc = json.loads((v1.path / "manifest.json").read_text(encoding="utf-8"))
    del v1_doc["snapshots"]["text_hook"]
    del v1_doc["snapshots"]["music"]
    del v1_doc["snapshots"]["grade"]
    _json(v1.path / "manifest.json", v1_doc)

    hook_before = (root / "plans" / "text-hook.json").read_bytes()
    project_before = json.loads((root / "project.json").read_text())

    report = rollback(root, "v1", now=lambda: NOW + timedelta(minutes=10))
    assert report == {
        "version": "v1",
        "restored": [
            "edit.json",
            "removals.json",
            "timeline/agent.json",
            "timeline/broll.json",
            "timeline/extra.json",
            "project.json",
            "styles/a.json",
        ],
        "not_restored": [
            "text hook: v1 saved none",
            "music: v1 saved none",
            "grade: v1 saved none",
        ],
        "cut_stale": True,
    }
    assert json.loads((root / "edit.json").read_text())["end_hold_s"] == 0
    assert (root / "styles" / "a.json").read_bytes() == (v1.path / "style.json").read_bytes()
    assert (root / "timeline" / "broll.json").read_bytes() == (
        v1.path / "timeline" / "broll.json"
    ).read_bytes()
    assert not (root / "timeline" / "extra.json").exists()
    project_after = json.loads((root / "project.json").read_text())
    assert project_after["style"] == "styles/a.json"
    assert project_after["music"] == project_before["music"]
    assert project_after["grade"] == project_before["grade"]
    assert (root / "plans" / "text-hook.json").read_bytes() == hook_before


def test_rollback_failure_on_later_file_restores_all_including_deleted_lane(
    feedback_project: Path,  # noqa: F811
    monkeypatch,
) -> None:
    root = feedback_project
    _, v2 = _full_final_versions(root)
    _json(root / "versions" / "mix.json", {"parts": {"cut": "v1"}})
    watched = [
        root / "edit.json",
        root / "removals.json",
        root / "timeline" / "agent.json",
        root / "timeline" / "extra.json",
        root / "project.json",
        root / "styles" / "a.json",
        root / "plans" / "text-hook.json",
        root / "versions" / "mix.json",
    ]
    before = {path: path.read_bytes() for path in watched}
    assert not (root / "timeline" / "broll.json").exists()
    original = os.replace

    def fail_style(source, target):
        if Path(target) == root / "styles" / "a.json":
            raise OSError("style replacement failed")
        return original(source, target)

    monkeypatch.setattr(os, "replace", fail_style)
    with pytest.raises(OSError, match="style replacement failed"):
        rollback(root, "v1")
    assert {path: path.read_bytes() for path in watched} == before
    assert not (root / "timeline" / "broll.json").exists()
    assert current_version(root) == v2
    assert not (root / "versions" / ".rollback.json").exists()
    assert not (root / "versions" / ".rollback").exists()


def test_plan_restore_mixing_captions_hook_music_grade_and_pointer_none(
    feedback_project: Path,  # noqa: F811
) -> None:
    assert PARTS == ("cut", "captions", "graphics", "style", "text_hook", "music", "grade")
    root = feedback_project
    v1, v2 = _full_final_versions(root)

    # Captions mixed from v2 onto style from v1.
    plan, notes = _plan_restore(root, {"style": v1, "captions": v2})
    assert notes == []
    assert list(plan) == ["project.json", "styles/a.json"]
    assert plan["project.json"]["style"] == "styles/a.json"
    assert plan["styles/a.json"] == {
        "schema": "yap-studio/style@1",
        "theme": "warm",
        "captions": {"font": "Inter", "size_px": 72},
    }

    # Captions only (style not in sources) updates the current style file without touching project.
    plan, notes = _plan_restore(root, {"captions": v1})
    assert notes == []
    assert list(plan) == ["styles/b.json"]
    assert plan["styles/b.json"] == {
        "schema": "yap-studio/style@1",
        "theme": "cool",
        "captions": {"font": "Geist", "size_px": 64},
    }

    # Apply with _write_restore(pointer=None) and confirm versions/current.json stays untouched.
    _json(root / "versions" / "current.json", {
        "schema": "yap-studio/version-pointer@1", "current": "v2",
        "set_at": "2026-10-05T22:00:00Z", "reason": "rollback",
    })
    pointer_before = (root / "versions" / "current.json").read_bytes()
    with project_lock(root):
        res = _write_restore(root, plan, pointer=None, result={"mixed": True})
    assert res == {"mixed": True}
    assert json.loads((root / "styles" / "b.json").read_text())["captions"] == {
        "font": "Geist", "size_px": 64,
    }
    assert (root / "versions" / "current.json").read_bytes() == pointer_before

    # Captions mix refuses preset / null styles on either side, naming the version.
    final = root / "final" / "sample-video.mp4"
    project_data = json.loads((root / "project.json").read_text())
    project_data["style"] = "preset:hi_fi"
    project_data.pop("grade", None)
    _json(root / "project.json", project_data)
    (root / "plans" / "text-hook.json").unlink()
    _render_media(final, 135, label="final v3")
    v3 = save_version(root, media=final, now=lambda: NOW + timedelta(minutes=10))

    with pytest.raises(VersionError, match="v3.*style file"):
        _plan_restore(root, {"style": v1, "captions": v3})
    with pytest.raises(VersionError, match="v3.*style file"):
        _plan_restore(root, {"style": v3, "captions": v1})
    with pytest.raises(VersionError, match="v1.*style file"):
        _plan_restore(root, {"captions": v1})

    # Preset style sets ref without planning a style file; null style removes the style key.
    plan, notes = _plan_restore(root, {"style": v3})
    assert notes == [] and list(plan) == ["project.json"]
    assert plan["project.json"]["style"] == "preset:hi_fi"

    # Style file without captions removes captions when mixed; opening hook drops whole_video.
    _json(root / "styles" / "plain.json", {"schema": "yap-studio/style@1", "theme": "plain"})
    project_data["style"] = "styles/plain.json"
    _json(root / "project.json", project_data)
    _json(root / "plans" / "text-hook.json", {
        "schema": "yap-studio/text-hook@1",
        "ideas": [],
        "chosen": "An opening framing line",
        "source": "typed",
        "kind": "opening",
    })
    _render_media(final, 135, label="final v4")
    v4 = save_version(root, media=final, now=lambda: NOW + timedelta(minutes=15))

    plan, notes = _plan_restore(root, {"style": v1, "captions": v4})
    assert notes == [] and "captions" not in plan["styles/a.json"]
    assert plan["styles/a.json"]["theme"] == "warm"

    # Null style snapshot removes "style" from project.json and plans no style file.
    project_data.pop("style", None)
    _json(root / "project.json", project_data)
    _render_media(final, 135, label="final v5")
    v5 = save_version(root, media=final, now=lambda: NOW + timedelta(minutes=20))
    project_data["style"] = "styles/a.json"
    _json(root / "project.json", project_data)
    plan, notes = _plan_restore(root, {"style": v5})
    assert notes == [] and list(plan) == ["project.json"] and "style" not in plan["project.json"]

    # Music file change or deletion notes still restore music settings; grade null removes grade.
    (root / "music" / "track-a.wav").write_bytes(b"replaced music")
    project_data["grade"] = {"look": "film", "strength": 0.5}
    _json(root / "project.json", project_data)
    plan, notes = _plan_restore(root, {"music": v1, "grade": v3})
    assert notes == ["music file music/track-a.wav changed since v1"]
    assert plan["project.json"]["music"]["file"] == "music/track-a.wav"
    assert "grade" not in plan["project.json"]
    (root / "music" / "track-a.wav").unlink()
    plan, notes = _plan_restore(root, {"music": v1})
    assert notes == ["music file music/track-a.wav changed since v1"]
    assert plan["project.json"]["music"]["file"] == "music/track-a.wav"

    # Text hook edge cases: absent file + present snapshot -> fresh typed doc.
    (root / "plans" / "text-hook.json").unlink()
    plan, notes = _plan_restore(root, {"text_hook": v1})
    assert notes == []
    assert plan == {"plans/text-hook.json": {
        "schema": "yap-studio/text-hook@1",
        "ideas": [],
        "chosen": "Hook one",
        "source": "typed",
        "whole_video": True,
    }}

    # Null text_hook snapshot: absent -> nothing; 3 ideas -> chosen null; <3 ideas -> delete.
    assert _plan_restore(root, {"text_hook": v3}) == ({}, [])
    _json(root / "plans" / "text-hook.json", {
        "schema": "yap-studio/text-hook@1",
        "ideas": ["One", "Two", "Three"],
        "chosen": "One",
        "source": "idea",
        "whole_video": True,
    })
    plan, _ = _plan_restore(root, {"text_hook": v3})
    assert plan == {"plans/text-hook.json": {
        "schema": "yap-studio/text-hook@1",
        "ideas": ["One", "Two", "Three"],
        "chosen": None,
        "source": "idea",
    }}
    # Present snapshot chosen not in current 3 ideas switches source from "idea" to "typed".
    plan, _ = _plan_restore(root, {"text_hook": v1})
    assert plan["plans/text-hook.json"]["source"] == "typed"
    assert plan["plans/text-hook.json"]["chosen"] == "Hook one"

    # Switching from whole_video text_hook to opening drops whole_video and keeps kind="opening".
    plan, _ = _plan_restore(root, {"text_hook": v4})
    assert plan["plans/text-hook.json"]["kind"] == "opening"
    assert "whole_video" not in plan["plans/text-hook.json"]
    assert plan["plans/text-hook.json"]["chosen"] == "An opening framing line"

    _json(root / "plans" / "text-hook.json", {
        "schema": "yap-studio/text-hook@1",
        "ideas": [],
        "chosen": "Typed hook",
        "source": "typed",
    })
    assert _plan_restore(root, {"text_hook": v3}) == ({"plans/text-hook.json": None}, [])


def test_journal_validation_accepts_old_and_rejects_unsafe_targets(project: Path) -> None:
    from yap_studio.receipt import sha256_file

    first = save_version(project)
    for bad in ("../escape.json", "versions/current.json", "timeline/bad lane.json",
                "styles\\local.json", "styles/local.txt", "/abs/style.json"):
        _json(project / "versions" / ".rollback.json", {
            "schema": release.ROLLBACK_SCHEMA,
            "version": "v1",
            "files": {
                bad: {
                    "before_sha256": None,
                    "after_sha256": "a" * 64,
                    "staged": f"versions/.rollback/{bad}.staged",
                    "backup": f"versions/.rollback/{bad}.backup",
                },
            },
            "pointer": None,
            "pointer_before_sha256": None,
            "pointer_after_sha256": None,
            "pointer_backup": "versions/.rollback/current.json.backup",
            "result": {"version": "v1"},
        })
        with pytest.raises(VersionError, match="Cannot read a valid rollback journal"):
            release.complete_pending_rollback(project)
    # An old edit-only journal still completes cleanly.
    _json(project / "edit.json", {
        "schema": "yap-studio/edit@1", "words_sha256": {}, "segments": [], "end_hold_s": 0.5,
    })
    rollback_dir = project / "versions" / ".rollback"
    rollback_dir.mkdir(parents=True, exist_ok=True)
    backup = rollback_dir / "edit.json.backup"
    staged = rollback_dir / "edit.json.staged"
    backup.write_bytes((project / "edit.json").read_bytes())
    staged.write_bytes((first.path / "edit.json").read_bytes())
    _json(project / "versions" / ".rollback.json", {
        "schema": release.ROLLBACK_SCHEMA,
        "version": "v1",
        "files": {
            "edit.json": {
                "before_sha256": sha256_file(backup),
                "after_sha256": sha256_file(staged),
                "staged": "versions/.rollback/edit.json.staged",
                "backup": "versions/.rollback/edit.json.backup",
            },
        },
        "pointer": None,
        "pointer_before_sha256": None,
        "pointer_after_sha256": None,
        "pointer_backup": "versions/.rollback/current.json.backup",
        "result": {"version": "v1", "restored": ["edit.json"], "not_restored": [],
                   "cut_stale": True},
    })
    completed = release.complete_pending_rollback(project)
    assert completed is not None and completed["version"] == "v1"
    assert json.loads((project / "edit.json").read_text()) == json.loads(
        (first.path / "edit.json").read_text(),
    )
    assert load_version(project, "v1").id == "v1"
