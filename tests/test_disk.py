"""Disk usage reports, review-protected cleanups, archive/restore, busy checks, and CLI."""

from __future__ import annotations

import json
import os
import stat
import threading
import zipfile
from pathlib import Path

import pytest
from test_assemble import project, refuse_unexpected_matte_work  # noqa: F401
from test_cli_captions import fake_layers  # noqa: F401
from test_cut import write_json
from test_stage_captions import set_elements
from test_stage_graphics import graphic

from yap_studio import cache, cli, receipt
from yap_studio import disk as disk_module
from yap_studio.disk import archive, disk, restore
from yap_studio.errors import InputError, OutputPathError, ValidationError, YapError
from yap_studio.feedback import release
from yap_studio.project.lock import project_lock
from yap_studio.project.receipts import read_receipt, receipt_output_paths
from yap_studio.project.status import status
from yap_studio.review.store import data_dir
from yap_studio.stages import run as chain


@pytest.fixture
def reel(project: Path) -> Path:  # noqa: F811
    """The assembly fixture with a graphic card and the full piece plan a real cut records."""
    path = project / "cut/receipt.json"
    data = json.loads(path.read_bytes())
    data["plan"].update(fps="30/1", pieces=[{
        "segment_id": "s1", "take": "t1", "out_f0": 0, "n_frames": 120,
        "src_t0": "0", "src_t1": "4",
    }])
    write_json(path, data)
    set_elements(project, graphic())
    return project


def _add_scratch(root: Path) -> list[str]:
    extras = [
        ("pilot/x.mp4", b"pilot-bytes" * 64),
        ("stills/sheet.png", b"stills-bytes" * 64),
        (".yap/work/tmp/a.bin", b"work-bytes" * 64),
    ]
    for rel, payload in extras:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return [rel for rel, _ in extras]


def _finish_reel(reel: Path) -> dict:
    result = chain.run(reel)
    assert result["status"] == "finished", result["stopped"]
    assert result["version"] == "v1"
    return result


def test_report_dry_run_clean_and_rebuild(reel: Path) -> None:
    _finish_reel(reel)
    extras = _add_scratch(reel)
    paid_music = reel / ".yap/cache/music/paid.mp3"
    paid_music.parent.mkdir(parents=True, exist_ok=True)
    paid_music.write_bytes(b"paid-music" * 32)
    # Symlinks must count 0 and never be removed.
    symlink = reel / "cut/link-to-project.json"
    symlink.symlink_to(reel / "project.json")

    before = disk([str(reel)])
    assert before["schema"] == "yap-studio/disk@1"
    assert before["mode"] == "report"
    assert before["freed_bytes"] == 0
    assert len(before["projects"]) == 1

    proj = before["projects"][0]
    sizes = proj["bytes"]
    assert (
        sizes["decisions"] + sizes["rebuildable"] + sizes["versions"] + sizes["takes"]
        == sizes["total"]
    )
    rebuildable_paths = {item["path"] for item in proj["rebuildable"]}
    assert any(path.startswith("cut/") for path in rebuildable_paths)
    assert any(path.startswith("captions/") for path in rebuildable_paths)
    assert any(path.startswith("graphics/") for path in rebuildable_paths)
    for extra in extras:
        assert extra in rebuildable_paths

    assert "project.json" not in rebuildable_paths
    assert "edit.json" not in rebuildable_paths
    assert ".yap/cache/music/paid.mp3" not in rebuildable_paths
    assert "cut/link-to-project.json" not in rebuildable_paths
    assert not any(path.endswith("receipt.json") for path in rebuildable_paths)
    assert not any(path.startswith("final/") for path in rebuildable_paths)
    assert not any(path.startswith("versions/") for path in rebuildable_paths)
    assert not any(path.startswith("ingest/takes/") for path in rebuildable_paths)

    dry = disk([str(reel)], clean=True)
    assert dry["mode"] == "dry_run"
    assert dry["freed_bytes"] == sum(item["bytes"] for item in dry["projects"][0]["rebuildable"])
    assert dry["projects"][0]["removed_bytes"] == 0
    assert dry["next"] and "--clean --yes" in dry["next"]
    for rel in rebuildable_paths:
        assert (reel / rel).is_file()

    before_bytes = sizes["total"]
    take_path = (reel / json.loads((reel / "project.json").read_bytes())["takes"][0]["path"])
    take_path = take_path.resolve()

    cleaned = disk([str(reel)], clean=True, yes=True)
    assert cleaned["mode"] == "cleaned"
    assert cleaned["freed_bytes"] == dry["freed_bytes"]
    assert cleaned["projects"][0]["removed_bytes"] == dry["freed_bytes"]
    assert cleaned["next"] and "yap-studio status " in cleaned["next"]

    for rel in rebuildable_paths:
        assert not (reel / rel).exists()
    assert symlink.is_symlink()
    assert not (reel / "pilot").exists()
    assert not (reel / "stills").exists()
    assert not (reel / ".yap/work").exists()

    for kept_path in (
        reel / "project.json",
        reel / "edit.json",
        reel / "cut/receipt.json",
        reel / "captions/receipt.json",
        reel / "graphics/receipt.json",
        reel / "final/receipt.json",
        reel / "versions/v1/manifest.json",
        paid_music,
        take_path,
    ):
        assert kept_path.is_file()
    final_outputs = receipt_output_paths(reel, read_receipt(reel / "final") or {})
    assert final_outputs and all(path.is_file() for path in final_outputs)

    after = disk([str(reel)])
    after_bytes = after["projects"][0]["bytes"]["total"]
    assert after["projects"][0]["bytes"]["rebuildable"] == 0
    assert after_bytes < before_bytes
    print(
        f"disk clean project bytes: before={before_bytes} after={after_bytes} "
        f"freed={cleaned['freed_bytes']}"
    )

    state = status(reel)
    cut_state = next(item for item in state["stages"] if item["name"] == "cut")
    assert cut_state["state"] == "stale"
    assert "missing output" in cut_state["reason"]

    rebuilt = chain.run(reel)
    assert rebuilt["status"] == "finished", rebuilt["stopped"]
    assert (reel / "cut/cut.mp4").is_file()


def test_clean_skips_symlink_target_and_non_stage_receipt_outputs(reel: Path) -> None:
    _finish_reel(reel)
    edit_path = reel / "edit.json"
    edit_bytes = edit_path.read_bytes()

    cut_video = reel / "cut/cut.mp4"
    cut_video.unlink()
    cut_video.symlink_to(edit_path)

    cut_receipt_path = reel / "cut/receipt.json"
    cut_receipt = json.loads(cut_receipt_path.read_bytes())
    cut_receipt["outputs"].extend([
        {
            "path": "edit.json",
            "sha256": receipt.sha256_file(edit_path),
            "bytes": len(edit_bytes),
        },
        {
            "path": "cut/receipt.json",
            "sha256": receipt.sha256_file(cut_receipt_path),
            "bytes": cut_receipt_path.stat().st_size,
        },
    ])
    write_json(cut_receipt_path, cut_receipt)

    music_plan = reel / "music/plan.json"
    write_json(music_plan, {"composition_plan": {}})
    write_json(reel / "music/receipt.json", {
        "schema": "yap-studio/stage-receipt@1",
        "stage": "music",
        "status": "verified",
        "outputs": [{
            "path": "music/plan.json",
            "sha256": receipt.sha256_file(music_plan),
            "bytes": music_plan.stat().st_size,
        }],
    })

    cleaned = disk([str(reel)], clean=True, yes=True)
    rebuildable_paths = {item["path"] for item in cleaned["projects"][0]["rebuildable"]}
    assert "edit.json" not in rebuildable_paths
    assert "cut/cut.mp4" not in rebuildable_paths
    assert "cut/receipt.json" not in rebuildable_paths
    assert "music/plan.json" not in rebuildable_paths
    assert edit_path.is_file()
    assert edit_path.read_bytes() == edit_bytes
    assert cut_video.is_symlink()
    assert cut_receipt_path.is_file()
    assert music_plan.is_file()


def test_review_protection_keeps_entire_stage(
    reel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(tmp_path / "data"))
    _finish_reel(reel)
    cut_video = reel / "cut/cut.mp4"
    sha = receipt.sha256_file(cut_video)
    review_file = data_dir() / "reviews" / f"{sha}.json"
    review_file.parent.mkdir(parents=True, exist_ok=True)
    review_file.write_text("{}\n", encoding="utf-8")

    cut_outputs = {
        path.relative_to(reel.resolve()).as_posix()
        for path in receipt_output_paths(reel, read_receipt(reel / "cut") or {})
        if path.is_file()
    }
    assert cut_outputs

    dry = disk([str(reel)], clean=True)
    proj = dry["projects"][0]
    rebuildable_paths = {item["path"] for item in proj["rebuildable"]}
    kept_by_path = {item["path"]: item for item in proj["kept"]}

    assert cut_outputs.isdisjoint(rebuildable_paths)
    assert cut_outputs <= set(kept_by_path)
    for rel in cut_outputs:
        assert kept_by_path[rel]["reason"] == "a review points at cut/cut.mp4"
    sizes = proj["bytes"]
    assert (
        sizes["decisions"] + sizes["rebuildable"] + sizes["versions"] + sizes["takes"]
        == sizes["total"]
    )


def test_clean_rechecks_reviews_and_changed_files_under_lock(
    reel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(tmp_path / "data"))
    _add_scratch(reel)
    cut_outputs = {
        path.relative_to(reel.resolve()).as_posix()
        for path in receipt_output_paths(reel, read_receipt(reel / "cut") or {})
        if path.is_file()
    }
    assert cut_outputs and "cut/cut.mp4" in cut_outputs

    sha = receipt.sha256_file(reel / "cut/cut.mp4")
    pilot_file = reel / "pilot/x.mp4"
    work_file = reel / ".yap/work/tmp/a.bin"
    orig_work_size = work_file.stat().st_size

    before = disk([str(reel)], clean=True)
    originally_rebuildable = {
        item["path"]: item["bytes"] for item in before["projects"][0]["rebuildable"]
    }
    assert cut_outputs <= set(originally_rebuildable)
    assert {"pilot/x.mp4", "stills/sheet.png", ".yap/work/tmp/a.bin"} <= set(originally_rebuildable)

    real_check_busy = disk_module._check_busy
    calls = 0

    def race_under_lock(root: Path) -> None:
        nonlocal calls
        real_check_busy(root)
        calls += 1
        if calls == 2:
            review_file = data_dir() / "reviews" / f"{sha}.json"
            review_file.parent.mkdir(parents=True, exist_ok=True)
            review_file.write_text("{}\n", encoding="utf-8")
            pilot_file.write_bytes(b"updated-pilot")
            orig_stat = work_file.stat()
            work_file.write_bytes(b"X" * orig_work_size)
            os.utime(
                work_file,
                ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns + 1_000_000),
            )

    monkeypatch.setattr(disk_module, "_check_busy", race_under_lock)

    cleaned = disk([str(reel)], clean=True, yes=True)
    assert calls == 2

    proj = cleaned["projects"][0]
    for rel in sorted(cut_outputs):
        assert (reel / rel).is_file(), f"review-protected cut output was deleted: {rel}"
    assert pilot_file.is_file()
    assert pilot_file.read_bytes() == b"updated-pilot"
    assert work_file.is_file()
    assert work_file.read_bytes() == b"X" * orig_work_size
    assert not (reel / "stills/sheet.png").exists()

    kept_by_path = {item["path"]: item for item in proj["kept"]}
    for rel in cut_outputs:
        assert kept_by_path[rel]["reason"] == "a review points at cut/cut.mp4"
    assert kept_by_path["pilot/x.mp4"]["reason"] == "changed since it was listed"
    assert kept_by_path[".yap/work/tmp/a.bin"]["reason"] == "changed since it was listed"

    skipped = cut_outputs | {"pilot/x.mp4", ".yap/work/tmp/a.bin"}
    expected_removed = sum(
        size for rel, size in originally_rebuildable.items() if rel not in skipped
    )
    assert proj["removed_bytes"] == expected_removed
    assert cleaned["freed_bytes"] == expected_removed
    assert {item["path"] for item in proj["rebuildable"]}.isdisjoint(skipped)
    for item in proj["rebuildable"]:
        assert set(item) == {"path", "bytes"}
    for item in proj["kept"]:
        assert set(item) == {"path", "bytes", "reason"}

    sizes = proj["bytes"]
    assert (
        sizes["decisions"] + sizes["rebuildable"] + sizes["versions"] + sizes["takes"]
        == sizes["total"]
    )


def test_clean_refuses_busy_project(
    reel: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _finish_reel(reel)
    _add_scratch(reel)
    write_json(reel / "captions/progress.json", {"pid": os.getpid(), "step": "rendering"})

    with pytest.raises(YapError) as exc_info:
        disk([str(reel)], clean=True, yes=True)
    assert exc_info.value.code == "project_busy"
    assert exc_info.value.error_type == "project_conflict"
    assert (reel / "cut/cut.mp4").is_file()
    assert (reel / "pilot/x.mp4").is_file()

    assert cli.main(["disk", str(reel), "--clean", "--yes", "--json"]) == 3
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "project_busy"


def test_clean_refuses_active_pilot_render(reel: Path) -> None:
    _add_scratch(reel)
    write_json(reel / "pilot/progress.json", {"pid": os.getpid()})

    with pytest.raises(YapError) as exc_info:
        disk([str(reel)], clean=True, yes=True)
    assert exc_info.value.code == "project_busy"
    assert exc_info.value.error_type == "project_conflict"
    assert "pilot" in exc_info.value.message
    assert (reel / "pilot/x.mp4").is_file()
    assert (reel / "pilot/progress.json").is_file()


def test_caches_only_and_validation_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_cache = tmp_path / "no-cache-yet"
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(missing_cache))
    result = disk()
    assert result["projects"] == []
    assert result["caches"] == []
    assert result["freed_bytes"] == 0
    assert result["next"] is None
    assert not cache.cache_root().exists()

    (missing_cache / "renderer").mkdir(parents=True)
    (missing_cache / "renderer/a.bin").write_bytes(b"x" * 2048)
    populated = disk()
    assert populated["caches"] == [{
        "name": "renderer",
        "path": str((missing_cache / "renderer").resolve()),
        "bytes": 2048,
    }]

    with pytest.raises(ValidationError, match="needs clean"):
        disk(yes=True)

    empty_dir = tmp_path / "not-a-project"
    empty_dir.mkdir()
    with pytest.raises(InputError, match="not-a-project"):
        disk([str(empty_dir)])


@pytest.mark.parametrize("cache_exists", [False, True])
def test_reports_separate_tools_without_creating_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_exists: bool,
) -> None:
    root = tmp_path / "cache"
    tools = tmp_path / "tools"
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(root))
    monkeypatch.setattr(cache, "tools_root", lambda: tools)
    assert disk()["caches"] == []
    assert not root.exists() and not tools.exists()
    expected = []
    if cache_exists:
        root.mkdir()
        (root / "asset").write_bytes(b"abc")
        expected.append({"name": "asset", "path": str(root / "asset"), "bytes": 3})
    for name in ("registry", "renderer"):
        (tools / name).mkdir(parents=True)
        (tools / name / "installed").write_bytes(b"12345")
        expected.append({"name": name, "path": str(tools / name), "bytes": 5})
    assert disk()["caches"] == expected
    assert root.exists() == cache_exists


def test_cli_disk_json_text_and_validation(
    reel: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _finish_reel(reel)
    _add_scratch(reel)

    assert cli.main(["disk", str(reel), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "yap-studio/disk@1"
    assert payload["mode"] == "report"
    assert len(payload["projects"]) == 1

    assert cli.main(["disk", str(reel), "--yes"]) == 2
    assert "error:" in capsys.readouterr().err

    assert cli.main(["disk", str(reel)]) == 0
    text = capsys.readouterr().out
    assert "rebuildable" in text
    assert "next:" in text

    assert cli.main(["disk", str(reel), "--clean"]) == 0
    dry_text = capsys.readouterr().out
    assert "would remove" in dry_text
    assert "--clean --yes" in dry_text


def test_archive_restore_round_trip_with_final(reel: Path, tmp_path: Path) -> None:
    write_json(reel / "qa/report.json", {"status": "pass"})
    _finish_reel(reel)
    _add_scratch(reel)
    paid_music = reel / ".yap/cache/music/paid.mp3"
    paid_music.parent.mkdir(parents=True, exist_ok=True)
    paid_music.write_bytes(b"paid-music" * 32)
    release.approve(reel, "v1")

    take_path = (reel / json.loads((reel / "project.json").read_bytes())["takes"][0]["path"])
    take_path = take_path.resolve()

    out_dir = tmp_path / "archives"
    archived = archive(str(reel), to=str(out_dir), with_final=True)
    assert archived["schema"] == "yap-studio/archive-result@1"
    archive_file = Path(archived["archive"])
    assert archive_file == (out_dir / "story-archive.zip").resolve()
    assert archive_file.is_file()
    assert archived["bytes"] == archive_file.stat().st_size
    assert archived["final"]["version"] == "v1"
    assert archived["final"]["path"] == "versions/v1/media.mp4"
    assert archived["final"]["sha256"] == receipt.sha256_file(reel / "versions/v1/media.mp4")
    assert archived["takes"] == [{
        "id": "t1",
        "path": str(take_path),
        "bytes": take_path.stat().st_size,
        "sha256": receipt.sha256_file(take_path),
    }]
    assert any(
        "take t1 is inside the project folder" in warning and str(take_path) in warning
        for warning in archived["warnings"]
    )
    assert archived["next"].startswith("yap-studio restore ")

    media_suffixes = {".mp4", ".mov", ".wav", ".mp3", ".png", ".jpg", ".jpeg", ".webm"}
    with zipfile.ZipFile(archive_file, "r") as zf:
        names = set(zf.namelist())
        assert archived["files"] == len(names)
        assert {
            "project.json",
            "edit.json",
            "archive.json",
            "versions/v1/manifest.json",
            "versions/v1/media.mp4",
            ".yap/cache/music/paid.mp3",
        } <= names
        assert not any(
            name.startswith(("cut/", "captions/", "graphics/", "final/"))
            and Path(name).suffix.lower() in media_suffixes
            for name in names
        )
        assert not any(name.startswith(("takes/", "ingest/takes/", "pilot/", "stills/"))
                       for name in names)
        assert all(
            name.startswith(".yap/cache/music/")
            for name in names
            if name.startswith(".yap/")
        )
        manifest = json.loads(zf.read("archive.json"))
        assert manifest["schema"] == "yap-studio/archive@1"
        assert manifest["project"] == "story"
        assert manifest["created"]
        assert manifest["takes"] == archived["takes"]
        assert manifest["final"] == archived["final"]

    restored_dir = tmp_path / "restored" / "project"
    restored = restore(str(archive_file), str(restored_dir))
    assert restored["schema"] == "yap-studio/restore@1"
    assert restored["dir"] == str(restored_dir.resolve())
    assert restored["takes"] == archived["takes"]
    assert restored["final"] == archived["final"]
    assert restored["next"].startswith("yap-studio run ")
    assert not (restored_dir / "archive.json").exists()
    assert (restored_dir / "versions/v1/media.mp4").is_file()
    assert (restored_dir / ".yap/cache/music/paid.mp3").is_file()

    restored_project = json.loads((restored_dir / "project.json").read_bytes())
    assert restored_project["takes"][0]["path"] == str(take_path)
    assert restored_project["takes"][0]["crop_x"] == 0.5

    rebuilt = chain.run(restored_dir)
    assert rebuilt["status"] == "finished", rebuilt["stopped"]
    assert rebuilt["final"] and (restored_dir / rebuilt["final"]).is_file()


def test_archive_restore_keeps_pending_and_paid_voice_files(
    reel: Path, tmp_path: Path,
) -> None:
    expected = {
        ".yap/music/pending.json": b'{"request_id":"m1","status":"pending"}\n',
        ".yap/voice/pending.json": b'{"request_id":"v1","status":"pending"}\n',
        ".yap/cache/voice/x.mp3": b"\x00\xffvoice-audio-bytes",
    }
    for rel, payload in expected.items():
        target = reel / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)

    archived = archive(str(reel), to=str(tmp_path / "archives"))
    with zipfile.ZipFile(archived["archive"], "r") as zf:
        names = set(zf.namelist())
        assert set(expected) <= names
        assert ".yap/identity.json" not in names

    restored_dir = tmp_path / "restored"
    restore(archived["archive"], str(restored_dir))
    for rel, payload in expected.items():
        assert (restored_dir / rel).read_bytes() == payload


def test_restore_refuses_changed_or_missing_take(reel: Path, tmp_path: Path) -> None:
    _finish_reel(reel)
    archived = archive(str(reel), to=str(tmp_path / "archives"))
    archive_file = archived["archive"]
    take_path = Path(archived["takes"][0]["path"])

    with take_path.open("ab") as handle:
        handle.write(b"x")

    target = tmp_path / "cannot-restore"
    with pytest.raises(YapError) as exc_info:
        restore(archive_file, str(target))
    assert exc_info.value.code == "takes_changed"
    assert exc_info.value.error_type == "input_error"
    assert "t1" in exc_info.value.message
    assert str(take_path) in exc_info.value.message
    assert "changed" in exc_info.value.message
    assert exc_info.value.suggested_action == (
        "Put the original take back at that path, then restore again."
    )
    assert not target.exists()

    take_path.unlink()
    empty_target = tmp_path / "empty-target"
    empty_target.mkdir()
    with pytest.raises(YapError) as missing_info:
        restore(archive_file, str(empty_target))
    assert missing_info.value.code == "takes_changed"
    assert "t1" in missing_info.value.message
    assert str(take_path) in missing_info.value.message
    assert "missing" in missing_info.value.message
    assert list(empty_target.iterdir()) == []


def test_archive_with_final_requires_approval(reel: Path, tmp_path: Path) -> None:
    _finish_reel(reel)
    with pytest.raises(YapError) as exc_info:
        archive(str(reel), to=str(tmp_path / "archives"), with_final=True)
    assert exc_info.value.code == "no_approved_final"
    assert exc_info.value.suggested_action == (
        "Approve a version with yap-studio versions approve, or drop --with-final."
    )
    assert not (tmp_path / "archives" / "story-archive.zip").exists()


def test_archive_existing_and_nonempty_restore_refuse(
    reel: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _finish_reel(reel)
    out_dir = tmp_path / "archives"
    first = archive(str(reel), to=str(out_dir))

    with pytest.raises(OutputPathError):
        archive(str(reel), to=str(out_dir))
    assert cli.main(["archive", str(reel), "--to", str(out_dir), "--json"]) == 3
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "archive_exists"

    nonempty = tmp_path / "already-used"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("hi\n", encoding="utf-8")
    with pytest.raises(OutputPathError):
        restore(first["archive"], str(nonempty))
    assert cli.main(["restore", first["archive"], str(nonempty), "--json"]) == 3
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["type"] == "validation_error"


def test_restore_refuses_unsafe_zip_members(reel: Path, tmp_path: Path) -> None:
    _finish_reel(reel)
    archived = archive(str(reel), to=str(tmp_path / "base"))
    with zipfile.ZipFile(archived["archive"], "r") as zf:
        manifest_bytes = zf.read("archive.json")
        project_bytes = zf.read("project.json")

    for label, setup in (
        ("absolute", lambda z: z.writestr("/etc/evil.txt", b"x")),
        ("traversal", lambda z: z.writestr("../escape.txt", b"x")),
        ("symlink", lambda z: _write_zip_symlink(z, "link.txt", "project.json")),
    ):
        bad_zip = tmp_path / f"bad-{label}.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("archive.json", manifest_bytes)
            zf.writestr("project.json", project_bytes)
            setup(zf)
        dest = tmp_path / f"dest-{label}"
        with pytest.raises(InputError):
            restore(str(bad_zip), str(dest))
        assert not dest.exists()


def test_restore_refuses_colliding_zip_members(reel: Path, tmp_path: Path) -> None:
    archived = archive(str(reel), to=str(tmp_path / "base"))
    with zipfile.ZipFile(archived["archive"], "r") as zf:
        manifest_bytes = zf.read("archive.json")
        project_bytes = zf.read("project.json")

    for label, extra_entries in (
        ("dot-duplicate", [("./project.json", project_bytes)]),
        ("file-then-child", [("a", b"x"), ("a/b", b"y")]),
        ("child-then-file", [("a/b", b"y"), ("a", b"x")]),
        ("file-then-dir", [("a", b"x"), ("a/", b"")]),
        ("dir-then-file", [("a/", b""), ("a", b"x")]),
    ):
        bad_zip = tmp_path / f"collide-{label}.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("archive.json", manifest_bytes)
            zf.writestr("project.json", project_bytes)
            for name, payload in extra_entries:
                zf.writestr(name, payload)

        dest = tmp_path / f"dest-{label}"
        with pytest.raises(InputError):
            restore(str(bad_zip), str(dest))
        assert not dest.exists()

        empty_dest = tmp_path / f"empty-{label}"
        empty_dest.mkdir()
        with pytest.raises(InputError):
            restore(str(bad_zip), str(empty_dest))
        assert list(empty_dest.iterdir()) == []


def test_restore_refuses_manifest_take_mismatch(reel: Path, tmp_path: Path) -> None:
    archived = archive(str(reel), to=str(tmp_path / "base"))
    with zipfile.ZipFile(archived["archive"], "r") as zf:
        manifest = json.loads(zf.read("archive.json"))
        other_members = [
            (name, zf.read(name)) for name in zf.namelist() if name != "archive.json"
        ]
    take_entry = manifest["takes"][0]

    for label, takes, expected_id in (
        ("empty", [], "t1"),
        ("duplicate", [take_entry, dict(take_entry)], "t1"),
        ("extra", [take_entry, {**take_entry, "id": "t2"}], "t2"),
    ):
        rewritten = tmp_path / f"mismatch-{label}.zip"
        bad_manifest = {**manifest, "takes": takes}
        with zipfile.ZipFile(rewritten, "w") as zf:
            for name, payload in other_members:
                zf.writestr(name, payload)
            zf.writestr("archive.json", json.dumps(bad_manifest))

        dest = tmp_path / f"dest-{label}"
        with pytest.raises(InputError) as exc_info:
            restore(str(rewritten), str(dest))
        assert expected_id in exc_info.value.message
        assert not dest.exists()


def test_restore_refuses_oversized_archive_json_members(reel: Path, tmp_path: Path) -> None:
    archived = archive(str(reel), to=str(tmp_path / "base"))
    with zipfile.ZipFile(archived["archive"], "r") as zf:
        members = {name: zf.read(name) for name in zf.namelist()}

    padding = b" " * (16 * 1024 * 1024 + 1)
    for oversized_member in ("archive.json", "project.json"):
        bad_zip = tmp_path / f"oversized-{oversized_member}.zip"
        with zipfile.ZipFile(bad_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, payload in members.items():
                if name == oversized_member:
                    payload = payload + padding
                zf.writestr(name, payload)

        dest = tmp_path / f"dest-{oversized_member}"
        with pytest.raises(InputError) as exc_info:
            restore(str(bad_zip), str(dest))
        assert oversized_member in exc_info.value.message
        assert not dest.exists()


def _write_zip_symlink(zf: zipfile.ZipFile, name: str, target: str) -> None:
    info = zipfile.ZipInfo(name)
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    zf.writestr(info, target)


def test_cli_archive_and_restore_json(
    reel: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _finish_reel(reel)
    out_dir = tmp_path / "cli-archives"
    assert cli.main(["archive", str(reel), "--to", str(out_dir), "--json"]) == 0
    archive_payload = json.loads(capsys.readouterr().out)
    assert archive_payload["schema"] == "yap-studio/archive-result@1"
    assert Path(archive_payload["archive"]).is_file()

    dest = tmp_path / "cli-restored"
    assert cli.main(["restore", archive_payload["archive"], str(dest), "--json"]) == 0
    restore_payload = json.loads(capsys.readouterr().out)
    assert restore_payload["schema"] == "yap-studio/restore@1"
    assert restore_payload["dir"] == str(dest.resolve())
    assert (dest / "project.json").is_file()

    text_out_dir = tmp_path / "cli-text-archives"
    assert cli.main(["archive", str(reel), "--to", str(text_out_dir)]) == 0
    archive_text = capsys.readouterr().out
    assert "archived " in archive_text
    assert "warning: take t1 is inside the project folder" in archive_text
    assert "next: yap-studio restore " in archive_text

    text_dest = tmp_path / "cli-text-restored"
    assert cli.main(["restore", str(text_out_dir / "story-archive.zip"), str(text_dest)]) == 0
    restore_text = capsys.readouterr().out
    assert "restored " in restore_text
    assert "next: yap-studio run " in restore_text


def test_disk_counts_external_takes_once_plus_in_project_takes(
    reel: Path, tmp_path: Path,
) -> None:
    project_path = reel / "project.json"
    project_data = json.loads(project_path.read_bytes())
    in_project_take = (reel / project_data["takes"][0]["path"]).resolve()
    assert in_project_take.is_relative_to(reel.resolve())
    in_project_size = in_project_take.stat().st_size

    external_take = tmp_path / "external-take.mp4"
    external_take.write_bytes(b"external-take" * 128)
    external_size = external_take.stat().st_size

    project_data["takes"].extend([
        {"id": "t2", "path": str(external_take)},
        {"id": "t3", "path": str(external_take)},
    ])
    write_json(project_path, project_data)

    report = disk([str(reel)])
    sizes = report["projects"][0]["bytes"]
    assert sizes["takes"] == in_project_size + external_size
    assert (
        sizes["decisions"] + sizes["rebuildable"] + sizes["versions"] + sizes["takes"]
        == sizes["total"]
    )


def test_archive_holds_project_lock_across_manifest_and_zip(
    reel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    extra_take = tmp_path / "extra-take.mp4"
    extra_take.write_bytes(b"extra-take-bytes")

    started = threading.Event()
    writer_error: list[BaseException] = []

    def append_take_under_lock() -> None:
        started.set()
        try:
            with project_lock(reel, timeout_s=5):
                project_file = reel / "project.json"
                data = json.loads(project_file.read_bytes())
                data["takes"].append({"id": "t2", "path": str(extra_take)})
                write_json(project_file, data)
        except BaseException as exc:
            writer_error.append(exc)

    writer = threading.Thread(target=append_take_under_lock)
    real_classify = disk_module._classify_project
    real_write = zipfile.ZipFile.write
    locked_during_zip_write = False

    def classify_with_concurrent_writer(
        root: Path, protected_digests: set[str],
    ) -> tuple[dict, list[str], list[str], dict[str, int]]:
        writer.start()
        assert started.wait(timeout=5)
        writer.join(timeout=0.15)
        return real_classify(root, protected_digests)

    def checked_write(
        self: zipfile.ZipFile,
        filename: str | os.PathLike[str],
        arcname: str | os.PathLike[str] | None = None,
        compress_type: int | None = None,
        compresslevel: int | None = None,
    ) -> None:
        nonlocal locked_during_zip_write
        if arcname == "project.json":
            locked_during_zip_write = writer.is_alive()
        real_write(self, filename, arcname, compress_type, compresslevel)

    monkeypatch.setattr(disk_module, "_classify_project", classify_with_concurrent_writer)
    monkeypatch.setattr(zipfile.ZipFile, "write", checked_write)

    try:
        archived = archive(str(reel), to=str(tmp_path / "archives"))
    finally:
        if writer.ident is not None:
            writer.join(timeout=5)

    assert not writer.is_alive()
    assert not writer_error

    with zipfile.ZipFile(archived["archive"], "r") as zf:
        manifest = json.loads(zf.read("archive.json"))
        archived_project = json.loads(zf.read("project.json"))

    assert [take["id"] for take in archived_project["takes"]] == [
        take["id"] for take in manifest["takes"]
    ] == ["t1"]
    assert locked_during_zip_write

    restored = restore(archived["archive"], str(tmp_path / "restored"))
    assert [take["id"] for take in restored["takes"]] == ["t1"]
    assert [
        take["id"] for take in json.loads((reel / "project.json").read_bytes())["takes"]
    ] == ["t1", "t2"]
