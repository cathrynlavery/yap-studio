"""Disk usage reports, review-protected cleanups, busy checks, and CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from test_assemble import project, refuse_unexpected_matte_work  # noqa: F401
from test_cli_captions import fake_layers  # noqa: F401
from test_cut import write_json
from test_stage_captions import set_elements
from test_stage_graphics import graphic

from yap_studio import cache, cli, receipt
from yap_studio.disk import disk
from yap_studio.errors import InputError, ValidationError, YapError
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
