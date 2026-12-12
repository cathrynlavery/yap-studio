"""Recording source media usage in the catalog when versions are saved."""

from __future__ import annotations

import copy
import json
import logging
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import synth_broll as synth
from test_feedback_versions import _json, _receipt_inputs, _render_media, _update_cut

from yap_studio.cli import main
from yap_studio.errors import InputError, ValidationError
from yap_studio.feedback.versions import (
    LAYERS_SCHEMA,
    VersionManifest,
    load_versions,
    save_version,
)
from yap_studio.media.catalog import (
    add_paths,
    catalog_path,
    get_item,
    list_items,
    load_catalog,
    update_catalog,
    validate_catalog,
)
from yap_studio.media.usage import (
    _merge_ranges,
    _record_version,
    media_backfill,
    media_unused,
    media_used,
    media_where,
    record_version_usage,
)
from yap_studio.receipt import sha256_file
from yap_studio.registry import REGISTRY, Op
from yap_studio.review.store import ReviewStore, data_dir

NOW = datetime(2026, 10, 5, 22, 0, tzinfo=UTC)
STAMP = "2026-10-05T22:00:00Z"


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))


@pytest.fixture(scope="session")
def sample_take(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synth.clip(tmp_path_factory.mktemp("usage") / "take.mp4", colour="blue", duration=3.0)


@pytest.fixture(scope="session")
def sample_broll(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synth.clip(tmp_path_factory.mktemp("usage") / "broll.mp4", colour="red", duration=2.0)


@pytest.fixture(scope="session")
def sample_still(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synth.png(tmp_path_factory.mktemp("usage") / "still.png")


def _set_take_input(root: Path, take_sha: str | None) -> None:
    receipt_path = root / "cut" / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    inputs = _receipt_inputs(root)
    if take_sha is None:
        inputs.pop("take:t1", None)
    else:
        inputs["take:t1"] = take_sha
    receipt["inputs"] = inputs
    _json(receipt_path, receipt)


def _make_project(
    tmp_path: Path, sample_take: Path, *, name: str = "sample-video", include_take_sha: bool = True,
) -> tuple[Path, Path, str]:
    root = tmp_path / name
    _json(root / "project.json", {
        "schema": "yap-studio/project@1",
        "name": name,
        "style": "styles/local.json",
        "takes": [{"id": "t1", "path": "takes/t1.mp4"}],
    })
    _json(root / "styles" / "local.json", {"schema": "yap-studio/style@1", "color": "blue"})
    _json(root / "edit.json", {
        "schema": "yap-studio/edit@1",
        "words_sha256": {"t1": "a" * 64},
        "segments": [],
        "end_hold_s": 0,
    })
    _json(root / "cut" / "cut-words.json", {
        "schema": "yap-studio/cut-words@1",
        "time_base": "output",
        "words_sha256": {"t1": "a" * 64},
        "words": [
            {"id": "t1:0", "segment": "s1", "text": "First", "start": 0.1, "end": 0.5, "conf": 0.9},
            {"id": "t1:1", "segment": "s2", "text": "Second", "start": 1.1, "end": 1.5,
             "conf": None},
        ],
    })
    _json(root / "cut" / "spans.json", {
        "sources": {"t1": "../takes/t1.mp4"},
        "fps": "30/1",
        "segments": [
            {"source": "t1", "start": "0", "end": "1"},
            {"source": "t1", "start": "2", "end": "3"},
        ],
    })
    take_path = root / "takes" / "t1.mp4"
    take_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sample_take, take_path)
    take_sha = sha256_file(take_path)
    _update_cut(root, label="first render")
    _set_take_input(root, take_sha if include_take_sha else None)
    return root, take_path, take_sha


def _write_broll(
    root: Path, elements: list[dict], windows: list[dict] | None = None,
) -> Path | None:
    _json(root / "timeline" / "broll.json", {
        "schema": "yap-studio/timeline@1",
        "elements": elements,
    })
    if windows is None:
        return None
    layers_path = root / "layers.json"
    _json(layers_path, {"schema": LAYERS_SCHEMA, "time_base": "output", "layers": windows})
    return layers_path


def _save_render(root: Path, *, label: str, **kwargs: Any) -> VersionManifest:
    media = root / "final.mov"
    _render_media(media, 60, label=label)
    return save_version(root, media=media, **kwargs)


def test_story_cut_save_ignores_planned_broll_lanes(
    tmp_path: Path, sample_take: Path, sample_broll: Path,
) -> None:
    root, take_path, take_sha = _make_project(tmp_path, sample_take)
    broll_path = Path(shutil.copyfile(sample_broll, tmp_path / "planned-broll.mp4"))
    broll_sha = sha256_file(broll_path)
    layers_path = _write_broll(
        root,
        [{
            "id": "broll-1",
            "kind": "insert",
            "start": {"time": 0.2},
            "end": {"time": 1.2},
            "media": {"path": str(broll_path), "sha256": broll_sha, "in_s": 0.5},
        }],
        [{"id": "broll-1", "kind": "insert", "start": 0.2, "end": 1.2, "text": None}],
    )

    manifest = save_version(root, layers=layers_path, now=lambda: NOW)
    assert manifest.media["source"] == "cut/cut.mp4"

    items = {item["sha256"]: item for item in list_items()}
    assert set(items) == {take_sha}
    assert items[take_sha]["used"] == [{
        "project": "sample-video",
        "project_dir": str(root.resolve()),
        "version": "v1",
        "version_sha256": manifest.media["sha256"],
        "saved_at": STAMP,
        "as": "take",
        "ranges": [[0.0, 1.0], [2.0, 3.0]],
    }]
    where = media_where(str(broll_path))
    assert where["catalogued"] is False
    assert where["uses"] == []
    assert [item["path"] for item in media_used()["items"]] == [str(take_path.resolve())]


def test_record_on_save_adds_take_and_broll_with_ranges(
    tmp_path: Path, sample_take: Path, sample_broll: Path,
) -> None:
    root, take_path, take_sha = _make_project(tmp_path, sample_take)
    broll_path = Path(shutil.copyfile(sample_broll, tmp_path / "external-broll.mp4"))
    broll_sha = sha256_file(broll_path)
    layers_path = _write_broll(
        root,
        [{
            "id": "broll-1",
            "kind": "insert",
            "start": {"time": 0.2},
            "end": {"time": 1.2},
            "media": {"path": str(broll_path), "sha256": broll_sha, "in_s": 0.5},
        }],
        [{"id": "broll-1", "kind": "insert", "start": 0.2, "end": 1.2, "text": None}],
    )

    manifest = _save_render(root, label="v1", layers=layers_path, now=lambda: NOW)

    items = {item["sha256"]: item for item in list_items()}
    assert set(items) == {take_sha, broll_sha}

    take_item = items[take_sha]
    assert take_item["kind"] == "video"
    assert take_item["width"] == 160 and take_item["height"] == 90
    assert take_item["locations"][0]["path"] == str(take_path.resolve())
    assert take_item["used"] == [{
        "project": "sample-video",
        "project_dir": str(root.resolve()),
        "version": "v1",
        "version_sha256": manifest.media["sha256"],
        "saved_at": STAMP,
        "as": "take",
        "ranges": [[0.0, 1.0], [2.0, 3.0]],
    }]

    broll_item = items[broll_sha]
    assert broll_item["kind"] == "video"
    assert broll_item["locations"][0]["path"] == str(broll_path.resolve())
    assert broll_item["used"] == [{
        "project": "sample-video",
        "project_dir": str(root.resolve()),
        "version": "v1",
        "version_sha256": manifest.media["sha256"],
        "saved_at": STAMP,
        "as": "insert",
        "ranges": [[0.5, 1.5]],
    }]


def test_record_version_usage_is_idempotent_and_moved_project_dir_adds_a_record(
    tmp_path: Path, sample_take: Path, sample_broll: Path,
) -> None:
    root, _, take_sha = _make_project(tmp_path, sample_take)
    broll_path = Path(shutil.copyfile(sample_broll, tmp_path / "broll.mp4"))
    broll_sha = sha256_file(broll_path)
    layers_path = _write_broll(
        root,
        [{
            "id": "broll-1",
            "kind": "insert",
            "start": {"time": 0.2},
            "end": {"time": 1.2},
            "media": {"path": str(broll_path), "sha256": broll_sha, "in_s": 0.5},
        }],
        [{"id": "broll-1", "kind": "insert", "start": 0.2, "end": 1.2, "text": None}],
    )
    manifest = _save_render(root, label="v1", layers=layers_path, now=lambda: NOW)
    before = load_catalog()

    result = record_version_usage(root, manifest)
    assert result is not None
    assert result["version"] == "v1"
    assert result["project"] == "sample-video"
    assert result["missing"] == []
    assert load_catalog() == before

    moved_project = tmp_path / "moved-project"
    moved_project.mkdir()
    record_version_usage(moved_project, manifest)
    items = {item["sha256"]: item for item in list_items()}
    expected_dirs = {str(root.resolve()), str(moved_project.resolve())}
    assert len(items[take_sha]["used"]) == 2
    assert {entry["project_dir"] for entry in items[take_sha]["used"]} == expected_dirs
    assert len(items[broll_sha]["used"]) == 2
    assert {entry["project_dir"] for entry in items[broll_sha]["used"]} == expected_dirs


def test_identical_render_bytes_across_versions_and_projects_preserve_usage(
    tmp_path: Path, sample_take: Path,
) -> None:
    root_a, _, take_sha = _make_project(tmp_path / "a", sample_take, name="project-a")
    v1_bytes = (root_a / "cut" / "cut.mp4").read_bytes()
    v1_a = save_version(root_a, now=lambda: NOW)

    _update_cut(root_a, label="other")
    _set_take_input(root_a, take_sha)
    save_version(root_a, now=lambda: datetime(2026, 10, 6, 22, 0, tzinfo=UTC))

    _update_cut(root_a, content=v1_bytes)
    _set_take_input(root_a, take_sha)
    v3_a = save_version(root_a, now=lambda: datetime(2026, 10, 7, 22, 0, tzinfo=UTC))

    root_b, _, take_sha_b = _make_project(tmp_path / "b", sample_take, name="project-b")
    assert take_sha_b == take_sha
    _update_cut(root_b, content=v1_bytes)
    _set_take_input(root_b, take_sha_b)
    v1_b = save_version(root_b, now=lambda: datetime(2026, 10, 8, 22, 0, tzinfo=UTC))

    assert v1_a.media["sha256"] == v3_a.media["sha256"] == v1_b.media["sha256"]

    items = {item["sha256"]: item for item in list_items()}
    assert set(items) == {take_sha}
    assert {(entry["project"], entry["version"]) for entry in items[take_sha]["used"]} == {
        ("project-a", "v1"),
        ("project-a", "v2"),
        ("project-a", "v3"),
        ("project-b", "v1"),
    }
    assert len(items[take_sha]["used"]) == 4


def test_same_project_name_in_different_folders_preserves_both_v1_uses(
    tmp_path: Path, sample_take: Path,
) -> None:
    root_one, take_one, take_sha_one = _make_project(tmp_path / "one", sample_take, name="demo")
    root_two, _, take_sha_two = _make_project(tmp_path / "two", sample_take, name="demo")
    assert take_sha_one == take_sha_two

    save_version(root_one, now=lambda: NOW)
    save_version(root_two, now=lambda: datetime(2026, 10, 6, 22, 0, tzinfo=UTC))

    items = {item["sha256"]: item for item in list_items()}
    assert set(items) == {take_sha_one}
    used = items[take_sha_one]["used"]
    expected_dirs = {str(root_one.resolve()), str(root_two.resolve())}
    assert len(used) == 2
    assert {(entry["project_dir"], entry["version"]) for entry in used} == {
        (str(root_one.resolve()), "v1"),
        (str(root_two.resolve()), "v1"),
    }

    uses = media_where(str(take_one))["uses"]
    assert len(uses) == 2
    assert {entry["project_dir"] for entry in uses} == expected_dirs
    assert media_unused()["items"] == []


def test_moved_and_deleted_catalogued_files_match_by_identity(
    tmp_path: Path, sample_take: Path, sample_broll: Path, sample_still: Path,
) -> None:
    original_broll = Path(shutil.copyfile(sample_broll, tmp_path / "original-broll.mp4"))
    deleted_still = Path(shutil.copyfile(sample_still, tmp_path / "gone-still.png"))
    add_paths([original_broll, deleted_still], now=lambda: NOW)
    initial = {item["sha256"]: item["id"] for item in list_items()}
    broll_sha = sha256_file(original_broll)
    still_sha = sha256_file(deleted_still)
    broll_id = initial[broll_sha]
    still_id = initial[still_sha]

    moved_broll = original_broll.rename(tmp_path / "renamed-broll.mp4")
    deleted_still.unlink()

    root, _, take_sha = _make_project(tmp_path, sample_take)
    layers_path = _write_broll(
        root,
        [
            {
                "id": "broll-moved",
                "kind": "insert",
                "start": {"time": 0.2},
                "end": {"time": 1.2},
                "media": {"path": str(moved_broll), "sha256": broll_sha, "in_s": 0.25},
            },
            {
                "id": "still-gone",
                "kind": "overlay",
                "start": {"time": 0.5},
                "end": {"time": 1.5},
                "media": {"path": str(deleted_still), "sha256": still_sha},
            },
        ],
        [
            {"id": "broll-moved", "kind": "insert", "start": 0.2, "end": 1.2, "text": None},
            {"id": "still-gone", "kind": "overlay", "start": 0.5, "end": 1.5, "text": None},
        ],
    )

    manifest = _save_render(root, label="v1", layers=layers_path, now=lambda: NOW)

    items = list_items()
    assert len(items) == 3
    assert {item["sha256"] for item in items} == {broll_sha, still_sha, take_sha}
    assert get_item(broll_id)["used"] == [{
        "project": "sample-video",
        "project_dir": str(root.resolve()),
        "version": "v1",
        "version_sha256": manifest.media["sha256"],
        "saved_at": STAMP,
        "as": "insert",
        "ranges": [[0.25, 1.25]],
    }]
    assert get_item(still_id)["used"] == [{
        "project": "sample-video",
        "project_dir": str(root.resolve()),
        "version": "v1",
        "version_sha256": manifest.media["sha256"],
        "saved_at": STAMP,
        "as": "overlay",
        "ranges": [],
    }]


def test_save_succeeds_and_logs_one_warning_when_catalog_is_unreadable(
    tmp_path: Path, sample_take: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    target = catalog_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    garbage = b"{not valid json at all!!"
    target.write_bytes(garbage)

    root, _, _ = _make_project(tmp_path, sample_take)
    with caplog.at_level(logging.WARNING, logger="yap_studio"):
        manifest = save_version(root, now=lambda: NOW)

    assert load_versions(root) == (manifest,)
    assert target.read_bytes() == garbage
    warnings = [record for record in caplog.records if record.name == "yap_studio"]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert "footage library not updated for sample-video v1:" in warnings[0].getMessage()


def test_save_succeeds_and_warns_when_source_is_missing(
    tmp_path: Path, sample_take: Path, sample_broll: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    root, _, take_sha = _make_project(tmp_path, sample_take)
    layers_path = _write_broll(
        root,
        [{
            "id": "insert-missing",
            "kind": "insert",
            "media": {"path": str(tmp_path / "nope.mp4"), "sha256": "c" * 64},
        }],
        [{"id": "insert-missing", "kind": "insert", "start": 0.2, "end": 1.2, "text": None}],
    )

    with caplog.at_level(logging.WARNING, logger="yap_studio"):
        manifest = _save_render(root, label="v1", layers=layers_path, now=lambda: NOW)

    assert load_versions(root) == (manifest,)
    items = {item["sha256"]: item for item in list_items()}
    assert set(items) == {take_sha}
    assert items[take_sha]["used"][0]["version"] == "v1"
    warnings = [record for record in caplog.records if record.name == "yap_studio"]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert (
        "footage library: 1 source(s) for sample-video v1 could not be recorded"
        in warnings[0].getMessage()
    )

    caplog.clear()
    broll_path = Path(shutil.copyfile(sample_broll, tmp_path / "present.mp4"))
    layers_v2 = _write_broll(
        root,
        [{
            "id": "insert-present",
            "kind": "insert",
            "media": {"path": str(broll_path), "sha256": sha256_file(broll_path)},
        }],
        [{"id": "insert-present", "kind": "insert", "start": 0.2, "end": 1.2, "text": None}],
    )
    with caplog.at_level(logging.WARNING, logger="yap_studio"):
        _save_render(root, label="v2", layers=layers_v2, now=lambda: NOW)

    assert [record for record in caplog.records if record.name == "yap_studio"] == []


def test_no_sources_does_not_create_catalog_file(
    tmp_path: Path, sample_take: Path,
) -> None:
    root, _, _ = _make_project(tmp_path, sample_take, include_take_sha=False)
    manifest = save_version(root, now=lambda: NOW)

    assert load_versions(root) == (manifest,)
    assert not catalog_path().exists()
    assert record_version_usage(root, manifest) == {
        "version": "v1",
        "project": "sample-video",
        "recorded": [],
        "missing": [],
    }
    assert not catalog_path().exists()


def test_speed_fit_numeric_speed_no_window_and_missing_source(
    tmp_path: Path, sample_take: Path, sample_broll: Path,
) -> None:
    root, _, _ = _make_project(tmp_path, sample_take, include_take_sha=False)
    broll_path = Path(shutil.copyfile(sample_broll, tmp_path / "speed.mp4"))
    broll_sha = sha256_file(broll_path)
    missing_sha = "c" * 64
    layers_path = _write_broll(
        root,
        [
            {
                "id": "bg-fast",
                "kind": "background",
                "media": {"path": str(broll_path), "sha256": broll_sha, "in_s": 0.1, "speed": 2},
            },
            {
                "id": "bg-fit",
                "kind": "background",
                "media": {"path": str(broll_path), "sha256": broll_sha, "in_s": 1.0,
                          "speed": "fit"},
            },
            {
                "id": "overlay-nowindow",
                "kind": "overlay",
                "media": {"path": str(broll_path), "sha256": broll_sha, "in_s": 0.5},
            },
            {
                "id": "insert-missing",
                "kind": "insert",
                "media": {"path": str(tmp_path / "nope.mp4"), "sha256": missing_sha},
            },
        ],
        [
            {"id": "bg-fast", "kind": "background", "start": 0.0, "end": 0.3, "text": None},
            {"id": "bg-fit", "kind": "background", "start": 0.5, "end": 1.5, "text": None},
        ],
    )

    manifest = _save_render(root, label="v1", layers=layers_path, now=lambda: NOW)
    result = _record_version(root, manifest)
    assert result == {
        "version": "v1",
        "project": "sample-video",
        "recorded": [{"id": "m1", "as": "background"}, {"id": "m1", "as": "overlay"}],
        "missing": [missing_sha],
    }
    item = get_item("m1")
    assert [(entry["as"], entry["ranges"]) for entry in item["used"]] == [
        ("background", [[0.1, 0.7], [1.0, None]]),
        ("overlay", []),
    ]


def test_merge_ranges_sorts_merges_rounds_and_absorbs_open_end() -> None:
    assert _merge_ranges([]) == []
    assert _merge_ranges([
        (2.0, 3.0004), (0.0, 1.0), (1.0, 1.5), (0.5, 1.2), (3.0004, 4.0),
    ]) == [[0.0, 1.5], [2.0, 4.0]]
    assert _merge_ranges([(5.0, 6.0), (1.0, None), (2.0, 3.0), (0.0, 1.0)]) == [[0.0, None]]
    assert _merge_ranges([(0.0, 0.5), (2.0, None), (3.0, 4.0)]) == [[0.0, 0.5], [2.0, None]]


def test_ingest_copy_candidate_and_unreadable_lane_skipped(
    tmp_path: Path, sample_take: Path,
) -> None:
    root, take_path, take_sha = _make_project(tmp_path, sample_take)
    copied = root / "ingest" / "takes" / "t1.mp4"
    copied.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(take_path, copied)
    _json(root / "ingest" / "ingest.json", {
        "takes": [{"id": "t1", "path": "takes/t1.mp4", "copy": "ingest/takes/t1.mp4"}],
    })
    (root / "timeline").mkdir(parents=True, exist_ok=True)
    (root / "timeline" / "broken.json").write_text("{not json", encoding="utf-8")

    manifest = _save_render(root, label="v1", now=lambda: NOW)
    take_path.unlink()
    (root / "project.json").write_text("{unreadable", encoding="utf-8")
    catalog_path().unlink()

    result = _record_version(root, manifest)
    assert result == {
        "version": "v1",
        "project": "sample-video",
        "recorded": [{"id": "m1", "as": "take"}],
        "missing": [],
    }
    item = get_item("m1")
    assert item["sha256"] == take_sha
    assert item["locations"][0]["path"] == str(copied.resolve())


@pytest.mark.parametrize("defect", [
    "not_list", "missing_key", "extra_key", "empty_project", "relative_dir",
    "bad_version", "bad_sha", "bad_saved_at", "bad_as", "end_before_start",
    "negative_start", "nonfinite_end", "bool_start", "range_len",
])
def test_validate_catalog_rejects_malformed_used_entry(
    tmp_path: Path, sample_broll: Path, defect: str,
) -> None:
    clip = Path(shutil.copyfile(sample_broll, tmp_path / "clip.mp4"))
    add_paths([clip], now=lambda: NOW)
    document = load_catalog()
    entry: dict = {
        "project": "demo",
        "project_dir": str(tmp_path.resolve()),
        "version": "v1",
        "version_sha256": "a" * 64,
        "saved_at": STAMP,
        "as": "take",
        "ranges": [[0.0, 1.5], [2.0, None]],
    }
    item = copy.deepcopy(document["items"][0])
    item["used"] = [entry]
    document["items"][0] = item
    validate_catalog(document, catalog_path())

    if defect == "not_list":
        item["used"] = entry
    elif defect == "missing_key":
        del entry["ranges"]
    elif defect == "extra_key":
        entry["extra"] = 1
    elif defect == "empty_project":
        entry["project"] = "   "
    elif defect == "relative_dir":
        entry["project_dir"] = "relative/project"
    elif defect == "bad_version":
        entry["version"] = "v0"
    elif defect == "bad_sha":
        entry["version_sha256"] = "z" * 64
    elif defect == "bad_saved_at":
        entry["saved_at"] = "2026-10-05"
    elif defect == "bad_as":
        entry["as"] = "caption"
    elif defect == "end_before_start":
        entry["ranges"] = [[2.0, 1.0]]
    elif defect == "negative_start":
        entry["ranges"] = [[-0.5, 1.0]]
    elif defect == "nonfinite_end":
        entry["ranges"] = [[0.0, float("inf")]]
    elif defect == "bool_start":
        entry["ranges"] = [[True, 2.0]]
    else:
        entry["ranges"] = [[0.0]]

    with pytest.raises(InputError, match="not a valid media catalog"):
        validate_catalog(document, catalog_path())


@pytest.fixture(scope="session")
def extra_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synth.clip(
        tmp_path_factory.mktemp("usage") / "extra.mp4", colour="green", duration=1.5,
    )


def test_media_used_lists_sources_orders_newest_first_and_filters_since(
    tmp_path: Path, sample_take: Path, sample_broll: Path,
) -> None:
    root, take_path, take_sha = _make_project(tmp_path, sample_take)
    broll_path = Path(shutil.copyfile(sample_broll, tmp_path / "external-broll.mp4"))
    broll_sha = sha256_file(broll_path)
    layers_path = _write_broll(
        root,
        [{
            "id": "broll-1",
            "kind": "insert",
            "start": {"time": 0.2},
            "end": {"time": 1.2},
            "media": {"path": str(broll_path), "sha256": broll_sha, "in_s": 0.5},
        }],
        [{"id": "broll-1", "kind": "insert", "start": 0.2, "end": 1.2, "text": None}],
    )
    v1 = _save_render(root, label="v1", layers=layers_path, now=lambda: NOW)

    result = media_used()
    assert result["schema"] == "yap-studio/media-used@1"
    by_path = {item["path"]: item for item in result["items"]}
    assert set(by_path) == {str(take_path.resolve()), str(broll_path.resolve())}
    assert [item["id"] for item in result["items"]] == ["m1", "m2"]

    take_entry = by_path[str(take_path.resolve())]
    assert take_entry["kind"] == "video"
    assert take_entry["media_type"] == "clip"
    assert take_entry["uses"] == [{
        "project": "sample-video",
        "project_dir": str(root.resolve()),
        "version": "v1",
        "version_sha256": v1.media["sha256"],
        "saved_at": STAMP,
        "as": "take",
        "ranges": [[0.0, 1.0], [2.0, 3.0]],
    }]

    broll_entry = by_path[str(broll_path.resolve())]
    assert broll_entry["uses"] == [{
        "project": "sample-video",
        "project_dir": str(root.resolve()),
        "version": "v1",
        "version_sha256": v1.media["sha256"],
        "saved_at": STAMP,
        "as": "insert",
        "ranges": [[0.5, 1.5]],
    }]

    # Save a newer version using only the take so take sorts ahead of b-roll and uses newest first.
    later = datetime(2026, 10, 9, 12, 0, tzinfo=UTC)
    (root / "timeline" / "broll.json").unlink()
    _update_cut(root, label="second render")
    _set_take_input(root, take_sha)
    v2 = save_version(root, now=lambda: later)

    after_v2 = media_used()
    assert after_v2["items"][0]["path"] == str(take_path.resolve())
    assert [u["version"] for u in after_v2["items"][0]["uses"]] == ["v2", "v1"]
    assert after_v2["items"][0]["uses"][0]["version_sha256"] == v2.media["sha256"]
    assert after_v2["items"][1]["path"] == str(broll_path.resolve())

    # Since date between v1 and v2 keeps only v2 on take and drops b-roll.
    since_mid = media_used(since="2026-10-08")
    assert len(since_mid["items"]) == 1
    assert since_mid["items"][0]["path"] == str(take_path.resolve())
    assert [u["version"] for u in since_mid["items"][0]["uses"]] == ["v2"]

    # Since in the future returns no items.
    assert media_used(since="2099-01-01") == {
        "schema": "yap-studio/media-used@1",
        "items": [],
    }


def test_media_unused_filters_folder_dates_and_media_type(
    tmp_path: Path, sample_take: Path, extra_clip: Path, sample_still: Path,
) -> None:
    root, _, _ = _make_project(tmp_path, sample_take)
    save_version(root, now=lambda: NOW)

    album_a = tmp_path / "album-a"
    album_b = tmp_path / "album-b"
    album_a.mkdir()
    album_b.mkdir()
    unused_clip = Path(shutil.copyfile(extra_clip, album_a / "unused.mp4"))
    unused_png = Path(shutil.copyfile(sample_still, album_b / "unused.png"))
    add_paths([unused_clip, unused_png], now=lambda: NOW)

    # Control dates via update_catalog: clip uses camera.captured_at (colon format),
    # png uses camera.container_time (ISO format) -> fallback checked too.
    def set_dates(doc: dict) -> None:
        for item in doc["items"]:
            paths = {loc["path"] for loc in item["locations"]}
            if str(unused_clip.resolve()) in paths:
                item["camera"] = {
                    "make": None,
                    "model": None,
                    "software": None,
                    "lens": None,
                    "captured_at": "2026:09:15 08:30:00",
                    "container_time": "2026-09-20T00:00:00Z",
                }
            elif str(unused_png.resolve()) in paths:
                item["camera"] = {
                    "make": None,
                    "model": None,
                    "software": None,
                    "lens": None,
                    "captured_at": None,
                    "container_time": "2026-10-01T14:00:00.000000Z",
                }
                item["added_at"] = "2026-10-05T22:00:00Z"

    update_catalog(set_dates)

    all_unused = media_unused()
    assert all_unused["schema"] == "yap-studio/media-unused@1"
    assert [item["path"] for item in all_unused["items"]] == [
        str(unused_clip.resolve()),
        str(unused_png.resolve()),
    ]
    assert all_unused["items"][0]["date"] == "2026-09-15"
    assert all_unused["items"][0]["kind"] == "video"
    assert all_unused["items"][0]["media_type"] == "clip"
    assert all_unused["items"][0]["duration_s"] is not None
    assert all_unused["items"][1]["date"] == "2026-10-01"
    assert all_unused["items"][1]["kind"] == "image"
    assert all_unused["items"][1]["media_type"] == "screenshot"
    assert all_unused["items"][1]["duration_s"] is None

    # Folder filter matches inside folder and accepts non-existent folders without failing.
    assert [item["path"] for item in media_unused(folder=str(album_a))["items"]] == [
        str(unused_clip.resolve()),
    ]
    assert media_unused(folder=str(tmp_path / "does-not-exist"))["items"] == []

    # Date range filters.
    assert [item["path"] for item in media_unused(since="2026-09-20")["items"]] == [
        str(unused_png.resolve()),
    ]
    assert [item["path"] for item in media_unused(until="2026-09-20")["items"]] == [
        str(unused_clip.resolve()),
    ]
    assert [
        item["path"] for item in media_unused(since="2026-09-15", until="2026-10-01")["items"]
    ] == [str(unused_clip.resolve()), str(unused_png.resolve())]

    # Media type filter.
    assert [item["path"] for item in media_unused(media_type="clip")["items"]] == [
        str(unused_clip.resolve()),
    ]
    assert [item["path"] for item in media_unused(media_type="screenshot")["items"]] == [
        str(unused_png.resolve()),
    ]
    assert media_unused(media_type="photo")["items"] == []

    # When camera is cleared, date falls back to added_at.
    def clear_camera(doc: dict) -> None:
        for item in doc["items"]:
            if any(loc["path"] == str(unused_png.resolve()) for loc in item["locations"]):
                item["camera"] = None

    update_catalog(clear_camera)
    png_only = media_unused(media_type="screenshot")["items"]
    assert png_only[0]["date"] == "2026-10-05"


def test_media_where_used_renamed_uncatalogued_and_missing(
    tmp_path: Path, sample_take: Path, sample_broll: Path, extra_clip: Path,
) -> None:
    root, _, _ = _make_project(tmp_path, sample_take)
    broll_path = Path(shutil.copyfile(sample_broll, tmp_path / "broll-original.mp4"))
    broll_sha = sha256_file(broll_path)
    layers_path = _write_broll(
        root,
        [{
            "id": "broll-1",
            "kind": "insert",
            "start": {"time": 0.2},
            "end": {"time": 1.2},
            "media": {"path": str(broll_path), "sha256": broll_sha, "in_s": 0.5},
        }],
        [{"id": "broll-1", "kind": "insert", "start": 0.2, "end": 1.2, "text": None}],
    )
    manifest = _save_render(root, label="v1", layers=layers_path, now=lambda: NOW)

    found = media_where(str(broll_path))
    assert found["schema"] == "yap-studio/media-where@1"
    assert found["file"] == str(broll_path.resolve())
    assert found["sha256"] == broll_sha
    assert found["catalogued"] is True
    assert found["id"] is not None
    assert found["uses"] == [{
        "project": "sample-video",
        "project_dir": str(root.resolve()),
        "version": "v1",
        "version_sha256": manifest.media["sha256"],
        "saved_at": STAMP,
        "as": "insert",
        "ranges": [[0.5, 1.5]],
    }]

    # Move/rename the file; media_where still finds the same catalog item by content hash.
    renamed = broll_path.rename(tmp_path / "broll-moved.mp4")
    before_bytes = catalog_path().read_bytes()
    moved_found = media_where(str(renamed))
    assert moved_found["file"] == str(renamed.resolve())
    assert moved_found["sha256"] == broll_sha
    assert moved_found["id"] == found["id"]
    assert moved_found["catalogued"] is True
    assert moved_found["uses"] == found["uses"]
    assert catalog_path().read_bytes() == before_bytes

    # Uncatalogued file returns catalogued=False and never modifies catalog.json.
    unknown_clip = Path(shutil.copyfile(extra_clip, tmp_path / "uncatalogued.mp4"))
    unknown_sha = sha256_file(unknown_clip)
    unknown = media_where(str(unknown_clip))
    assert unknown == {
        "schema": "yap-studio/media-where@1",
        "file": str(unknown_clip.resolve()),
        "sha256": unknown_sha,
        "id": None,
        "catalogued": False,
        "uses": [],
    }
    assert catalog_path().read_bytes() == before_bytes

    # Missing file raises InputError.
    with pytest.raises(InputError, match="file not found"):
        media_where(str(tmp_path / "no-such-file.mp4"))


def test_media_backfill_explicit_projects_idempotent_and_review_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_take: Path, sample_broll: Path,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(tmp_path / "data"))
    root, _, take_sha = _make_project(tmp_path, sample_take)
    broll_path = Path(shutil.copyfile(sample_broll, tmp_path / "broll.mp4"))
    broll_sha = sha256_file(broll_path)
    layers_path = _write_broll(
        root,
        [{
            "id": "broll-1",
            "kind": "insert",
            "start": {"time": 0.2},
            "end": {"time": 1.2},
            "media": {"path": str(broll_path), "sha256": broll_sha, "in_s": 0.5},
        }],
        [{"id": "broll-1", "kind": "insert", "start": 0.2, "end": 1.2, "text": None}],
    )
    v1 = _save_render(root, label="v1", layers=layers_path, now=lambda: NOW)

    later = datetime(2026, 10, 6, 22, 0, tzinfo=UTC)
    _update_cut(root, label="second render")
    _set_take_input(root, take_sha)
    _save_render(root, label="v2", layers=layers_path, now=lambda: later)

    # Strip all used entries from the catalog, then backfill explicitly (with duplicate path).
    def clear_used(doc: dict) -> None:
        for item in doc["items"]:
            item.pop("used", None)

    update_catalog(clear_used)
    assert media_used()["items"] == []

    first = media_backfill([str(root), str(root / ".")])
    assert first == {
        "schema": "yap-studio/media-backfill@1",
        "projects": [str(root.resolve())],
        "versions": 2,
        "recorded": 2,
        "missing": [],
        "errors": [],
    }
    used = media_used()
    assert len(used["items"]) == 2
    assert all(len(item["uses"]) == 2 for item in used["items"])

    # Second run is byte-identical.
    after_first = catalog_path().read_bytes()
    second = media_backfill([str(root)])
    assert second == first
    assert catalog_path().read_bytes() == after_first

    # Discover via ReviewStore index when projects=None.
    update_catalog(clear_used)
    assert media_backfill() == {
        "schema": "yap-studio/media-backfill@1",
        "projects": [],
        "versions": 0,
        "recorded": 0,
        "missing": [],
        "errors": [],
    }
    ReviewStore(data_dir()).hash_media(v1.media_path)
    discovered = media_backfill()
    assert discovered == first
    assert len(media_used()["items"]) == 2


def test_media_backfill_errors_and_unreadable_review_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_take: Path,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(tmp_path / "data"))
    not_a_project = tmp_path / "empty-dir"
    not_a_project.mkdir()
    with pytest.raises(InputError, match="not a project folder"):
        media_backfill([str(not_a_project)])

    # Corrupt review store index is treated as no known projects.
    index_path = data_dir() / "media-index.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text("{corrupt json", encoding="utf-8")
    assert media_backfill() == {
        "schema": "yap-studio/media-backfill@1",
        "projects": [],
        "versions": 0,
        "recorded": 0,
        "missing": [],
        "errors": [],
    }

    # Per-version and per-project errors are collected without stopping.
    good_root, _, take_sha = _make_project(tmp_path, sample_take, name="good-proj")
    v1 = save_version(good_root, now=lambda: NOW)
    _update_cut(good_root, label="second render")
    _set_take_input(good_root, take_sha)
    save_version(good_root, now=lambda: datetime(2026, 10, 6, 22, 0, tzinfo=UTC))
    # Corrupt v1's cut-pieces.json so v1 errors while v2 still records.
    (v1.path / "cut-pieces.json").write_text("{broken", encoding="utf-8")

    bad_root, _, _ = _make_project(tmp_path, sample_take, name="bad-proj")
    save_version(bad_root, now=lambda: NOW)
    (bad_root / "versions" / "v1" / "manifest.json").write_text("{broken", encoding="utf-8")

    result = media_backfill([str(bad_root), str(good_root)])
    assert result["projects"] == [str(bad_root.resolve()), str(good_root.resolve())]
    assert result["versions"] == 2
    assert result["recorded"] == 1
    assert len(result["errors"]) == 2
    assert result["errors"][0]["project"] == str(bad_root.resolve())
    assert result["errors"][0]["version"] is None
    assert result["errors"][1]["project"] == str(good_root.resolve())
    assert result["errors"][1]["version"] == "v1"


@pytest.mark.parametrize("bad", ["2026-13-01", "2026-02-30", "2026-1-5", "not-a-date", ""])
def test_bad_date_raises_validation_error(bad: str) -> None:
    with pytest.raises(ValidationError, match="use a date like 2026-12-11"):
        media_used(since=bad)
    with pytest.raises(ValidationError, match="use a date like 2026-12-11"):
        media_unused(since=bad)
    with pytest.raises(ValidationError, match="use a date like 2026-12-11"):
        media_unused(until=bad)


def test_public_functions_derive_registry_schemas() -> None:
    for name, fn in (
        ("media_used", media_used),
        ("media_unused", media_unused),
        ("media_where", media_where),
        ("media_backfill", media_backfill),
    ):
        op = Op(name, fn, summary="Summary.", side_effects="None.")
        schema = op.input_schema()
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False


def test_media_usage_cli_used_unused_where_backfill_and_registry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sample_take: Path,
    sample_broll: Path,
    extra_clip: Path,
    sample_still: Path,
) -> None:
    # Empty catalog messages.
    assert main(["media", "used"]) == 0
    assert capsys.readouterr().out == (
        "No saved version has used catalogued media yet. "
        "Run yap-studio media backfill to scan saved projects.\n"
    )
    assert main(["media", "unused"]) == 0
    assert capsys.readouterr().out == "No unused catalogued media.\n"

    root, take_path, _ = _make_project(tmp_path, sample_take)
    broll_path = Path(shutil.copyfile(sample_broll, tmp_path / "broll-fit.mp4"))
    broll_sha = sha256_file(broll_path)
    layers_path = _write_broll(
        root,
        [
            {
                "id": "broll-fit",
                "kind": "insert",
                "media": {
                    "path": str(broll_path), "sha256": broll_sha, "in_s": 0.5, "speed": "fit",
                },
            },
            {
                "id": "broll-nowin",
                "kind": "overlay",
                "media": {"path": str(broll_path), "sha256": broll_sha},
            },
        ],
        [{"id": "broll-fit", "kind": "insert", "start": 0.2, "end": 1.2, "text": None}],
    )
    _save_render(root, label="v1", layers=layers_path, now=lambda: NOW)

    # media used --json returns the used items after a save.
    assert main(["media", "used", "--json"]) == 0
    used_json = json.loads(capsys.readouterr().out)
    assert used_json["schema"] == "yap-studio/media-used@1"
    assert {item["path"] for item in used_json["items"]} == {
        str(take_path.resolve()),
        str(broll_path.resolve()),
    }

    # media used plain text formats closed ranges, open-end ranges, and unknown ranges.
    assert main(["media", "used"]) == 0
    used_text = capsys.readouterr().out
    assert "t1.mp4: 1 use" in used_text
    assert "  sample-video v1 (2026-10-05) take 0-1 s, 2-3 s" in used_text
    assert "broll-fit.mp4: 2 uses" in used_text
    assert "  sample-video v1 (2026-10-05) insert 0.5 s to end" in used_text
    assert "  sample-video v1 (2026-10-05) overlay seconds not known" in used_text

    # Add an unused clip and an unused still; media unused text lists them and the count line.
    unused_clip = Path(shutil.copyfile(extra_clip, tmp_path / "unused-clip.mp4"))
    unused_still = Path(shutil.copyfile(sample_still, tmp_path / "unused-still.png"))
    add_paths([unused_clip, unused_still], now=lambda: NOW)
    assert main(["media", "unused"]) == 0
    unused_out = capsys.readouterr().out.splitlines()
    assert any("clip" in line and "unused-clip.mp4" in line for line in unused_out)
    assert any("still unused-still.png" in line for line in unused_out)
    assert unused_out[-1] == "2 unused."

    assert main(["media", "unused", "--type", "clip"]) == 0
    filtered_out = capsys.readouterr().out.splitlines()
    assert len(filtered_out) == 2
    assert "unused-clip.mp4" in filtered_out[0]
    assert filtered_out[-1] == "1 unused."

    # media where FILE text for a used file, a catalogued unused file, and an uncatalogued file.
    assert main(["media", "where", str(take_path)]) == 0
    where_used = capsys.readouterr().out
    assert f"{take_path.resolve()} is " in where_used
    assert "; used in 1 saved version:" in where_used
    assert "  sample-video v1 (2026-10-05) take 0-1 s, 2-3 s" in where_used

    assert main(["media", "where", str(unused_clip)]) == 0
    where_unused = capsys.readouterr().out.strip()
    assert where_unused.startswith(f"{unused_clip.resolve()} is m")
    assert where_unused.endswith("; no saved version has used it.")

    uncatalogued = tmp_path / "not-in-catalog.mp4"
    synth.clip(uncatalogued, colour="yellow", duration=1.0)
    assert main(["media", "where", str(uncatalogued)]) == 0
    assert capsys.readouterr().out == (
        f"{uncatalogued.resolve()} is not in the catalog. "
        f"Run yap-studio media add {uncatalogued.resolve()} to add it.\n"
    )

    # MCP-free registry call.
    via_registry = REGISTRY["media_where"].call({"file": str(take_path)})
    assert via_registry["schema"] == "yap-studio/media-where@1"
    assert via_registry["catalogued"] is True
    assert via_registry["uses"][0]["version"] == "v1"

    # media where on a missing file exits 2 with an error: line.
    assert main(["media", "where", str(tmp_path / "does-not-exist.mp4")]) == 2
    missing_captured = capsys.readouterr()
    assert missing_captured.out == ""
    assert "error:" in missing_captured.err

    # media backfill PROJECT --json reports the version count.
    assert main(["media", "backfill", str(root), "--json"]) == 0
    backfill_json = json.loads(capsys.readouterr().out)
    assert backfill_json["schema"] == "yap-studio/media-backfill@1"
    assert backfill_json["projects"] == [str(root.resolve())]
    assert backfill_json["versions"] == 1
    assert backfill_json["recorded"] == 1
    assert backfill_json["errors"] == []

    # media backfill plain text reports errors on stderr and exits 1.
    bad_root, _, _ = _make_project(tmp_path, sample_take, name="broken-video")
    save_version(bad_root, now=lambda: NOW)
    (bad_root / "versions" / "v1" / "cut-pieces.json").write_text("{broken", encoding="utf-8")
    assert main(["media", "backfill", str(root), str(bad_root)]) == 1
    bad_captured = capsys.readouterr()
    assert "Scanned 2 versions in 2 projects; recorded 1." in bad_captured.out
    assert f"error: {bad_root.resolve()} v1:" in bad_captured.err


def test_media_usage_parser_keeps_feedback_versions_lazy() -> None:
    result = subprocess.run([
        sys.executable, "-c",
        "import sys\n"
        "from yap_studio.cli import _parser\n"
        "parser = _parser()\n"
        "used_args = parser.parse_args(['media', 'used'])\n"
        "assert used_args.media_command == 'used'\n"
        "backfill_args = parser.parse_args(['media', 'backfill', 'p'])\n"
        "assert backfill_args.media_command == 'backfill'\n"
        "assert backfill_args.projects == ['p']\n"
        "assert 'yap_studio.feedback.versions' not in sys.modules\n",
    ], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
