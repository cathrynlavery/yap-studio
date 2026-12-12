"""Recording source media usage in the catalog when versions are saved."""

from __future__ import annotations

import copy
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
import synth_broll as synth
from test_feedback_versions import _json, _receipt_inputs, _update_cut

from yap_studio.errors import InputError
from yap_studio.feedback.versions import LAYERS_SCHEMA, load_versions, save_version
from yap_studio.media.catalog import (
    add_paths,
    catalog_path,
    get_item,
    list_items,
    load_catalog,
    validate_catalog,
)
from yap_studio.media.usage import _merge_ranges, _record_version, record_version_usage
from yap_studio.receipt import sha256_file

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

    manifest = save_version(root, layers=layers_path, now=lambda: NOW)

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


def test_record_version_usage_is_idempotent_and_updates_moved_project_dir(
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
    manifest = save_version(root, layers=layers_path, now=lambda: NOW)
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
    assert len(items[take_sha]["used"]) == 1
    assert items[take_sha]["used"][0]["project_dir"] == str(moved_project.resolve())
    assert len(items[broll_sha]["used"]) == 1
    assert items[broll_sha]["used"][0]["project_dir"] == str(moved_project.resolve())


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

    manifest = save_version(root, layers=layers_path, now=lambda: NOW)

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

    manifest = save_version(root, layers=layers_path, now=lambda: NOW)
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

    manifest = save_version(root, now=lambda: NOW)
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
