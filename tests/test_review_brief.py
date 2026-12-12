"""Review server brief payload and version-revision tracking tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from test_feedback_batch import _cut, _json
from test_feedback_batch import feedback_project as feedback_project
from test_feedback_removed import _source_words
from test_review_server import (
    ReviewServer,
    ReviewStore,
    _in_process_request,
    server_module,
    version_video,
)
from test_review_server import removed_server as removed_server

from yap_studio import receipt
from yap_studio.brief import approve_brief, update_brief
from yap_studio.feedback.versions import load_version, save_version, version_brief_checks


def _build_brief_server(
    feedback_project: Path, tmp_path: Path, monkeypatch,
) -> ReviewServer:
    root = feedback_project
    words_path = _source_words(root)
    words = json.loads(words_path.read_text())
    for word in words["words"]:
        word["start"] += 1
        word["end"] += 1
    _json(words_path, words)

    update_brief(root, {
        "point": "Show why short feedback loops beat big rewrites",
        "audience": "Solo creators shipping weekly videos",
        "hook": "Stop rewriting your whole script at midnight",
        "ask": "Try one 60-second rough cut today",
        "platforms": ["YouTube Shorts", "Instagram Reels"],
        "length_s": 90,
        "must_say": ["Keep the first take", "Review on your phone"],
        "notes": "Keep energy casual",
        "transcript": "Raw voice memo transcript that stays private",
    })
    approve_brief(root)

    for version in (1, 2):
        if version == 2:
            update_brief(root, {"hook": "Cut the intro before you touch the script"})
            _cut(root, label="next brief render")
        _json(root / "removals.json", {"schema": "yap-studio/removals@1", "removals": [
            {"id": "r1", "take": "t1", "start": 2, "end": 3,
             "kind": "filler", "status": "applied"},
        ] if version == 1 else []})
        receipt_path = root / "cut" / "receipt.json"
        cut_brief = root / "cut" / "brief.json"
        shutil.copyfile(root / "plans" / "brief.json", cut_brief)
        data = json.loads(receipt_path.read_text())
        data["outputs"] = [
            item for item in data["outputs"] if item["path"] != "cut/brief.json"
        ] + [{"path": "cut/brief.json", "sha256": receipt.sha256_file(cut_brief)}]
        data["inputs"]["words:t1"] = receipt.sha256_file(words_path)
        data["plan"]["pieces"][1].update(
            segment_id="s1" if version == 1 else "s2",
            src_t0="3" if version == 1 else "4", src_t1="5" if version == 1 else "6",
        )
        _json(receipt_path, data)
        save_version(root)

    monkeypatch.setattr(
        server_module,
        "_QuietThreadingHTTPServer",
        lambda *_args: SimpleNamespace(server_port=0, server_close=lambda: None),
    )
    store = ReviewStore(tmp_path / "data")
    video = version_video([str(root)], store, lambda _: [])
    return ReviewServer(
        video.media, video.sha256, None, store, token="test-token",
        series=video.series, send_runner=lambda work: work(),
    )


def test_review_brief_tracks_revisions_and_strips_transcript(
    feedback_project: Path, tmp_path: Path, monkeypatch,
) -> None:
    server = _build_brief_server(feedback_project, tmp_path, monkeypatch)

    code, _, body = _in_process_request(server, "GET", "/api/review?version=2")
    assert code == 200
    brief_v2 = json.loads(body)["brief"]
    assert brief_v2["revision"] == 2
    assert brief_v2["approved"] is False
    assert brief_v2["made_under"] == 2
    assert brief_v2["point"] == "Show why short feedback loops beat big rewrites"
    assert brief_v2["audience"] == "Solo creators shipping weekly videos"
    assert brief_v2["hook"] == "Cut the intro before you touch the script"
    assert brief_v2["ask"] == "Try one 60-second rough cut today"
    assert brief_v2["platforms"] == ["YouTube Shorts", "Instagram Reels"]
    assert brief_v2["length_s"] == 90
    assert brief_v2["must_say"] == ["Keep the first take", "Review on your phone"]
    assert "transcript" not in brief_v2
    assert "schema" not in brief_v2
    expected_v2 = version_brief_checks(load_version(feedback_project, "v2"))
    assert expected_v2 is not None and expected_v2["ran"] is True
    assert brief_v2["checks"] == {
        "revision": 2,
        "met": expected_v2["met"],
        "total": expected_v2["total"],
        "missing": expected_v2["missing"],
    }
    assert brief_v2["checks"]["total"] > 0

    code, _, body = _in_process_request(server, "GET", "/api/review?version=1")
    assert code == 200
    brief_v1 = json.loads(body)["brief"]
    assert brief_v1["revision"] == 2
    assert brief_v1["made_under"] == 1
    assert brief_v1["approved"] is False
    expected_v1 = version_brief_checks(load_version(feedback_project, "v1"))
    assert expected_v1 is not None and expected_v1["ran"] is True
    assert brief_v1["checks"] == {
        "revision": 1,
        "met": expected_v1["met"],
        "total": expected_v1["total"],
        "missing": expected_v1["missing"],
    }

    # A corrupted brief-checks snapshot degrades checks to null without hiding the brief.
    (feedback_project / "versions" / "v2" / "brief-checks.json").write_text(
        "{corrupt", encoding="utf-8",
    )
    code, _, body = _in_process_request(server, "GET", "/api/review?version=2")
    assert code == 200
    corrupt_v2 = json.loads(body)["brief"]
    assert corrupt_v2["made_under"] == 2
    assert corrupt_v2["checks"] is None


def test_review_brief_missing_invalid_and_pre_brief_version(
    removed_server: ReviewServer,
) -> None:
    server = removed_server

    code, _, body = _in_process_request(server, "GET", "/api/review?version=2")
    assert code == 200
    assert json.loads(body)["brief"] is None

    target = server.series.project_dir / "plans" / "brief.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{not valid json", encoding="utf-8")
    code, _, body = _in_process_request(server, "GET", "/api/review?version=2")
    assert code == 200
    assert json.loads(body)["brief"] is None

    target.unlink()
    update_brief(server.series.project_dir, {"point": "Added after v2"})
    code, _, body = _in_process_request(server, "GET", "/api/review?version=2")
    assert code == 200
    brief = json.loads(body)["brief"]
    assert brief["revision"] == 1
    assert brief["made_under"] is None
    assert brief["checks"] is None


def test_review_brief_checks_null_when_checks_did_not_run(
    feedback_project: Path, tmp_path: Path, monkeypatch,
) -> None:
    root = feedback_project
    update_brief(root, {"point": "Point only without checkable targets"})
    cut_brief = root / "cut" / "brief.json"
    shutil.copyfile(root / "plans" / "brief.json", cut_brief)
    receipt_path = root / "cut" / "receipt.json"
    data = json.loads(receipt_path.read_text())
    data["outputs"] = [
        item for item in data["outputs"] if item["path"] != "cut/brief.json"
    ] + [{"path": "cut/brief.json", "sha256": receipt.sha256_file(cut_brief)}]
    _json(receipt_path, data)
    save_version(root)

    saved_checks = version_brief_checks(load_version(root, "v1"))
    assert saved_checks is not None and saved_checks["ran"] is False

    monkeypatch.setattr(
        server_module,
        "_QuietThreadingHTTPServer",
        lambda *_args: SimpleNamespace(server_port=0, server_close=lambda: None),
    )
    store = ReviewStore(tmp_path / "data")
    video = version_video([str(root)], store, lambda _: [])
    server = ReviewServer(
        video.media, video.sha256, None, store, token="test-token",
        series=video.series, send_runner=lambda work: work(),
    )

    code, _, body = _in_process_request(server, "GET", "/api/review?version=1")
    assert code == 200
    brief = json.loads(body)["brief"]
    assert brief["made_under"] == 1
    assert brief["checks"] is None
