"""Deterministic plain-words change summaries between saved versions."""

from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path

import pytest
from test_feedback_batch import NOW, _cut, _json
from test_feedback_batch import feedback_project as feedback_project  # noqa: F401

from yap_studio.cli import main
from yap_studio.errors import InputError, ValidationError
from yap_studio.feedback.batch import load_batch, set_disposition
from yap_studio.feedback.changes import (
    changes_report,
    diff_versions,
    series_changes,
    version_changes,
)
from yap_studio.feedback.replies import write_reply
from yap_studio.feedback.versions import VersionManifest, load_version, save_version
from yap_studio.project.model import CutWord, CutWords
from yap_studio.receipt import sha256_file
from yap_studio.review.store import ReviewStore

EXPECTED_KEYS = {"kind", "text", "words", "element", "section"}
_UNSET = object()


def _write_snapshot(folder: Path, filename: str, data: object) -> dict:
    path = folder / filename
    _json(path, data)
    return {"file": filename, "sha256": sha256_file(path)}


def _synthetic_manifest(
    tmp_path: Path,
    version_id: str,
    *,
    words: tuple[CutWord, ...] = (),
    removals: list[dict] | None = None,
    timeline: dict[str, list[dict]] | None = None,
    style: dict | str | None = None,
    taste: dict | None = None,
    end_hold_s: float | None = 0.0,
    source: str = "cut/cut.mp4",
    fps: str = "30/1",
    duration_s: float = 10.0,
    caption_phrases: dict | None = None,
    text_hook: object = _UNSET,
    music: object = _UNSET,
    grade: object = _UNSET,
) -> VersionManifest:
    folder = tmp_path / "versions" / version_id
    folder.mkdir(parents=True, exist_ok=True)
    snapshots: dict = {
        "edit": _write_snapshot(folder, "edit.json", {
            "schema": "yap-studio/edit@1",
            "words_sha256": {},
            "segments": [],
            "end_hold_s": end_hold_s,
        }),
        "removals": None,
        "spans": _write_snapshot(folder, "spans.json", {"fps": fps, "segments": []}),
        "cut_words": _write_snapshot(folder, "cut-words.json",
                                     CutWords("output", {}, words).to_dict()),
        "cut_pieces": _write_snapshot(folder, "cut-pieces.json", {
            "schema": "yap-studio/version-pieces@1",
            "fps": fps,
            "total_frames": max(1, round(duration_s * 30)),
            "pieces": [],
        }),
        "timeline": None,
        "layers": None,
        "style": None,
        "taste": taste,
    }
    if removals is not None:
        snapshots["removals"] = _write_snapshot(folder, "removals.json", {
            "schema": "yap-studio/removals@1",
            "removals": removals,
        })
    if timeline is not None:
        lanes = {}
        for lane, elements in timeline.items():
            lanes[lane] = _write_snapshot(folder, f"timeline/{lane}.json", {
                "schema": "yap-studio/timeline@1",
                "elements": elements,
            })
        snapshots["timeline"] = {"lanes": lanes}
    if isinstance(style, str):
        snapshots["style"] = {"ref": style, "file": None, "sha256": None}
    elif isinstance(style, dict):
        snapshots["style"] = {
            "ref": "styles/local.json",
            **_write_snapshot(folder, "style.json", style),
        }
    if caption_phrases is not None:
        snapshots["caption_layout"] = _write_snapshot(folder, "caption_layout.json", {
            "media_sha256": "0" * 64,
            "caption_phrases": caption_phrases,
        })
    if text_hook is not _UNSET:
        snapshots["text_hook"] = text_hook
    if music is not _UNSET:
        snapshots["music"] = music
    if grade is not _UNSET:
        snapshots["grade"] = grade
    media = {
        "file": "media.mp4",
        "source": source,
        "sha256": "0" * 64,
        "fps": fps,
        "frame_count": max(1, round(duration_s * 30)),
        "duration_s": duration_s,
    }
    parent = None if version_id == "v1" else f"v{int(version_id[1:]) - 1}"
    return VersionManifest(
        folder, "sample-video", version_id, parent,
        "2026-10-05T12:00:00Z", None, media, None, snapshots,
    )


def test_phrase_correction_requires_the_right_occurrence_and_applied_note(tmp_path: Path) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from yap_studio.feedback.changes import _candidate_notes, _changes_between, _link_changes

    first = _synthetic_manifest(tmp_path, "v1")
    second = _synthetic_manifest(tmp_path, "v2")
    old = [{"text": "Sun", "source_ids": ["a"], "start_s": 1, "end_s": 1.4},
           {"text": "Day.", "source_ids": ["b"], "start_s": 1.4, "end_s": 2}]
    new = [{"text": "Sunday.", "source_ids": ["a", "b"], "start_s": 0.5, "end_s": 1.5}]
    later = {"text": "Sun", "source_ids": ["c"], "start_s": 4, "end_s": 5}

    def layout(version, words):
        version.snapshots["caption_layout"] = _write_snapshot(
            version.path, "caption_layout.json",
            {"captions": [{"words": words}], "caption_phrases": {version.id: []}},
        )

    layout(first, [*old, later])
    layout(second, [*new, later])
    cached = [{"kind": "captions", "text": "Caption lines regrouped"}]
    second = replace(second, changes=cached)
    changes = _changes_between(first, second)
    assert changes == diff_versions(first, second)
    assert len(changes) == 1 and changes[0]["text"] == "Sun Day → Sunday"
    assert changes[0]["words"] == [["a", None], ["b", None]]
    assert second.changes == cached
    request = {"type": "spelling", "from": "Sun Day.", "to": "Sunday."}
    item = {"comment": {"version": "v1", "id": "c1", "kind": "fix", "target": "caption"},
            "request": request, "disposition": "applied",
            "operations": [{"op": "word_fix", "from": "Sun Day.", "to": "Sunday."}],
            "location": {"words": [{"id": "a"}], "start_s": 1.2, "end_s": 1.3}}
    batch = {"id": "b1", "resulting_version": "v2", "base_version": "v1", "items": [item]}

    def cut_words(version):
        start = 1 if version.id == "v1" else 0.5
        return CutWords("output", {}, (CutWord("a", "s1", "Sun", start, start + 0.4),
                                       CutWord("c", "s2", "Sun", 4, 5)))

    def linked():
        notes = _candidate_notes(first, second, (first, second), [batch], None, None, cut_words)
        return _link_changes(changes, notes)[0]

    assert linked()["notes"][0]["id"] == "c1" and linked()["time_s"] == 0.75
    batch["items"].append({**item, "comment": {**item["comment"], "id": "c2"}})
    assert not linked()["notes"]
    batch["items"].pop()
    for key, value in [("disposition", "declined"), ("operations", []),
                       ("request", {**request, "to": "Monday"}),
                       ("location", {**item["location"], "words": [{"id": "c"}]}),
                       ("location", {**item["location"], "start_s": 4, "end_s": 5})]:
        batch["items"] = [{**item, key: value}]
        assert not linked()["notes"]
    single = {"type": "caption_fix", "word": "a", "from": "Sun.", "to": "Son."}
    layout(second, [{**old[0], "text": "Son.", "start_s": 0.5}, old[1], later])
    changes = diff_versions(first, second)
    saved = SimpleNamespace(id="c1", text="Fix this", start_s=1, request=single)
    store = SimpleNamespace(comments=lambda _: [saved])
    notes = _candidate_notes(first, second, (first, second), [], None, store, cut_words)
    assert _link_changes(changes, notes)[0]["notes"] == [
        {"version": "v1", "id": "c1", "text": "Fix this"},
    ]
    direct = {"comment": {**item["comment"], "start_s": 1.0}, "request": single,
              "disposition": "open"}
    batch["items"] = [direct]
    assert linked()["notes"][0]["id"] == "c1" and linked()["time_s"] == 0.5
    batch["items"] = [{**direct, "request": {**single, "word": "c"}}]
    assert not linked()["notes"]
    batch["items"] = [{**direct, "comment": {**direct["comment"], "start_s": 4}}]
    assert not linked()["notes"]
    layout(second, [*old, later])
    assert diff_versions(first, second)[0]["kind"] == "captions"
    layout(first, [*old, *old])
    layout(second, [*new, *old])
    assert diff_versions(first, second)[0]["kind"] == "captions"


def test_saved_versions_record_changes_and_validate_manifest(
    feedback_project: Path,  # noqa: F811
) -> None:
    root = feedback_project
    project_data = json.loads((root / "project.json").read_text())
    project_data["style"] = "styles/local.json"
    _json(root / "project.json", project_data)
    _json(root / "styles" / "local.json", {
        "schema_version": 1,
        "captions": {"size_px": 64, "font": "Geist"},
    })
    _json(root / "edit.json", {
        "schema": "yap-studio/edit@1",
        "words_sha256": {},
        "segments": [
            {"id": "s1", "take": "t1", "from": {"time": 0}, "to": {"time": 1}},
            {"id": "s2", "take": "t1", "from": {"time": 1}, "to": {"time": 3}},
            {"id": "s3", "take": "t1", "from": {"time": 3}, "to": {"time": 4}},
        ],
        "end_hold_s": 0,
    })
    v1_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "Skip", 0.1, 0.2),
        CutWord("t1:1", "s1", "this", 0.2, 0.3),
        CutWord("t1:2", "s1", "old", 0.3, 0.4),
        CutWord("t1:3", "s1", "intro", 0.4, 0.5),
        CutWord("t1:4", "s2", "Main", 0.6, 0.8),
        CutWord("t1:5", "s2", "um", 0.9, 1.0),
        CutWord("t1:6", "s2", "story", 1.1, 1.3),
        CutWord("t1:7", "s2", "stays", 1.4, 1.6),
        CutWord("t1:8", "s2", "right", 1.7, 1.9),
        CutWord("t1:9", "s2", "here", 2.0, 2.2),
        CutWord("t1:10", "s3", "Big", 2.4, 2.6),
        CutWord("t1:11", "s3", "hook", 2.7, 2.9),
    ))
    _cut(root, words=v1_words, label="v1 render", segments=("s1", "s2"))
    v1 = save_version(root, now=lambda: NOW)

    assert v1.changes is None
    v1_doc = json.loads((v1.path / "manifest.json").read_text())
    assert "changes" not in v1_doc

    _json(root / "styles" / "local.json", {
        "schema_version": 1,
        "captions": {"size_px": 72, "font": "Geist"},
    })
    _json(root / "removals.json", {
        "schema": "yap-studio/removals@1",
        "removals": [{
            "id": "r1",
            "take": "t1",
            "start": 0.9,
            "end": 1.0,
            "kind": "filler",
            "words": ["t1:5"],
            "status": "applied",
        }],
    })
    v2_words = CutWords("output", {}, (
        CutWord("t1:10", "s3", "Big", 0.1, 0.3),
        CutWord("t1:11", "s3", "hook", 0.4, 0.6),
        CutWord("t1:4", "s2", "Main", 0.8, 1.0),
        CutWord("t1:6", "s2", "story", 1.1, 1.3),
        CutWord("t1:7", "s2", "stays", 1.4, 1.6),
        CutWord("t1:8", "s2", "right", 1.7, 1.9),
        CutWord("t1:9", "s2", "here", 2.0, 2.2),
    ))
    _cut(root, words=v2_words, label="v2 render", segments=("s3", "s2"))
    v2 = save_version(root, now=lambda: NOW + timedelta(minutes=5))

    computed = diff_versions(v1, v2)
    v2_doc = json.loads((v2.path / "manifest.json").read_text())
    assert v2.changes == computed == v2_doc["changes"]
    assert [item["kind"] for item in computed] == ["cut", "moved", "filler", "style"]
    for item in computed:
        assert set(item) == EXPECTED_KEYS
        assert not re.search(r"\bt\d+:", item["text"])
        assert not re.search(r"\bs[123]\b", item["text"])

    cut, moved, filler, style = computed
    assert cut["text"] == 'Cut "Skip this old intro"'
    assert cut["words"] == [["t1:0", "s1"], ["t1:1", "s1"], ["t1:2", "s1"], ["t1:3", "s1"]]
    assert moved["text"] == 'Moved "Big hook" to the start'
    assert moved["words"] == [["t1:10", "s3"], ["t1:11", "s3"]]
    assert filler["text"] == 'Removed 1 filler: "um"'
    assert filler["words"] == [["t1:5", "s2"]]
    assert style["text"] == "Captions larger (64 → 72 px)"
    assert style["section"] == "captions"
    assert style["words"] == []

    # Old manifests written without "changes" still load with changes is None.
    legacy = dict(v2_doc)
    del legacy["changes"]
    _json(v2.path / "manifest.json", legacy)
    assert load_version(root, "v2").changes is None

    # Invalid "changes" shapes are refused with InputError.
    bad_values = (
        "not-a-list", None, [{}], [{"kind": "cut", "text": 5}], [{"kind": "", "text": "x"}],
    )
    for bad in bad_values:
        invalid = {**legacy, "changes": bad}
        _json(v2.path / "manifest.json", invalid)
        with pytest.raises(InputError):
            load_version(root, "v2")


def test_element_changes_and_length_text(tmp_path: Path) -> None:
    old_elements = {
        "agent": [
            {
                "id": "card1",
                "kind": "graphic",
                "start": {"word": "t1:0", "segment": "s1"},
                "template": "stat_card",
                "slots": {"number": "10"},
            },
            {
                "id": "title1",
                "kind": "title",
                "start": {"word": "t1:1", "segment": "s1"},
                "hold_s": 2.0,
                "lines": ["Old", "headline"],
            },
            {
                "id": "title2",
                "kind": "title",
                "start": {"time": 1.0},
                "hold_s": 2.0,
                "lines": ["Keep", "text"],
                "accent": "#FFFFFF",
            },
            {
                "id": "zoom1",
                "kind": "zoom",
                "start": {"word": "t1:2"},
                "hold_s": 1.5,
                "move": "punch",
            },
        ],
    }
    new_elements = {
        "agent": [
            {
                "id": "title1",
                "kind": "title",
                "start": {"word": "t1:1", "segment": "s1"},
                "hold_s": 2.0,
                "lines": ["New", "headline"],
            },
            {
                "id": "title2",
                "kind": "title",
                "start": {"time": 1.0},
                "hold_s": 2.0,
                "lines": ["Keep", "text"],
                "accent": "#F2B65A",
            },
            {
                "id": "zoom1",
                "kind": "zoom",
                "start": {"word": "t1:2"},
                "hold_s": 2.5,
                "move": "punch",
            },
            {
                "id": "title3",
                "kind": "title",
                "start": {"word": "t1:3", "segment": "s2"},
                "lines": ["Big news"],
            },
        ],
        "broll": [
            {
                "id": "clip1",
                "kind": "insert",
                "start": {"word": "t1:4", "segment": "s2"},
                "hold_s": 2.0,
                "media": {"path": "assets/city_night.mp4", "sha256": "a" * 64},
            },
        ],
    }
    v1 = _synthetic_manifest(tmp_path, "v1", timeline=old_elements, duration_s=62.0)
    v2 = _synthetic_manifest(tmp_path, "v2", timeline=new_elements, duration_s=58.0)

    changes = diff_versions(v1, v2)
    assert [(item["kind"], item["element"], item["text"], item["words"]) for item in changes] == [
        (
            "element", "agent/title1",
            'Changed title "Old headline" to "New headline"', [["t1:1", "s1"]],
        ),
        ("element", "agent/title2", 'Restyled title "Keep text"', []),
        ("element", "agent/zoom1", "Retimed zoom", [["t1:2", None]]),
        ("element", "agent/title3", 'Added title "Big news"', [["t1:3", "s2"]]),
        ("element", "agent/card1", 'Removed card "stat_card"', [["t1:0", "s1"]]),
        ("element", "broll/clip1", 'Added B-roll clip "city_night.mp4"', [["t1:4", "s2"]]),
        ("length", None, "4.0 s shorter (62.0 s → 58.0 s)", []),
    ]

    # Longer duration and sub-half-frame tolerance.
    v3 = _synthetic_manifest(tmp_path, "v3", timeline=new_elements, duration_s=62.5)
    assert diff_versions(v2, v3) == [{
        "kind": "length",
        "text": "4.5 s longer (58.0 s → 62.5 s)",
        "words": [],
        "element": None,
        "section": None,
    }]
    v4 = _synthetic_manifest(tmp_path, "v4", timeline=new_elements, duration_s=62.51)
    assert diff_versions(v3, v4) == []

    # Missing parent timeline counts every new element as added.
    v_empty = _synthetic_manifest(tmp_path, "v5", timeline=None, duration_s=58.0)
    added = diff_versions(v_empty, v2)
    assert [item["text"] for item in added] == [
        'Added title "New headline"',
        'Added title "Keep text"',
        "Added zoom",
        'Added title "Big news"',
        'Added B-roll clip "city_night.mp4"',
    ]


def test_duplicate_word_ids_added_neighbours_restored_pauses_and_meta_kinds(
    tmp_path: Path,
) -> None:
    # t1:0 occurs in both s1 and s2; only the s1 occurrence is cut.
    old_words = (
        CutWord("t1:0", "s1", "Start", 0.1, 0.2),
        CutWord("t1:1", "s1", "kept", 0.3, 0.4),
        CutWord("t1:0", "s2", "Start", 0.5, 0.6),
        CutWord("t1:2", "s2", "end", 0.7, 0.8),
    )
    new_words = (
        CutWord("t1:1", "s1", "kept", 0.1, 0.2),
        CutWord("t1:3", "s1", "brand", 0.3, 0.4),
        CutWord("t1:4", "s1", "new", 0.4, 0.5),
        CutWord("t1:5", "s1", "line", 0.5, 0.6),
        CutWord("t1:6", "s1", "with", 0.6, 0.7),
        CutWord("t1:7", "s1", "more", 0.7, 0.8),
        CutWord("t1:8", "s1", "than", 0.8, 0.9),
        CutWord("t1:9", "s1", "six", 0.9, 1.0),
        CutWord("t1:0", "s2", "Start", 1.1, 1.2),
        CutWord("t1:10", "s2", "um", 1.3, 1.4),
        CutWord("t1:11", "s2", "uh", 1.4, 1.5),
        CutWord("t1:2", "s2", "end", 1.6, 1.7),
    )
    v1 = _synthetic_manifest(
        tmp_path, "v1",
        words=old_words,
        removals=[
            {"id": "r1", "take": "t1", "start": 1.3, "end": 1.5, "kind": "filler",
             "words": ["t1:10", "t1:11"], "status": "applied"},
            {"id": "p1", "take": "t1", "start": 0.2, "end": 0.3, "kind": "silence",
             "status": "applied"},
        ],
        style="preset:hi_fi",
        taste={"revision": 1, "sha256": "a" * 64, "applied": ["r-000000000001"]},
        end_hold_s=0.5,
        source="cut/cut.mp4",
    )
    v2 = _synthetic_manifest(
        tmp_path, "v2",
        words=new_words,
        removals=[
            {"id": "p2", "take": "t1", "start": 0.4, "end": 0.5, "kind": "silence",
             "status": "applied"},
            {"id": "p3", "take": "t1", "start": 0.6, "end": 0.7, "kind": "silence",
             "status": "applied"},
        ],
        style="preset:cobalt",
        taste={"revision": 2, "sha256": "b" * 64,
               "applied": ["r-000000000002", "r-000000000003"]},
        end_hold_s=1.0,
        source="final/sample-video.mp4",
    )

    changes = diff_versions(v1, v2)
    assert [(item["kind"], item["text"]) for item in changes] == [
        ("cut", 'Cut "Start"'),
        ("added", 'Added "brand new line with more than…"'),
        ("restored", 'Put back 2 fillers: "um", "uh"'),
        ("pauses", "Tightened 2 pauses"),
        ("pauses", "Put back 1 pause"),
        ("style", 'Style "hi_fi" → "cobalt"'),
        ("taste", "Taste rules: 2 added, 1 dropped"),
        ("end_hold", "End hold 0.5 s → 1.0 s"),
        ("render", "First full video with captions and graphics"),
    ]
    assert changes[0]["words"] == [["t1:0", "s1"]]
    # Added run includes the immediate neighbour on each side in v2.
    assert changes[1]["words"][0] == ["t1:1", "s1"]
    assert changes[1]["words"][-1] == ["t1:0", "s2"]
    assert len(changes[1]["words"]) == 9


def test_style_multi_key_and_caption_regrouping_and_corrupt_parent_fallback(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    v1 = _synthetic_manifest(
        tmp_path, "v1",
        style={"captions": {
            "font": "Geist", "size_px": 64, "top_px": 1500,
            "position": "bottom", "entrance": "rise",
        }},
        caption_phrases={"p1": ["Hello", "world"]},
    )
    v2 = _synthetic_manifest(
        tmp_path, "v2",
        style={"captions": {
            "font": "Inter", "size_px": 72, "top_px": 1400,
            "position": "top", "entrance": "rise",
        }},
        caption_phrases={"p1": ["Hello"], "p2": ["world"]},
    )
    changes = diff_versions(v1, v2)
    assert changes == [
        {
            "kind": "style",
            "text": "Captions: font Geist → Inter, position bottom → top, size 64 → 72 px, +1 more",
            "words": [],
            "element": None,
            "section": "captions",
        },
        {
            "kind": "captions",
            "text": "Caption lines regrouped",
            "words": [],
            "element": None,
            "section": None,
        },
    ]

    # When diffing fails during save_version (e.g. corrupt parent snapshot), changes is None.
    root = feedback_project
    first = save_version(root, now=lambda: NOW)
    (first.path / "cut-words.json").write_text("{}\n", encoding="utf-8")
    _cut(root, label="second render")
    second = save_version(root, now=lambda: NOW + timedelta(minutes=1))
    assert second.changes is None
    assert "changes" not in json.loads((second.path / "manifest.json").read_text())
    with pytest.raises(InputError, match="snapshot changed"):
        diff_versions(first, second)


def test_moved_earlier_later_filler_ellipsis_and_style_ref_variants(tmp_path: Path) -> None:
    words = tuple(
        CutWord(f"t1:{i}", "s1", word, i * 0.2, i * 0.2 + 0.1)
        for i, word in enumerate((
            "One", "two", "three", "four", "five", "six", "seven", "eight",
            "um", "uh", "like", "so", "actually", "the", "wait",
        ))
    )
    # Move "seven eight" earlier (after "One two") and "three" later (after "six").
    reordered = (
        words[0], words[1], words[6], words[7], words[3], words[4], words[5], words[2],
    )
    v1 = _synthetic_manifest(
        tmp_path, "v1", words=words, style="preset:hi_fi",
        timeline={"agent": [
            {"id": "ch1", "kind": "chapter", "start": {"time": 0.0}, "title": "Part 1"},
        ]},
    )
    v2 = _synthetic_manifest(
        tmp_path, "v2", words=reordered,
        removals=[
            {"id": "f1", "take": "t1", "start": 1.6, "end": 2.6, "kind": "filler",
             "words": ["t1:8", "t1:9", "t1:10", "t1:11", "t1:12"], "status": "applied"},
            {"id": "s1", "take": "t1", "start": 2.6, "end": 2.8, "kind": "stutter",
             "words": ["t1:13"], "status": "applied"},
            {"id": "r1", "take": "t1", "start": 2.8, "end": 3.0, "kind": "restart",
             "words": ["t1:14"], "status": "applied"},
        ],
        style={"captions": {"size_px": 56}},
        timeline={"agent": [
            {"id": "ch1", "kind": "chapter", "start": {"time": 0.0}, "title": "Intro"},
            {"id": "fx1", "kind": "sound", "start": {"time": 0.5}, "sound": "whoosh"},
            {"id": "ov1", "kind": "overlay", "start": {"time": 0.8},
             "media": {"file": "media/chart.png"}},
            {"id": "ml1", "kind": "music_level", "start": {"time": 1.0}, "level": 0.2},
            {"id": "lt1", "kind": "lower_third", "start": {"time": 1.2}},
        ]},
    )
    changes = diff_versions(v1, v2)
    assert [(item["kind"], item["text"]) for item in changes] == [
        ("moved", 'Moved "seven eight" earlier'),
        ("moved", 'Moved "three" later'),
        ("filler", 'Removed 5 fillers: "um", "uh", "like", "so", …'),
        ("filler", 'Removed 1 stutter: "the"'),
        ("filler", 'Removed 1 restart: "wait"'),
        ("element", 'Changed chapter "Part 1" to "Intro"'),
        ("element", 'Added sound "whoosh"'),
        ("element", 'Added overlay "chart.png"'),
        ("element", "Added music level"),
        ("element", "Added lower third"),
        ("style", 'Style "hi_fi" → "local.json"'),
    ]

    v3 = _synthetic_manifest(tmp_path, "v3", words=reordered, style={"captions": {"size_px": 48}})
    assert diff_versions(v2, v3)[-1] == {
        "kind": "style",
        "text": "Captions smaller (56 → 48 px)",
        "words": [],
        "element": None,
        "section": "captions",
    }


def test_real_round_links_cut_leaves_unrelated_unlinked_and_cli_formats_output(
    feedback_project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from test_feedback_locate import WORDS
    from test_feedback_replies import COMMENTS, REMOVED, _round

    root = feedback_project
    # Add an unrelated timeline element in v2 so we have both a linked change and an unlinked one.
    store, _, second = _round(
        root, tmp_path / "data", comments=COMMENTS, own_words=WORDS, next_words=REMOVED,
    )
    # Create v3 with an added element and a cut of the remaining word in s2, plus a v1->v2 check
    # where v2 also has an unrelated change (re-save with style change on a fresh project below).
    report = version_changes(root, store=store)
    assert report["project"] == "sample-video"
    assert report["from"] == "v1"
    assert report["to"] == "v2"
    assert len(report["changes"]) == 1
    assert report["changes"][0]["kind"] == "cut"
    assert report["changes"][0]["text"] == 'Cut "Start really"'
    assert report["changes"][0]["notes"] == [{
        "version": "v1",
        "id": "c1",
        "text": "Remove the repeated opening",
    }]

    # Writing a "changed" reply must not duplicate the note.
    write_reply(root, store, "b1", "v1", "c1", "changed", "Cut the opening", version_id="v2")
    after_reply = version_changes(root, store=store)
    assert after_reply["changes"][0]["notes"] == report["changes"][0]["notes"]

    # Stripping "changes" from v2's manifest still computes and links on read.
    manifest_path = second.path / "manifest.json"
    legacy = json.loads(manifest_path.read_text(encoding="utf-8"))
    del legacy["changes"]
    _json(manifest_path, legacy)
    assert load_version(root, "v2").changes is None
    assert version_changes(root, store=store) == after_reply

    # Add v3 with an unrelated title element so v1 -> v3 has both linked and unlinked changes.
    _json(root / "timeline" / "agent.json", {
        "schema": "yap-studio/timeline@1",
        "elements": [{
            "id": "title1",
            "kind": "title",
            "start": {"time": 1.0},
            "lines": ["Hello"],
        }],
    })
    _cut(root, words=REMOVED, label="v3 render")
    save_version(root, now=lambda: NOW + timedelta(minutes=10))

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(store.root))

    # Zero version arguments: newest (v3) vs its parent (v2) -> unrelated title only.
    assert main(["versions", "changes", str(root)]) == 0
    assert capsys.readouterr().out == (
        "v3 (from v2): 1 change\n"
        '- Added title "Hello"\n'
        "  no note\n"
    )

    # One version argument: v2 vs its parent (v1).
    assert main(["versions", "changes", str(root), "v2"]) == 0
    assert capsys.readouterr().out == (
        "v2 (from v1): 1 change\n"
        '- Cut "Start really"\n'
        '  answers v1:c1 "Remove the repeated opening"\n'
    )

    # Two version arguments: v1 -> v3 has both linked cut and unlinked title.
    assert main(["versions", "changes", str(root), "v1", "v3"]) == 0
    assert capsys.readouterr().out == (
        "v3 (from v1): 2 changes\n"
        '- Cut "Start really"\n'
        '  answers v1:c1 "Remove the repeated opening"\n'
        '- Added title "Hello"\n'
        "  no note\n"
    )

    # JSON output matches changes_report.
    assert main(["versions", "changes", str(root), "v1", "v3", "--json"]) == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json == changes_report(str(root), from_version="v1", to_version="v3")
    assert cli_json["from"] == "v1" and cli_json["to"] == "v3"
    assert [len(item["notes"]) for item in cli_json["changes"]] == [1, 0]

    # v1 with no parent returns empty changes and from=None.
    v1_report = version_changes(root, to_version="v1", store=store)
    assert v1_report == {"project": "sample-video", "from": None, "to": "v1", "changes": []}
    assert main(["versions", "changes", str(root), "v1"]) == 0
    assert capsys.readouterr().out == "v1: 0 changes\n"

    # More than two versions and non-increasing version pairs are refused with exit 2.
    assert main(["versions", "changes", str(root), "v1", "v2", "v3"]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["versions", "changes", str(root), "v3", "v1"]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["versions", "changes", str(root), "v2", "v2"]) == 2
    assert "error:" in capsys.readouterr().err

    with pytest.raises(ValidationError, match="older than"):
        version_changes(root, to_version="v1", from_version="v2")
    with pytest.raises(ValidationError, match="positive integer"):
        version_changes(root, to_version="bad")


def test_series_changes_one_pass_and_corrupt_version_isolation(
    feedback_project: Path, tmp_path: Path,
) -> None:
    from test_feedback_locate import WORDS
    from test_feedback_replies import COMMENTS, REMOVED, _round

    root = feedback_project
    store, first, second = _round(
        root, tmp_path / "data", comments=COMMENTS, own_words=WORDS, next_words=REMOVED,
    )
    _json(root / "timeline" / "agent.json", {
        "schema": "yap-studio/timeline@1",
        "elements": [{"id": "t1", "kind": "title", "start": {"time": 1.0}, "lines": ["Hi"]}],
    })
    _cut(root, words=REMOVED, label="v3 render")
    save_version(root, now=lambda: NOW + timedelta(minutes=10))

    all_changes = series_changes(root, store=store)
    assert list(all_changes) == ["v1", "v2", "v3"]
    assert all_changes["v1"] == []
    assert all_changes["v2"][0]["notes"][0]["id"] == "c1"
    assert all_changes["v3"][0]["text"] == 'Added title "Hi"'
    assert all_changes["v3"][0]["notes"] == []

    # Remove stored changes on v2 and corrupt v1's cut-words snapshot so only v2 fails.
    v2_doc = json.loads((second.path / "manifest.json").read_text(encoding="utf-8"))
    del v2_doc["changes"]
    _json(second.path / "manifest.json", v2_doc)
    (first.path / "cut-words.json").write_text("{}\n", encoding="utf-8")

    partial = series_changes(root, store=store)
    assert partial["v1"] == []
    assert partial["v2"] is None
    assert partial["v3"] is not None and partial["v3"][0]["text"] == 'Added title "Hi"'


def test_linking_rules_for_operations_layers_style_whole_video_silence_and_replies(
    feedback_project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from test_feedback_replies import _round

    root = feedback_project
    project_data = json.loads((root / "project.json").read_text(encoding="utf-8"))
    project_data["style"] = "styles/local.json"
    _json(root / "project.json", project_data)
    _json(root / "styles" / "local.json", {
        "schema_version": 1,
        "captions": {"size_px": 64},
        "grade": {"contrast": 1.0},
    })
    _json(root / "timeline" / "agent.json", {
        "schema": "yap-studio/timeline@1",
        "elements": [
            {"id": "card1", "kind": "graphic", "start": {"time": 1.0}, "template": "stat_card"},
            {"id": "zoom1", "kind": "zoom", "start": {"word": "t1:4"}, "hold_s": 1.0},
        ],
    })
    v1_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "Alpha", 0.1, 0.3),
        CutWord("t1:1", "s1", "beta", 0.4, 0.6),
        CutWord("t1:2", "s2", "Gamma", 1.2, 1.4),
        CutWord("t1:3", "s2", "delta", 1.5, 1.7),
        CutWord("t1:4", "s2", "epsilon", 2.0, 2.2),
        CutWord("t1:5", "s3", "Zeta", 2.6, 2.8),
    ))
    v1_layers = root / "v1-layers.json"
    _json(v1_layers, {
        "schema": "yap-studio/layer-windows@1",
        "time_base": "output",
        "layers": [
            {"id": "card1", "kind": "graphic", "start": 1.6, "end": 1.9, "text": "Stat"},
        ],
    })
    long_note = "A" * 95 + "\nSecond line must be ignored"
    comments = [
        # c1: caption fix WITH a request -> must NOT link to caption style change
        {
            "kind": "fix", "target": "caption", "text": "Fix spelling here",
            "start_frame": 3, "end_frame": 9,
            "request": {"type": "spelling", "from": "Alpha", "to": "Alfa"},
        },
        # c2: caption fix WITHOUT request -> links to style section="captions"
        {
            "kind": "fix", "target": "caption", "text": long_note,
            "start_frame": 3, "end_frame": 9,
        },
        # c3: whole_video -> links to style section="grade" (not captions), NOT pauses/length
        {
            "kind": "fix", "target": "video", "text": "Boost contrast overall",
            "start_frame": 3,
        },
        # c4: element at card1 (overlaps kept word delta, not cut words) -> links to agent/card1
        {
            "kind": "fix", "target": "element", "text": "Drop the stat card",
            "start_frame": 48, "end_frame": 51,
        },
        # c5: silence between beta (0.6s) and Gamma (1.2s) -> before/after words link
        {
            "kind": "fix", "target": "story", "text": "Cut Gamma after pause",
            "start_frame": 24,
        },
        # c6: word t1:4 in s2 -> links to zoom1 whose anchor has null segment
        {
            "kind": "fix", "target": "element", "text": "Retime the zoom on epsilon",
            "start_frame": 60, "end_frame": 66,
        },
        # c7: cut request on t1:5 in s3 -> links via request words
        {
            "kind": "fix", "target": "story", "text": "Cut Zeta",
            "start_frame": 78, "end_frame": 84,
            "request": {
                "type": "cut", "start": 2.6, "end": 2.8,
                "words": [{"id": "t1:5", "segment": "s3", "text": "Zeta"}],
            },
        },
        # c8: whole-segment remove operation added below (location is on kept word delta)
        {
            "kind": "fix", "target": "story", "text": "Drop opening segment",
            "start_frame": 45,
        },
    ]
    v2_words = CutWords("output", {}, (
        CutWord("t1:3", "s2", "delta", 0.2, 0.4),
        CutWord("t1:4", "s2", "epsilon", 0.5, 0.7),
    ))
    store, _, second = _round(
        root, tmp_path / "data",
        comments=comments, own_words=v1_words, next_words=v2_words,
        own_layers=v1_layers, next_layers=v1_layers,
    )
    # Record a whole-segment remove operation on c8 (segment s1) so it adds parent cut words
    # (t1:0, t1:1) and operation segment s1.
    set_disposition(
        root, "b1", "v1", "c8", "applied",
        operations=[{"id": "op-drop-s1", "kind": "remove", "segment": "s1"}],
    )
    # Re-save v2 with style, timeline, pause removal, and length changes by making v3 from v1->v2
    # style/timeline updates directly on a fresh v2 manifest? Instead update v2 inputs and save v3
    # then compare v1 -> v3, OR mutate style/timeline before saving v2. Let's update and save v3!
    _json(root / "styles" / "local.json", {
        "schema_version": 1,
        "captions": {"size_px": 72},
        "grade": {"contrast": 1.2},
    })
    _json(root / "timeline" / "agent.json", {
        "schema": "yap-studio/timeline@1",
        "elements": [
            {"id": "zoom1", "kind": "zoom", "start": {"word": "t1:4"}, "hold_s": 2.0},
        ],
    })
    _json(root / "removals.json", {
        "schema": "yap-studio/removals@1",
        "removals": [{
            "id": "p1", "take": "t1", "start": 0.7, "end": 0.9,
            "kind": "silence", "status": "applied",
        }],
    })
    # Make v3 shorter (90 frames = 3.0 s vs v1's 120 frames = 4.0 s) so a length change is emitted.
    _json(root / "cut" / "cut-words.json", v2_words.to_dict())
    _json(root / "cut" / "spans.json", {"fps": "30/1", "segments": []})
    from test_feedback_versions import _receipt_inputs, _render_media

    _render_media(root / "cut" / "cut.mp4", 90, label="v3 shorter")
    _json(root / "cut" / "receipt.json", {
        "schema": "yap-studio/stage-receipt@1", "status": "verified",
        "inputs": _receipt_inputs(root),
        "outputs": [{"path": name, "sha256": sha256_file(root / name)} for name in (
            "cut/cut.mp4", "cut/spans.json", "cut/cut-words.json",
        ) if (root / name).exists()],
        "plan": {"fps": "30/1", "total_frames": 90, "pieces": [
            {"segment_id": "s2", "take": "t1", "out_f0": 0, "n_frames": 90,
             "src_t0": "0", "src_t1": "3"},
        ]},
    })
    save_version(root, now=lambda: NOW + timedelta(minutes=10))

    # Compare v1 -> v3: b1 has resulting_version=None and base_version="v1" (parent of v2).
    report = version_changes(root, to_version="v3", from_version="v1", store=store)
    by_text = {item["text"]: item for item in report["changes"]}

    # Cut "Alpha beta Gamma" links to c1/c2 (overlap Alpha), c5 (silence before/after beta+Gamma),
    # and c8 (whole-segment remove s1), NOT c3 (whole_video at frame 3) or c4 (element on delta).
    cut_abg = by_text['Cut "Alpha beta Gamma"']
    assert [n["id"] for n in cut_abg["notes"]] == ["c1", "c2", "c5", "c8"]

    # Cut "Zeta" links to c7 via cut request words.
    assert [n["id"] for n in by_text['Cut "Zeta"']["notes"]] == ["c7"]

    # Retimed zoom links to c6 via null-segment anchor ["t1:4", None].
    assert [n["id"] for n in by_text["Retimed zoom"]["notes"]] == ["c6"]

    # Removed card "stat_card" links to c4 via location layer id "card1".
    assert [n["id"] for n in by_text['Removed card "stat_card"']["notes"]] == ["c4"]

    # Captions style links ONLY to c2 (caption target without request), NOT c1 (has request) or c3.
    cap_style = by_text["Captions larger (64 → 72 px)"]
    assert len(cap_style["notes"]) == 1
    assert cap_style["notes"][0]["id"] == "c2"
    assert len(cap_style["notes"][0]["text"]) <= 80
    assert "\n" not in cap_style["notes"][0]["text"]
    assert cap_style["notes"][0]["text"].endswith("…")

    # Grade style links to c3 (whole_video).
    grade_style = by_text["Colour grade: contrast 1.0 → 1.2"]
    assert [n["id"] for n in grade_style["notes"]] == ["c3"]

    # Pauses and length NEVER link, even with a whole_video note.
    assert by_text["Tightened 1 pause"]["notes"] == []
    length_change = next(item for item in report["changes"] if item["kind"] == "length")
    assert length_change["notes"] == []

    # CLI omits "  no note" for length changes, while printing it for pauses.
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(store.root))
    assert main(["versions", "changes", str(root), "v1", "v3"]) == 0
    cli_lines = capsys.readouterr().out.splitlines()
    pause_idx = cli_lines.index("- Tightened 1 pause")
    assert cli_lines[pause_idx + 1] == "  no note"
    length_idx = cli_lines.index(f"- {length_change['text']}")
    assert length_idx == len(cli_lines) - 1

    # Missing series in an empty store is ignored cleanly.
    fresh_store = ReviewStore(tmp_path / "empty-store")
    res = version_changes(root, to_version="v3", from_version="v1", store=fresh_store)
    assert res["to"] == "v3" and res["changes"] == report["changes"]


def test_reply_evidence_links_note_from_earlier_batch_and_ignores_non_changed(
    feedback_project: Path, tmp_path: Path,
) -> None:
    from test_feedback_locate import WORDS
    from test_feedback_replies import COMMENTS, REMOVED, _round

    root = feedback_project
    # v1 -> v2 cuts s1 words, and we reply changed on c1 (sets b1.resulting_version = "v2").
    store, _, _ = _round(
        root, tmp_path / "data", comments=COMMENTS, own_words=WORDS, next_words=REMOVED,
    )
    write_reply(root, store, "b1", "v1", "c1", "changed", "Cut opening", version_id="v2")
    assert load_batch(root, "b1")["resulting_version"] == "v2"

    # Now v3 cuts the s2 words (which c3 on v1 asked to change). Write a "changed" reply in v3
    # pointing back to b1 (whose resulting_version is v2, NOT v3!).
    v3_words = CutWords("output", {}, (WORDS.words[3],))
    _cut(root, words=v3_words, label="v3 render")
    save_version(root, now=lambda: NOW + timedelta(minutes=10))
    write_reply(root, store, "b1", "v1", "c3", "changed", "Cut the s2 Start", version_id="v3")

    # Without store, b1 (resulting_version=v2) is not in (v2, v3], so v2->v3 has no note.
    without_store = version_changes(root, to_version="v3", from_version="v2", store=None)
    assert without_store["changes"][0]["notes"] == []

    # With store, the v3 "changed" reply brings in v1:c3 via reply.evidence["batch"] ("b1")
    # and links its change.before/after words to the v2->v3 cut!
    with_store = version_changes(root, to_version="v3", from_version="v2", store=store)
    assert with_store["changes"][0]["kind"] == "cut"
    assert with_store["changes"][0]["notes"] == [{
        "version": "v1",
        "id": "c3",
        "text": "Change this moment",
    }]


def test_restore_range_prefix_and_render_and_taste_linking(
    feedback_project: Path, tmp_path: Path,
) -> None:
    from test_feedback_replies import _round

    root = feedback_project
    v1_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "One", 0.1, 0.3),
        CutWord("t1:2", "s1", "three", 0.6, 0.8),
    ))
    _json(root / "removals.json", {
        "schema": "yap-studio/removals@1",
        "removals": [{
            "id": "r1", "take": "t1", "start": 0.35, "end": 0.55,
            "kind": "filler", "words": ["t1:1"], "status": "applied",
        }],
    })
    _cut(root, words=v1_words, label="v1 with filler removed")
    v2_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "One", 0.1, 0.3),
        CutWord("t1:1", "s1", "um", 0.35, 0.55),
        CutWord("t1:2", "s1", "three", 0.6, 0.8),
    ))
    comments = [
        {"kind": "fix", "target": "story", "text": "Put back filler", "start_frame": 90},
        {"kind": "fix", "target": "video", "text": "Render full video", "start_frame": 90},
        {"kind": "keep", "target": "story", "text": "Keep One", "start_frame": 3, "end_frame": 9},
    ]
    store, _, second = _round(
        root, tmp_path / "data", comments=comments, own_words=v1_words, next_words=v2_words,
    )
    # c1 has no overlapping location words, only restore op with range "s1.r1" -> segment "s1".
    set_disposition(
        root, "b1", "v1", "c1", "applied",
        operations=[{"id": "op-restore", "kind": "restore", "range": "s1.r1"}],
    )
    # Also un-apply the filler removal in v2's snapshot by updating removals and saving v3,
    # and check stored changes linking for render/taste/restored.
    manifest_path = second.path / "manifest.json"
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    doc["changes"] = [
        {"kind": "restored", "text": 'Put back 1 filler: "um"',
         "words": [["t1:1", "s1"]], "element": None, "section": None},
        {"kind": "render", "text": "First full video with captions and graphics",
         "words": [], "element": None, "section": None},
        {"kind": "taste", "text": "Taste rules: 1 added",
         "words": [], "element": None, "section": None},
        {"kind": "cut", "text": 'Cut "One"',
         "words": [["t1:0", "s1"]], "element": None, "section": None},
    ]
    _json(manifest_path, doc)

    report = version_changes(root, to_version="v2", store=store)
    by_kind = {item["kind"]: item["notes"] for item in report["changes"]}
    assert [n["id"] for n in by_kind["restored"]] == ["c1"]
    assert [n["id"] for n in by_kind["render"]] == ["c2"]
    assert [n["id"] for n in by_kind["taste"]] == ["c2"]
    # Keep comment c3 overlaps t1:0 in s1, but keep comments never link; c1 matches via segment s1.
    assert [n["id"] for n in by_kind["cut"]] == ["c1"]


def test_range_does_not_link_later_note_to_earlier_version_change(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    from yap_studio.review.launch import version_video
    from yap_studio.review.send import send_round

    root = feedback_project
    _json(root / "edit.json", {
        "schema": "yap-studio/edit@1",
        "words_sha256": {},
        "segments": [
            {"id": "s1", "take": "t1", "from": {"time": 0}, "to": {"time": 1}},
            {"id": "s2", "take": "t1", "from": {"time": 1}, "to": {"time": 3}},
            {"id": "s3", "take": "t1", "from": {"time": 3}, "to": {"time": 4}},
        ],
        "end_hold_s": 0,
    })
    v1_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "So", 0.1, 0.2),
        CutWord("t1:1", "s1", "this", 0.2, 0.3),
        CutWord("t1:2", "s1", "is", 0.3, 0.4),
        CutWord("t1:3", "s1", "my", 0.4, 0.5),
        CutWord("t1:4", "s1", "old", 0.5, 0.6),
        CutWord("t1:5", "s1", "intro", 0.6, 0.7),
        CutWord("t1:6", "s2", "um", 0.8, 0.9),
        CutWord("t1:7", "s2", "I", 1.0, 1.1),
        CutWord("t1:8", "s2", "built", 1.1, 1.3),
        CutWord("t1:9", "s2", "a", 1.3, 1.4),
        CutWord("t1:10", "s2", "cold", 1.4, 1.6),
        CutWord("t1:11", "s2", "plunge", 1.6, 1.8),
        CutWord("t1:12", "s3", "Here", 2.0, 2.2),
        CutWord("t1:13", "s3", "is", 2.2, 2.4),
        CutWord("t1:14", "s3", "the", 2.4, 2.6),
        CutWord("t1:15", "s3", "hook", 2.6, 2.8),
    ))
    _cut(root, words=v1_words, label="v1 render", segments=("s1", "s2"))
    save_version(root, now=lambda: NOW)

    # v2 cuts the intro, moves "Here is the hook" to the start, and removes "um".
    _json(root / "removals.json", {
        "schema": "yap-studio/removals@1",
        "removals": [{
            "id": "r1",
            "take": "t1",
            "start": 0.8,
            "end": 0.9,
            "kind": "filler",
            "words": ["t1:6"],
            "status": "applied",
        }],
    })
    v2_words = CutWords("output", {}, (
        CutWord("t1:12", "s3", "Here", 0.1, 0.3),
        CutWord("t1:13", "s3", "is", 0.3, 0.5),
        CutWord("t1:14", "s3", "the", 0.5, 0.7),
        CutWord("t1:15", "s3", "hook", 0.7, 0.9),
        CutWord("t1:7", "s2", "I", 1.1, 1.2),
        CutWord("t1:8", "s2", "built", 1.2, 1.4),
        CutWord("t1:9", "s2", "a", 1.4, 1.5),
        CutWord("t1:10", "s2", "cold", 1.5, 1.7),
        CutWord("t1:11", "s2", "plunge", 1.7, 1.9),
    ))
    _cut(root, words=v2_words, label="v2 render", segments=("s3", "s2"))
    v2 = save_version(root, now=lambda: NOW + timedelta(minutes=5))

    # Leave a v2 note on the hook words ("Here is the hook" at 0.1s..0.9s = frames 3..27).
    store = ReviewStore(tmp_path / "data", now=lambda: NOW + timedelta(minutes=6))
    video = version_video([str(root)], store, lambda _: [])
    comment = store.add_comment(v2.media["sha256"], video.media.facts(v2.media["sha256"]), {
        "kind": "fix",
        "target": "element",
        "text": "Put a title on the hook",
        "start_frame": 3,
        "end_frame": 27,
    })
    round_ = store.start_round(video.series.id, 2, [comment])
    send_round(store, video.series, video.series.versions[1], round_.id,
               now=NOW + timedelta(minutes=6))

    # v3 adds a title anchored on the hook words.
    _json(root / "timeline" / "agent.json", {
        "schema": "yap-studio/timeline@1",
        "elements": [{
            "id": "title1",
            "kind": "title",
            "start": {"word": "t1:12", "segment": "s3"},
            "lines": ["Cold plunge"],
        }],
    })
    _cut(root, words=v2_words, label="v3 render", segments=("s3", "s2"))
    v3 = save_version(root, now=lambda: NOW + timedelta(minutes=10))

    expected_note = [{"version": "v2", "id": "c1", "text": "Put a title on the hook"}]

    # Range v1 -> v3: v2 note links ONLY to the v3 title, NOT to the v2 move.
    ranged = version_changes(root, to_version="v3", from_version="v1", store=store)
    by_text = {item["text"]: item for item in ranged["changes"]}
    assert by_text['Cut "So this is my old intro"']["notes"] == []
    assert by_text['Moved "Here is the hook" to the start']["notes"] == []
    assert by_text['Removed 1 filler: "um"']["notes"] == []
    assert by_text['Added title "Cold plunge"']["notes"] == expected_note

    # Adjacent v2 -> v3: still links the v2 note to the title.
    adjacent = version_changes(root, to_version="v3", store=store)
    assert adjacent["from"] == "v2" and adjacent["to"] == "v3"
    assert [(item["text"], item["notes"]) for item in adjacent["changes"]] == [
        ('Added title "Cold plunge"', expected_note),
    ]

    # Stripping stored changes from v3 exercises the diff_versions(v2, v3) fallback too.
    manifest_path = v3.path / "manifest.json"
    legacy = json.loads(manifest_path.read_text(encoding="utf-8"))
    del legacy["changes"]
    _json(manifest_path, legacy)
    assert version_changes(root, to_version="v3", from_version="v1", store=store) == ranged
    assert version_changes(root, to_version="v3", store=store) == adjacent


def _style_round(
    root: Path, data: Path, comments: list[dict],
) -> tuple[ReviewStore, VersionManifest, VersionManifest]:
    from yap_studio.review.launch import version_video
    from yap_studio.review.send import send_round

    project_data = json.loads((root / "project.json").read_text(encoding="utf-8"))
    project_data["style"] = "styles/local.json"
    _json(root / "project.json", project_data)
    _json(root / "styles" / "local.json", {
        "schema_version": 1,
        "grade": {"contrast": 1.0},
    })
    v1 = save_version(root, now=lambda: NOW)
    store = ReviewStore(data, now=lambda: NOW + timedelta(minutes=1))
    video = version_video([str(root)], store, lambda _: [])
    facts = video.media.facts(v1.media["sha256"])
    added = [store.add_comment(v1.media["sha256"], facts, item) for item in comments]
    round_ = store.start_round(video.series.id, 1, added)
    send_round(
        store, video.series, video.series.versions[0], round_.id,
        now=NOW + timedelta(minutes=1),
    )
    _json(root / "styles" / "local.json", {
        "schema_version": 1,
        "grade": {"contrast": 1.2},
    })
    _cut(root, label="v2 grade render")
    v2 = save_version(root, now=lambda: NOW + timedelta(minutes=5))
    return store, v1, v2


def test_declined_and_needs_clarification_whole_video_notes_not_linked_to_style_change(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    from yap_studio.feedback.clarify import ask_clarification

    root = feedback_project
    comments = [
        {"kind": "fix", "target": "video", "text": "Make it moodier", "start_frame": 3},
        {"kind": "fix", "target": "video", "text": "Add warm film look", "start_frame": 3},
        {"kind": "fix", "target": "video", "text": "Adjust overall vibe", "start_frame": 3},
        {"kind": "fix", "target": "video", "text": "Try softer tones", "start_frame": 3},
        {"kind": "fix", "target": "video", "text": "Boost contrast overall", "start_frame": 3},
        {"kind": "fix", "target": "video", "text": "Keep punchy look", "start_frame": 3},
        {"kind": "fix", "target": "video", "text": "Try crisp highlights", "start_frame": 3},
    ]
    store, _, _ = _style_round(root, tmp_path / "data", comments)

    # c1: disposition declined; c3: disposition needs_clarification.
    set_disposition(root, "b1", "v1", "c1", "declined")
    set_disposition(root, "b1", "v1", "c3", "needs_clarification")
    # c4: open disposition, but replied needs_clarification in v2.
    ask_clarification(root, "b1", "v1", "c4", "Warmer or cooler?")
    set_disposition(root, "b1", "v1", "c4", "open")
    # c5: applied + replied changed; c6: open; c7: awaiting_acceptance.
    set_disposition(root, "b1", "v1", "c5", "applied")
    set_disposition(root, "b1", "v1", "c7", "awaiting_acceptance")

    # c2: open disposition, replied declined in v2.
    write_reply(root, store, "b1", "v1", "c2", "declined", "Keeping bright grade", version_id="v2")
    write_reply(
        root, store, "b1", "v1", "c4", "needs_clarification",
        "Warmer or cooler?", version_id="v2",
    )
    write_reply(root, store, "b1", "v1", "c5", "changed", "Boosted contrast", version_id="v2")

    report = version_changes(root, to_version="v2", store=store)
    style = next(item for item in report["changes"] if item["kind"] == "style")
    assert [note["id"] for note in style["notes"]] == ["c5", "c6", "c7"]

    series_v2 = series_changes(root, store=store)["v2"]
    assert series_v2 is not None
    series_style = next(item for item in series_v2 if item["kind"] == "style")
    assert [note["id"] for note in series_style["notes"]] == ["c5", "c6", "c7"]

    # Without store, batch dispositions still drop c1 and c3 on both paths.
    no_store_style = next(
        item for item in version_changes(root, to_version="v2", store=None)["changes"]
        if item["kind"] == "style"
    )
    assert [note["id"] for note in no_store_style["notes"]] == ["c2", "c4", "c5", "c6", "c7"]
    no_store_series = series_changes(root, store=None)["v2"]
    assert no_store_series is not None
    no_store_series_style = next(item for item in no_store_series if item["kind"] == "style")
    assert [note["id"] for note in no_store_series_style["notes"]] == [
        "c2", "c4", "c5", "c6", "c7",
    ]


def test_latest_reply_status_precedence_across_versions(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    root = feedback_project
    comments = [
        {"kind": "fix", "target": "video", "text": "Make it moodier", "start_frame": 3},
        {"kind": "fix", "target": "video", "text": "Make it brighter", "start_frame": 3},
    ]
    store, _, _ = _style_round(root, tmp_path / "data", comments)

    # In v2: c1 is declined, c2 is changed.
    write_reply(root, store, "b1", "v1", "c1", "declined", "Keeping bright grade", version_id="v2")
    write_reply(root, store, "b1", "v1", "c2", "changed", "Lifted contrast", version_id="v2")

    # Save v3 with another grade change; in v3: c1 is changed (wins over v2 declined),
    # while c2 is declined (wins over v2 changed).
    _json(root / "styles" / "local.json", {
        "schema_version": 1,
        "grade": {"contrast": 1.4},
    })
    _cut(root, label="v3 grade render")
    save_version(root, now=lambda: NOW + timedelta(minutes=10))
    write_reply(root, store, "b1", "v1", "c1", "changed", "Made grade moodier", version_id="v3")
    write_reply(
        root, store, "b1", "v1", "c2", "declined", "Pulled back brightness", version_id="v3",
    )

    def style_note_ids(changes: list[dict] | None) -> list[str]:
        assert changes is not None
        style = next(item for item in changes if item["kind"] == "style")
        return [note["id"] for note in style["notes"]]

    # v2 target sees replies up to v2 only: c1 declined, c2 changed.
    assert style_note_ids(version_changes(root, to_version="v2", store=store)["changes"]) == ["c2"]
    # v3 target (adjacent and ranged) sees v3 replies winning over v2 replies: c1 changed, c2 not.
    assert style_note_ids(version_changes(root, to_version="v3", store=store)["changes"]) == ["c1"]
    assert style_note_ids(
        version_changes(root, from_version="v1", to_version="v3", store=store)["changes"]
    ) == ["c1"]

    by_version = series_changes(root, store=store)
    assert style_note_ids(by_version["v2"]) == ["c2"]
    assert style_note_ids(by_version["v3"]) == ["c1"]


def _v2_cut_note_round(
    root: Path,
    data: Path,
    *,
    v1_words: CutWords,
    v2_words: CutWords,
    v3_words: CutWords,
    note_start_frame: int,
    note_end_frame: int,
    note_text: str = "Cut beta",
    operations: list[dict] | None = None,
) -> tuple[ReviewStore, VersionManifest]:
    from yap_studio.review.launch import version_video
    from yap_studio.review.send import send_round

    _cut(root, words=v1_words, label="v1 render", segments=("s1",))
    save_version(root, now=lambda: NOW)

    _cut(root, words=v2_words, label="v2 render", segments=("s1",))
    v2 = save_version(root, now=lambda: NOW + timedelta(minutes=5))

    store = ReviewStore(data, now=lambda: NOW + timedelta(minutes=6))
    video = version_video([str(root)], store, lambda _: [])
    comment = store.add_comment(v2.media["sha256"], video.media.facts(v2.media["sha256"]), {
        "kind": "fix",
        "target": "story",
        "text": note_text,
        "start_frame": note_start_frame,
        "end_frame": note_end_frame,
    })
    round_ = store.start_round(video.series.id, 2, [comment])
    send_round(store, video.series, video.series.versions[1], round_.id,
               now=NOW + timedelta(minutes=6))
    if operations is not None:
        set_disposition(root, "b1", "v2", "c1", "applied", operations=operations)

    _cut(root, words=v3_words, label="v3 render", segments=("s1",))
    v3 = save_version(root, now=lambda: NOW + timedelta(minutes=10))
    return store, v3


def test_range_links_later_note_when_adjacent_cuts_group_together(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    root = feedback_project
    v1_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "Keep", 0.1, 0.3),
        CutWord("t1:1", "s1", "alpha", 0.4, 0.6),
        CutWord("t1:2", "s1", "beta", 0.7, 0.9),
        CutWord("t1:3", "s1", "end", 1.0, 1.2),
    ))
    v2_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "Keep", 0.1, 0.3),
        CutWord("t1:2", "s1", "beta", 0.4, 0.6),
        CutWord("t1:3", "s1", "end", 0.7, 0.9),
    ))
    v3_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "Keep", 0.1, 0.3),
        CutWord("t1:3", "s1", "end", 0.4, 0.6),
    ))
    store, v3 = _v2_cut_note_round(
        root, tmp_path / "data",
        v1_words=v1_words, v2_words=v2_words, v3_words=v3_words,
        note_start_frame=12, note_end_frame=18,
    )
    expected_note = [{"version": "v2", "id": "c1", "text": "Cut beta"}]

    ranged = version_changes(root, to_version="v3", from_version="v1", store=store)
    assert [(item["text"], item["notes"]) for item in ranged["changes"]] == [
        ('Cut "alpha beta"', expected_note),
    ]

    adjacent = version_changes(root, to_version="v3", store=store)
    assert adjacent["from"] == "v2" and adjacent["to"] == "v3"
    assert [(item["text"], item["notes"]) for item in adjacent["changes"]] == [
        ('Cut "beta"', expected_note),
    ]

    manifest_path = v3.path / "manifest.json"
    legacy = json.loads(manifest_path.read_text(encoding="utf-8"))
    del legacy["changes"]
    _json(manifest_path, legacy)
    assert version_changes(root, to_version="v3", from_version="v1", store=store) == ranged
    assert version_changes(root, to_version="v3", store=store) == adjacent


def test_range_links_later_note_only_to_later_nonadjacent_cut_despite_shared_segment(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    root = feedback_project
    v1_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "Keep", 0.1, 0.3),
        CutWord("t1:1", "s1", "alpha", 0.4, 0.6),
        CutWord("t1:2", "s1", "middle", 0.7, 0.9),
        CutWord("t1:3", "s1", "beta", 1.0, 1.2),
        CutWord("t1:4", "s1", "end", 1.3, 1.5),
    ))
    v2_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "Keep", 0.1, 0.3),
        CutWord("t1:2", "s1", "middle", 0.4, 0.6),
        CutWord("t1:3", "s1", "beta", 0.7, 0.9),
        CutWord("t1:4", "s1", "end", 1.0, 1.2),
    ))
    v3_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "Keep", 0.1, 0.3),
        CutWord("t1:2", "s1", "middle", 0.4, 0.6),
        CutWord("t1:4", "s1", "end", 0.7, 0.9),
    ))
    store, _ = _v2_cut_note_round(
        root, tmp_path / "data",
        v1_words=v1_words, v2_words=v2_words, v3_words=v3_words,
        note_start_frame=21, note_end_frame=27,
        operations=[{"id": "op-trim-s1", "kind": "trim", "segment": "s1"}],
    )
    expected_note = [{"version": "v2", "id": "c1", "text": "Cut beta"}]

    ranged = version_changes(root, to_version="v3", from_version="v1", store=store)
    assert [(item["text"], item["notes"]) for item in ranged["changes"]] == [
        ('Cut "alpha"', []),
        ('Cut "beta"', expected_note),
    ]

    adjacent = version_changes(root, to_version="v3", store=store)
    assert [(item["text"], item["notes"]) for item in adjacent["changes"]] == [
        ('Cut "beta"', expected_note),
    ]


def test_range_does_not_link_later_note_to_earlier_addition_via_shared_neighbour(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    root = feedback_project
    v1_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "A", 0.1, 0.3),
        CutWord("t1:1", "s1", "B", 0.4, 0.6),
        CutWord("t1:2", "s1", "C", 0.7, 0.9),
    ))
    v2_words = CutWords("output", {}, (
        CutWord("t1:10", "s1", "X", 0.1, 0.3),
        CutWord("t1:0", "s1", "A", 0.4, 0.6),
        CutWord("t1:1", "s1", "B", 0.7, 0.9),
        CutWord("t1:2", "s1", "C", 1.0, 1.2),
    ))
    v3_words = CutWords("output", {}, (
        CutWord("t1:10", "s1", "X", 0.1, 0.3),
        CutWord("t1:0", "s1", "A", 0.4, 0.6),
        CutWord("t1:11", "s1", "Y", 0.7, 0.9),
        CutWord("t1:1", "s1", "B", 1.0, 1.2),
        CutWord("t1:2", "s1", "C", 1.3, 1.5),
    ))
    store, v3 = _v2_cut_note_round(
        root, tmp_path / "data",
        v1_words=v1_words, v2_words=v2_words, v3_words=v3_words,
        note_start_frame=12, note_end_frame=18,
        note_text="Add Y after A",
    )
    expected_note = [{"version": "v2", "id": "c1", "text": "Add Y after A"}]

    ranged = version_changes(root, to_version="v3", from_version="v1", store=store)
    assert [(item["text"], item["notes"]) for item in ranged["changes"]] == [
        ('Added "X"', []),
        ('Added "Y"', expected_note),
    ]

    adjacent = version_changes(root, to_version="v3", store=store)
    assert adjacent["from"] == "v2" and adjacent["to"] == "v3"
    assert [(item["text"], item["notes"]) for item in adjacent["changes"]] == [
        ('Added "Y"', expected_note),
    ]

    manifest_path = v3.path / "manifest.json"
    legacy = json.loads(manifest_path.read_text(encoding="utf-8"))
    del legacy["changes"]
    _json(manifest_path, legacy)
    assert version_changes(root, to_version="v3", from_version="v1", store=store) == ranged
    assert version_changes(root, to_version="v3", store=store) == adjacent


def test_range_does_not_link_later_note_on_kept_word_to_earlier_cut_despite_segment(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    root = feedback_project
    v1_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "A", 0.1, 0.3),
        CutWord("t1:1", "s1", "B", 0.4, 0.6),
        CutWord("t1:2", "s1", "C", 0.7, 0.9),
        CutWord("t1:3", "s1", "D", 1.0, 1.2),
        CutWord("t1:4", "s1", "E", 1.3, 1.5),
    ))
    v2_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "A", 0.1, 0.3),
        CutWord("t1:2", "s1", "C", 0.4, 0.6),
        CutWord("t1:3", "s1", "D", 0.7, 0.9),
        CutWord("t1:4", "s1", "E", 1.0, 1.2),
    ))
    v3_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "A", 0.1, 0.3),
        CutWord("t1:2", "s1", "C", 0.4, 0.6),
        CutWord("t1:4", "s1", "E", 0.7, 0.9),
    ))
    store, _ = _v2_cut_note_round(
        root, tmp_path / "data",
        v1_words=v1_words, v2_words=v2_words, v3_words=v3_words,
        note_start_frame=12, note_end_frame=18,
        note_text="Cut D",
        operations=[{"id": "op-trim-s1", "kind": "trim", "segment": "s1"}],
    )
    expected_note = [{"version": "v2", "id": "c1", "text": "Cut D"}]

    ranged = version_changes(root, to_version="v3", from_version="v1", store=store)
    assert [(item["text"], item["notes"]) for item in ranged["changes"]] == [
        ('Cut "B"', []),
        ('Cut "D"', expected_note),
    ]

    adjacent = version_changes(root, to_version="v3", store=store)
    assert [(item["text"], item["notes"]) for item in adjacent["changes"]] == [
        ('Cut "D"', expected_note),
    ]


def test_replaced_word_reported_and_linked_to_review_note(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    from test_feedback_replies import _round

    root = feedback_project
    v1_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "Solve", 0.1, 0.3),
        CutWord("t1:1", "s1", "capture", 0.4, 0.7),
        CutWord("t1:2", "s1", "now", 0.8, 1.0),
    ))
    v2_words = CutWords("output", {}, (
        CutWord("t1:0", "s1", "Solve", 0.1, 0.3),
        CutWord("t1:1", "s1", "captcha", 0.4, 0.7),
        CutWord("t1:2", "s1", "now", 0.8, 1.0),
    ))
    comments = [{
        "kind": "fix",
        "target": "story",
        "text": "Say captcha instead of capture",
        "start_frame": 12,
        "end_frame": 21,
    }]
    store, first, second = _round(
        root, tmp_path / "data", comments=comments, own_words=v1_words, next_words=v2_words,
    )

    expected_change = {
        "kind": "replaced",
        "text": 'Replaced "capture" with "captcha"',
        "words": [["t1:1", "s1"]],
        "element": None,
        "section": None,
    }
    assert second.changes == [expected_change]
    assert diff_versions(first, second) == [expected_change]

    report = version_changes(root, store=store)
    assert report["from"] == "v1" and report["to"] == "v2"
    assert report["changes"] == [{
        **expected_change,
        "notes": [{
            "version": "v1",
            "id": "c1",
            "text": "Say captcha instead of capture",
        }],
    }]


def test_replaced_word_runs_ordering_ellipsis_and_caption_layout_suppression(
    tmp_path: Path,
) -> None:
    v1_words = (
        CutWord("t1:0", "s1", "Gone", 0.0, 0.1),
        CutWord("t1:1", "s1", "one", 0.1, 0.2),
        CutWord("t1:2", "s1", "two", 0.2, 0.3),
        CutWord("t1:3", "s1", "three", 0.3, 0.4),
        CutWord("t1:4", "s1", "four", 0.4, 0.5),
        CutWord("t1:5", "s1", "five", 0.5, 0.6),
        CutWord("t1:6", "s1", "six", 0.6, 0.7),
        CutWord("t1:7", "s1", "seven", 0.7, 0.8),
        CutWord("t1:8", "s1", "keep", 0.8, 0.9),
        CutWord("t1:9", "s1", "capture", 0.9, 1.0),
        CutWord("t1:10", "s1", "um", 1.0, 1.1),
    )
    v2_words = (
        CutWord("t1:11", "s1", "Fresh", 0.0, 0.1),
        CutWord("t1:1", "s1", "1", 0.1, 0.2),
        CutWord("t1:2", "s1", "2", 0.2, 0.3),
        CutWord("t1:3", "s1", "3", 0.3, 0.4),
        CutWord("t1:4", "s1", "4", 0.4, 0.5),
        CutWord("t1:5", "s1", "5", 0.5, 0.6),
        CutWord("t1:6", "s1", "6", 0.6, 0.7),
        CutWord("t1:7", "s1", "7", 0.7, 0.8),
        CutWord("t1:8", "s1", "keep", 0.8, 0.9),
        CutWord("t1:9", "s1", "captcha", 0.9, 1.0),
    )
    v1 = _synthetic_manifest(
        tmp_path, "v1",
        words=v1_words,
        caption_phrases={"p1": ["one", "two"]},
    )
    v2 = _synthetic_manifest(
        tmp_path, "v2",
        words=v2_words,
        removals=[{
            "id": "r1", "take": "t1", "start": 1.0, "end": 1.1,
            "kind": "filler", "words": ["t1:10"], "status": "applied",
        }],
        caption_phrases={"p1": ["1"], "p2": ["2"]},
    )

    changes = diff_versions(v1, v2)
    assert [(item["kind"], item["text"]) for item in changes] == [
        ("cut", 'Cut "Gone"'),
        ("added", 'Added "Fresh"'),
        ("replaced", 'Replaced "one two three four five six…" with "1 2 3 4 5 6…"'),
        ("replaced", 'Replaced "capture" with "captcha"'),
        ("filler", 'Removed 1 filler: "um"'),
    ]
    assert changes[2]["words"] == [[f"t1:{i}", "s1"] for i in range(1, 8)]
    assert changes[3]["words"] == [["t1:9", "s1"]]

    # Standalone word replacement also suppresses caption-layout regrouping noise.
    v3 = _synthetic_manifest(
        tmp_path, "v3",
        words=(CutWord("t1:1", "s1", "capture", 0.1, 0.2),),
        caption_phrases={"p1": ["capture"]},
    )
    v4 = _synthetic_manifest(
        tmp_path, "v4",
        words=(CutWord("t1:1", "s1", "captcha", 0.1, 0.2),),
        caption_phrases={"p1": ["captcha"], "p2": []},
    )
    assert diff_versions(v3, v4) == [{
        "kind": "replaced",
        "text": 'Replaced "capture" with "captcha"',
        "words": [["t1:1", "s1"]],
        "element": None,
        "section": None,
    }]


def test_text_hook_change_between_finals_and_note_linking(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    from test_feedback_versions import _render_media

    from yap_studio.review.launch import version_video
    from yap_studio.review.send import send_round

    root = feedback_project
    _json(root / "plans" / "text-hook.json", {
        "schema": "yap-studio/text-hook@1",
        "ideas": [],
        "chosen": "a",
        "source": "typed",
        "kind": "text_hook",
    })
    v1_layers = root / "v1-layers.json"
    _json(v1_layers, {
        "schema": "yap-studio/layer-windows@1",
        "time_base": "output",
        "layers": [
            {"id": "agent-text-hook", "kind": "title", "start": 0.0, "end": 2.0, "text": "a"},
        ],
    })
    final = root / "final" / "sample-video.mp4"
    final.parent.mkdir(exist_ok=True)
    _render_media(final, 120, label="final v1")
    v1 = save_version(root, media=final, layers=v1_layers, now=lambda: NOW)

    store = ReviewStore(tmp_path / "data", now=lambda: NOW + timedelta(minutes=1))
    video = version_video([str(root)], store, lambda _: [])
    facts = video.media.facts(v1.media["sha256"])
    comments = [
        store.add_comment(v1.media["sha256"], facts, {
            "kind": "fix",
            "target": "video",
            "text": "Punch up the text hook",
            "start_frame": 3,
        }),
        store.add_comment(v1.media["sha256"], facts, {
            "kind": "fix",
            "target": "element",
            "text": "Change the hook line",
            "start_frame": 6,
            "end_frame": 18,
        }),
    ]
    round_ = store.start_round(video.series.id, 1, comments)
    send_round(
        store, video.series, video.series.versions[0], round_.id,
        now=NOW + timedelta(minutes=1),
    )

    _json(root / "plans" / "text-hook.json", {
        "schema": "yap-studio/text-hook@1",
        "ideas": [],
        "chosen": "b",
        "source": "typed",
        "kind": "text_hook",
    })
    _render_media(final, 120, label="final v2")
    v2 = save_version(root, media=final, layers=v1_layers, now=lambda: NOW + timedelta(minutes=5))

    expected = {
        "kind": "text_hook",
        "text": 'Changed the text hook from "a" to "b"',
        "words": [],
        "element": "agent/agent-text-hook",
        "section": "text",
    }
    assert v2.changes == [expected]
    assert diff_versions(v1, v2) == [expected]

    report = version_changes(root, store=store)
    assert report["from"] == "v1" and report["to"] == "v2"
    assert report["changes"] == [{
        **expected,
        "notes": [
            {"version": "v1", "id": "c1", "text": "Punch up the text hook"},
            {"version": "v1", "id": "c2", "text": "Change the hook line"},
        ],
    }]

    # An older version without the text_hook key next to a new one: no change, no error.
    v1_doc = json.loads((v1.path / "manifest.json").read_text(encoding="utf-8"))
    del v1_doc["snapshots"]["text_hook"]
    _json(v1.path / "manifest.json", v1_doc)
    v2_doc = json.loads((v2.path / "manifest.json").read_text(encoding="utf-8"))
    del v2_doc["changes"]
    _json(v2.path / "manifest.json", v2_doc)
    assert diff_versions(load_version(root, "v1"), load_version(root, "v2")) == []
    assert version_changes(root, store=store)["changes"] == []


def test_text_hook_whole_video_change_between_finals_and_note_linking(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    from test_feedback_versions import _render_media

    from yap_studio.review.launch import version_video
    from yap_studio.review.send import send_round

    root = feedback_project
    _json(root / "plans" / "text-hook.json", {
        "schema": "yap-studio/text-hook@1",
        "ideas": [],
        "chosen": "Keep it simple",
        "source": "typed",
        "kind": "text_hook",
        "whole_video": False,
    })
    final = root / "final" / "sample-video.mp4"
    final.parent.mkdir(exist_ok=True)
    _render_media(final, 120, label="final v1")
    v1 = save_version(root, media=final, now=lambda: NOW)

    store = ReviewStore(tmp_path / "data", now=lambda: NOW + timedelta(minutes=1))
    video = version_video([str(root)], store, lambda _: [])
    facts = video.media.facts(v1.media["sha256"])
    comment = store.add_comment(v1.media["sha256"], facts, {
        "kind": "fix",
        "target": "video",
        "text": "Keep the text hook up for the whole video",
        "start_frame": 3,
    })
    round_ = store.start_round(video.series.id, 1, [comment])
    send_round(
        store, video.series, video.series.versions[0], round_.id,
        now=NOW + timedelta(minutes=1),
    )

    _json(root / "plans" / "text-hook.json", {
        "schema": "yap-studio/text-hook@1",
        "ideas": [],
        "chosen": "Keep it simple",
        "source": "typed",
        "kind": "text_hook",
        "whole_video": True,
    })
    _render_media(final, 120, label="final v2")
    v2 = save_version(root, media=final, now=lambda: NOW + timedelta(minutes=5))

    expected = {
        "kind": "text_hook",
        "text": "Text hook now stays on for the whole video",
        "words": [],
        "element": "agent/agent-text-hook",
        "section": "timing",
    }
    assert v2.changes == [expected]
    assert diff_versions(v1, v2) == [expected]

    report = version_changes(root, store=store)
    assert report["from"] == "v1" and report["to"] == "v2"
    assert report["changes"] == [{
        **expected,
        "notes": [{
            "version": "v1",
            "id": "c1",
            "text": "Keep the text hook up for the whole video",
        }],
    }]


def test_text_hook_diff_variants_and_opening_ignored(tmp_path: Path) -> None:
    no_hook = _synthetic_manifest(tmp_path, "v1", text_hook=None)
    hook_a = _synthetic_manifest(
        tmp_path, "v2",
        text_hook={"chosen": "a", "kind": "text_hook", "whole_video": False},
    )
    hook_a_whole = _synthetic_manifest(
        tmp_path, "v3",
        text_hook={"chosen": "a", "kind": "text_hook", "whole_video": True},
    )
    opening_a = _synthetic_manifest(
        tmp_path, "v4",
        text_hook={"chosen": "a", "kind": "opening", "whole_video": False},
    )
    opening_b = _synthetic_manifest(
        tmp_path, "v5",
        text_hook={"chosen": "b", "kind": "opening", "whole_video": False},
    )
    legacy = _synthetic_manifest(tmp_path, "v6")
    hook_b_whole = _synthetic_manifest(
        tmp_path, "v9",
        text_hook={"chosen": "b", "kind": "text_hook", "whole_video": True},
    )

    assert diff_versions(no_hook, hook_a) == [{
        "kind": "text_hook",
        "text": 'Added the text hook "a"',
        "words": [],
        "element": "agent/agent-text-hook",
        "section": "text",
    }]
    assert diff_versions(no_hook, hook_a_whole) == [{
        "kind": "text_hook",
        "text": 'Added the text hook "a"',
        "words": [],
        "element": "agent/agent-text-hook",
        "section": "text",
    }]
    assert diff_versions(hook_a, no_hook) == [{
        "kind": "text_hook",
        "text": 'Removed the text hook "a"',
        "words": [],
        "element": "agent/agent-text-hook",
        "section": "text",
    }]
    assert diff_versions(hook_a_whole, no_hook) == [{
        "kind": "text_hook",
        "text": 'Removed the text hook "a"',
        "words": [],
        "element": "agent/agent-text-hook",
        "section": "text",
    }]
    assert diff_versions(hook_a, hook_a_whole) == [{
        "kind": "text_hook",
        "text": "Text hook now stays on for the whole video",
        "words": [],
        "element": "agent/agent-text-hook",
        "section": "timing",
    }]
    assert diff_versions(hook_a_whole, hook_a) == [{
        "kind": "text_hook",
        "text": "Text hook now shows only at the opening",
        "words": [],
        "element": "agent/agent-text-hook",
        "section": "timing",
    }]
    assert diff_versions(hook_a, hook_b_whole) == [
        {
            "kind": "text_hook",
            "text": 'Changed the text hook from "a" to "b"',
            "words": [],
            "element": "agent/agent-text-hook",
            "section": "text",
        },
        {
            "kind": "text_hook",
            "text": "Text hook now stays on for the whole video",
            "words": [],
            "element": "agent/agent-text-hook",
            "section": "timing",
        },
    ]
    assert diff_versions(opening_a, opening_b) == []
    assert diff_versions(legacy, hook_a) == []
    assert diff_versions(hook_a, legacy) == []

    # Ordering: right after element changes and before style changes; long text truncated with "…".
    long_text = "word " * 20
    before = _synthetic_manifest(
        tmp_path, "v7",
        timeline={"agent": []},
        style={"grade": {"contrast": 1.0}},
        text_hook={"chosen": "Short", "kind": "text_hook", "whole_video": False},
    )
    after = _synthetic_manifest(
        tmp_path, "v8",
        timeline={"agent": [
            {"id": "title1", "kind": "title", "start": {"time": 0.0}, "lines": ["Intro"]},
        ]},
        style={"grade": {"contrast": 1.2}},
        text_hook={"chosen": long_text, "kind": "text_hook", "whole_video": False},
    )
    ordered = diff_versions(before, after)
    assert [item["kind"] for item in ordered] == ["element", "text_hook", "style"]
    assert ordered[1]["text"].startswith('Changed the text hook from "Short" to "word ')
    assert ordered[1]["text"].endswith('…"')


def test_music_and_grade_changes_between_finals_and_note_linking(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    from test_feedback_versions import _render_media

    from yap_studio.review.launch import version_video
    from yap_studio.review.send import send_round

    root = feedback_project
    music_dir = root / "music"
    music_dir.mkdir(exist_ok=True)
    track_a = music_dir / "track-a.wav"
    track_b = music_dir / "track-b.wav"
    track_a.write_bytes(b"track a v1")
    track_b.write_bytes(b"track b v1")

    project_data = json.loads((root / "project.json").read_text(encoding="utf-8"))
    project_data["music"] = {"mode": "file", "file": "music/track-a.wav"}
    project_data["grade"] = {"look": "film", "strength": 0.4}
    _json(root / "project.json", project_data)

    final = root / "final" / "sample-video.mp4"
    final.parent.mkdir(exist_ok=True)
    _render_media(final, 120, label="final v1")
    v1 = save_version(root, media=final, now=lambda: NOW)

    store = ReviewStore(tmp_path / "data", now=lambda: NOW + timedelta(minutes=1))
    video = version_video([str(root)], store, lambda _: [])
    facts = video.media.facts(v1.media["sha256"])
    comment = store.add_comment(v1.media["sha256"], facts, {
        "kind": "fix",
        "target": "video",
        "text": "Try warmer music and grade",
        "start_frame": 3,
    })
    round_ = store.start_round(video.series.id, 1, [comment])
    send_round(
        store, video.series, video.series.versions[0], round_.id,
        now=NOW + timedelta(minutes=1),
    )

    # v2: differs from v1 only by switching to a different music file.
    project_data["music"] = {"mode": "file", "file": "music/track-b.wav"}
    _json(root / "project.json", project_data)
    _render_media(final, 120, label="final v2")
    v2 = save_version(root, media=final, now=lambda: NOW + timedelta(minutes=5))

    expected_music_b = {
        "kind": "music",
        "text": 'Changed the music to "track-b"',
        "words": [],
        "element": None,
        "section": None,
    }
    assert v2.changes == [expected_music_b]
    assert diff_versions(v1, v2) == [expected_music_b]
    v2_report = version_changes(root, to_version="v2", store=store)
    assert v2_report["changes"] == [{
        **expected_music_b,
        "notes": [{"version": "v1", "id": "c1", "text": "Try warmer music and grade"}],
    }]

    # v3: differs from v2 only by replacing the music file bytes at the same path.
    track_b.write_bytes(b"track b replaced bytes")
    _render_media(final, 120, label="final v3")
    v3 = save_version(root, media=final, now=lambda: NOW + timedelta(minutes=10))
    assert v3.changes == [expected_music_b]
    assert diff_versions(v2, v3) == [expected_music_b]

    # v4: differs from v3 only by changing project.grade.
    project_data["grade"] = {"look": "film", "strength": 0.8}
    _json(root / "project.json", project_data)
    _render_media(final, 120, label="final v4")
    v4 = save_version(root, media=final, now=lambda: NOW + timedelta(minutes=15))

    expected_grade = {
        "kind": "grade",
        "text": "Changed the colour grade",
        "words": [],
        "element": None,
        "section": None,
    }
    assert v4.changes == [expected_grade]
    assert diff_versions(v3, v4) == [expected_grade]

    # Ranged v1 -> v4 links the whole-video note to both music and grade changes.
    ranged = version_changes(root, from_version="v1", to_version="v4", store=store)
    expected_note = [{"version": "v1", "id": "c1", "text": "Try warmer music and grade"}]
    assert ranged["changes"] == [
        {**expected_music_b, "notes": expected_note},
        {**expected_grade, "notes": expected_note},
    ]

    # Older manifest without music/grade next to a new one reports neither and raises nothing.
    v1_doc = json.loads((v1.path / "manifest.json").read_text(encoding="utf-8"))
    del v1_doc["snapshots"]["music"]
    del v1_doc["snapshots"]["grade"]
    _json(v1.path / "manifest.json", v1_doc)
    assert diff_versions(load_version(root, "v1"), load_version(root, "v4")) == []
    assert version_changes(root, from_version="v1", to_version="v4", store=store)["changes"] == []


def test_render_setting_diff_variants_and_ordering(tmp_path: Path) -> None:
    track_a = {
        "mode": "file", "file": "music/intro-bed.mp3", "description": None, "sha256": "a" * 64,
    }
    mode_none = {"mode": "none", "file": "music/intro-bed.mp3", "description": None, "sha256": None}
    auto_empty = {"mode": "auto", "file": None, "description": "ignored", "sha256": None}
    el_desc = {"mode": "elevenlabs", "file": None, "description": "warm lo-fi", "sha256": None}
    el_bare = {"mode": "elevenlabs", "file": None, "description": None, "sha256": None}

    v1 = _synthetic_manifest(tmp_path, "v1", music=track_a, grade={"look": "film"})
    v2 = _synthetic_manifest(tmp_path, "v2", music=mode_none, grade={"look": "film"})
    v3 = _synthetic_manifest(tmp_path, "v3", music=auto_empty, grade={"look": "film"})
    v4 = _synthetic_manifest(tmp_path, "v4", music=el_desc, grade={"look": "film"})
    v5 = _synthetic_manifest(tmp_path, "v5", music=el_bare, grade=None)
    legacy = _synthetic_manifest(tmp_path, "v6")

    assert diff_versions(v1, v2) == [{
        "kind": "music", "text": "Removed the music", "words": [], "element": None, "section": None,
    }]
    assert diff_versions(v1, v3) == [{
        "kind": "music", "text": "Removed the music", "words": [], "element": None, "section": None,
    }]
    assert diff_versions(v1, v4) == [{
        "kind": "music",
        "text": 'Changed the music to "warm lo-fi"',
        "words": [],
        "element": None,
        "section": None,
    }]
    assert diff_versions(v4, v5) == [
        {
            "kind": "music",
            "text": "Changed the music",
            "words": [],
            "element": None,
            "section": None,
        },
        {
            "kind": "grade",
            "text": "Changed the colour grade",
            "words": [],
            "element": None,
            "section": None,
        },
    ]
    assert diff_versions(legacy, v1) == []
    assert diff_versions(v1, legacy) == []

    # Ordering: right after style changes and before taste changes.
    before = _synthetic_manifest(
        tmp_path, "v7",
        style={"captions": {"size_px": 64}},
        music=track_a,
        grade=None,
        taste={"revision": 1, "sha256": "a" * 64, "applied": ["r-000000000001"]},
    )
    after = _synthetic_manifest(
        tmp_path, "v8",
        style={"captions": {"size_px": 72}},
        music=el_desc,
        grade={"look": "film"},
        taste={"revision": 2, "sha256": "b" * 64, "applied": ["r-000000000002"]},
    )
    assert [item["kind"] for item in diff_versions(before, after)] == [
        "style", "music", "grade", "taste",
    ]


def test_music_diff_compares_effective_playback(tmp_path: Path) -> None:
    auto_no_file_a = _synthetic_manifest(
        tmp_path, "v1",
        music={"mode": "auto", "file": None, "description": "upbeat", "sha256": None},
    )
    auto_no_file_b = _synthetic_manifest(
        tmp_path, "v2",
        music={"mode": "auto", "file": None, "description": "chill", "sha256": None},
    )
    auto_with_file = _synthetic_manifest(
        tmp_path, "v3",
        music={
            "mode": "auto", "file": "music/intro-bed.mp3", "description": "old", "sha256": "a" * 64,
        },
    )
    file_same_track = _synthetic_manifest(
        tmp_path, "v4",
        music={
            "mode": "file", "file": "music/intro-bed.mp3", "description": "new", "sha256": "a" * 64,
        },
    )

    assert diff_versions(auto_no_file_a, auto_no_file_b) == []
    assert diff_versions(auto_with_file, file_same_track) == []
    assert diff_versions(auto_no_file_a, file_same_track) == [{
        "kind": "music",
        "text": 'Changed the music to "intro-bed"',
        "words": [],
        "element": None,
        "section": None,
    }]


def _send_v2_whole_video_note(
    root: Path, data: Path, v2: VersionManifest, text: str,
) -> ReviewStore:
    from yap_studio.review.launch import version_video
    from yap_studio.review.send import send_round

    store = ReviewStore(data, now=lambda: NOW + timedelta(minutes=6))
    video = version_video([str(root)], store, lambda _: [])
    comment = store.add_comment(v2.media["sha256"], video.media.facts(v2.media["sha256"]), {
        "kind": "fix",
        "target": "video",
        "text": text,
        "start_frame": 3,
    })
    round_ = store.start_round(video.series.id, 2, [comment])
    send_round(
        store, video.series, video.series.versions[1], round_.id,
        now=NOW + timedelta(minutes=6),
    )
    return store


def test_range_does_not_link_v2_timing_note_to_earlier_text_hook_edit(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    from test_feedback_versions import _render_media

    root = feedback_project
    final = root / "final" / "sample-video.mp4"
    final.parent.mkdir(exist_ok=True)

    def write_hook(chosen: str, *, whole_video: bool) -> None:
        _json(root / "plans" / "text-hook.json", {
            "schema": "yap-studio/text-hook@1",
            "ideas": [],
            "chosen": chosen,
            "source": "typed",
            "kind": "text_hook",
            "whole_video": whole_video,
        })

    write_hook("a", whole_video=False)
    _render_media(final, 120, label="final v1")
    save_version(root, media=final, now=lambda: NOW)

    write_hook("b", whole_video=False)
    _render_media(final, 120, label="final v2")
    v2 = save_version(root, media=final, now=lambda: NOW + timedelta(minutes=5))

    store = _send_v2_whole_video_note(
        root, tmp_path / "data", v2, "Keep the hook on the whole time",
    )

    write_hook("b", whole_video=True)
    _render_media(final, 120, label="final v3")
    save_version(root, media=final, now=lambda: NOW + timedelta(minutes=10))

    expected_note = [{"version": "v2", "id": "c1", "text": "Keep the hook on the whole time"}]

    ranged = version_changes(root, from_version="v1", to_version="v3", store=store)
    assert [(item["text"], item["notes"]) for item in ranged["changes"]] == [
        ('Changed the text hook from "a" to "b"', []),
        ("Text hook now stays on for the whole video", expected_note),
    ]

    adjacent = version_changes(root, to_version="v3", store=store)
    assert adjacent["from"] == "v2" and adjacent["to"] == "v3"
    assert [(item["text"], item["notes"]) for item in adjacent["changes"]] == [
        ("Text hook now stays on for the whole video", expected_note),
    ]


def test_range_does_not_link_v2_grade_note_to_earlier_music_change(
    feedback_project: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    from test_feedback_versions import _render_media

    root = feedback_project
    music_dir = root / "music"
    music_dir.mkdir(exist_ok=True)
    (music_dir / "A.wav").write_bytes(b"track A")
    (music_dir / "B.wav").write_bytes(b"track B")

    project_data = json.loads((root / "project.json").read_text(encoding="utf-8"))
    project_data["music"] = {"mode": "file", "file": "music/A.wav"}
    project_data.pop("grade", None)
    _json(root / "project.json", project_data)

    final = root / "final" / "sample-video.mp4"
    final.parent.mkdir(exist_ok=True)
    _render_media(final, 120, label="final v1")
    save_version(root, media=final, now=lambda: NOW)

    project_data["music"] = {"mode": "file", "file": "music/B.wav"}
    _json(root / "project.json", project_data)
    _render_media(final, 120, label="final v2")
    v2 = save_version(root, media=final, now=lambda: NOW + timedelta(minutes=5))

    store = _send_v2_whole_video_note(
        root, tmp_path / "data", v2, "Give it a warmer grade",
    )

    project_data["grade"] = {"look": "film", "strength": 0.6}
    _json(root / "project.json", project_data)
    _render_media(final, 120, label="final v3")
    save_version(root, media=final, now=lambda: NOW + timedelta(minutes=10))

    expected_note = [{"version": "v2", "id": "c1", "text": "Give it a warmer grade"}]

    ranged = version_changes(root, from_version="v1", to_version="v3", store=store)
    assert [(item["text"], item["notes"]) for item in ranged["changes"]] == [
        ('Changed the music to "B"', []),
        ("Changed the colour grade", expected_note),
    ]


def test_diff_versions_puts_mixed_line_first_and_never_links_notes(tmp_path: Path) -> None:
    from dataclasses import replace

    from yap_studio.feedback.changes import _CandidateNote, _link_changes

    v1 = _synthetic_manifest(tmp_path, "v1", style={"captions": {"size_px": 64}})
    v2 = replace(
        _synthetic_manifest(tmp_path, "v2", style={"captions": {"size_px": 72}}),
        mixed={"captions": "v4", "cut": "v2"},
    )
    changes = diff_versions(v1, v2)
    assert changes[0] == {
        "kind": "mixed",
        "text": "Mixed: cut from v2, captions from v4",
        "words": [],
        "element": None,
        "section": None,
    }
    assert changes[1]["kind"] == "style"

    all_parts = replace(
        _synthetic_manifest(tmp_path, "v3", style={"captions": {"size_px": 72}}),
        mixed={
            "grade": "v7",
            "music": "v6",
            "text_hook": "v5",
            "style": "v4",
            "graphics": "v3",
            "captions": "v2",
            "cut": "v1",
        },
    )
    assert diff_versions(v2, all_parts) == [{
        "kind": "mixed",
        "text": (
            "Mixed: cut from v1, captions from v2, graphics from v3, "
            "style from v4, text hook from v5, music from v6, grade from v7"
        ),
        "words": [],
        "element": None,
        "section": None,
    }]

    linked = _link_changes(
        changes,
        [_CandidateNote(version="v1", id="c1", text="Whole video note", whole_video=True)],
    )
    assert linked[0]["kind"] == "mixed" and linked[0]["notes"] == []


def test_cli_changes_omits_no_note_for_mixed(
    feedback_project: Path, tmp_path: Path, monkeypatch, capsys,
) -> None:
    root = feedback_project
    _json(root / "styles" / "local.json", {
        "schema": "yap-studio/style@1",
        "captions": {"size_px": 64},
    })
    project_data = json.loads((root / "project.json").read_text(encoding="utf-8"))
    project_data["style"] = "styles/local.json"
    _json(root / "project.json", project_data)
    _cut(root, label="v1 cut")
    save_version(root, now=lambda: NOW)

    _json(root / "styles" / "local.json", {
        "schema": "yap-studio/style@1",
        "captions": {"size_px": 72},
    })
    _json(root / "versions" / "mix.json", {
        "schema": "yap-studio/mix@1",
        "parts": {"cut": "v1", "captions": "v2"},
    })
    _cut(root, label="v2 cut")
    save_version(root, now=lambda: NOW + timedelta(minutes=5))

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(tmp_path / "empty-store"))
    assert main(["versions", "changes", str(root), "v1", "v2"]) == 0
    cli_lines = capsys.readouterr().out.splitlines()
    mixed_idx = cli_lines.index("- Mixed: cut from v1, captions from v2")
    assert cli_lines[mixed_idx + 1] != "  no note"
    style_idx = cli_lines.index("- Captions larger (64 → 72 px)")
    assert cli_lines[style_idx + 1] == "  no note"
