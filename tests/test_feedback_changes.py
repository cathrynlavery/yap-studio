"""Deterministic plain-words change summaries between saved versions."""

from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path

import pytest
from test_feedback_batch import NOW, _cut, _json
from test_feedback_batch import feedback_project as feedback_project  # noqa: F401

from yap_studio.errors import InputError
from yap_studio.feedback.changes import diff_versions
from yap_studio.feedback.versions import VersionManifest, load_version, save_version
from yap_studio.project.model import CutWord, CutWords
from yap_studio.receipt import sha256_file

EXPECTED_KEYS = {"kind", "text", "words", "element", "section"}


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
