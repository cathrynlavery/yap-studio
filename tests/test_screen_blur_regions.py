"""Screen-blur region merging, caching, plan validation, picture regions, and operations."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from yap_studio.errors import InputError, ValidationError
from yap_studio.project.model import Project, Take
from yap_studio.registry import Op
from yap_studio.screen_blur import patterns, reader, regions
from yap_studio.screen_blur.reader import ImageText, TextLine
from yap_studio.screen_blur.regions import (
    PLAN_FILE,
    PLAN_SCHEMA,
    Region,
    blur_add,
    blur_drop,
    blur_list,
    detect_source,
    load_plan,
    merge,
    picture_regions,
    region_id,
    save_plan,
    screen_ranges,
)
from yap_studio.stages.timeline import ResolvedElement, ResolvedTimeline


def _fake_key(tag: str = "0") -> str:
    return "s" + "k-test-FAKE" + (tag * 24)[:24]


def _write_project(
    root: Path,
    *,
    video_type: str | None = "talking_head",
    shape: str = "vertical",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    take = root / "take1.mp4"
    if not take.exists():
        take.write_bytes(b"fake-take")
    project = Project(
        name="demo",
        takes=(Take(id="t1", path="take1.mp4"),),
        video_type=video_type,
        shape=shape,
    )
    (root / "project.json").write_text(
        json.dumps(project.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return root


def _media_element(
    element_id: str,
    kind: str,
    path: Path | str,
    *,
    start_frame: int = 30,
    end_frame: int = 120,
    in_s: float = 0.0,
    speed: float = 1.0,
) -> ResolvedElement:
    return ResolvedElement(
        id=element_id,
        kind=kind,
        lane="broll",
        start_frame=start_frame,
        end_frame=end_frame,
        layer="front",
        payload={
            "media": {
                "path": str(path),
                "sha256": "a" * 64,
                "in_s": in_s,
                "speed": speed,
            }
        },
    )


def test_region_frozen_and_to_dict() -> None:
    digest = patterns.text_sha256(_fake_key())
    item = Region(
        id="sb-12345678",
        source="cut",
        kind="key",
        text_sha256=digest,
        start_s=1.0,
        end_s=2.5,
        box=(0.1, 0.2, 0.3, 0.05),
    )
    with pytest.raises(FrozenInstanceError):
        item.source = "other"  # type: ignore[misc]
    assert item.to_dict() == {
        "id": "sb-12345678",
        "source": "cut",
        "kind": "key",
        "text_sha256": digest,
        "start_s": 1.0,
        "end_s": 2.5,
        "box": [0.1, 0.2, 0.3, 0.05],
    }
    item_with_visible = Region(
        id="sb-12345678",
        source="cut",
        kind="key",
        text_sha256=digest,
        start_s=1.0,
        end_s=2.5,
        box=(0.1, 0.2, 0.3, 0.05),
        visible_sha256=("b" * 64,),
    )
    assert item_with_visible.to_dict()["visible_sha256"] == ["b" * 64]
    assert "visible_sha256" not in item.to_dict()


def test_merge_consecutive_samples_and_union_box() -> None:
    d1 = patterns.text_sha256(_fake_key("1"))
    samples = [
        (1.0, [("key", d1, (100.0, 200.0, 200.0, 40.0))]),
        (1.5, [("key", d1, (110.0, 204.0, 210.0, 40.0))]),
        (2.0, [("key", d1, (105.0, 198.0, 205.0, 40.0))]),
        (2.5, []),
    ]
    merged = merge(samples, every=0.5, duration_s=10.0, width=1000, height=500)
    assert len(merged) == 1
    region = merged[0]
    assert region["kind"] == "key"
    assert region["text_sha256"] == d1
    assert region["start_s"] == pytest.approx(1.0 - 1 / 30, abs=1e-5)
    assert region["end_s"] == pytest.approx(2.5 + 1 / 30, abs=1e-5)
    # Height is 40 -> pad = max(6, 12) = 12 on every side.
    # Union: x1=100-12=88, y1=198-12=186, x2=320+12=332, y2=244+12=256.
    assert region["box"] == pytest.approx([88 / 1000, 186 / 500, 244 / 1000, 70 / 500])


def test_merge_one_missed_sample_bridges_and_two_sample_gap_splits() -> None:
    digest = patterns.text_sha256(_fake_key("3"))
    box = (200.0, 100.0, 150.0, 20.0)
    # 0.5 is missed (1 unmatched frame, hold 0.5 s <= 0.5 s) -> bridges 0.0 and 1.0 into [0.0, 1.5].
    # 1.5 and 2.0 are missed (2 unmatched frames) -> 2.5 starts a new group.
    # 3.0 is missed with a 0.8 s hold (> 0.5 s) -> 3.8 starts a third group.
    samples = [
        (0.0, [("key", digest, box)]),
        (0.5, []),
        (1.0, [("key", digest, box)]),
        (1.5, []),
        (2.0, []),
        (2.5, [("key", digest, box)]),
        (3.0, []),
        (3.8, [("key", digest, box)]),
        (4.2, []),
    ]
    merged = merge(samples, every=0.5, duration_s=10.0, width=1000, height=500)
    assert len(merged) == 3
    assert merged[0]["start_s"] == 0.0
    assert merged[0]["end_s"] == pytest.approx(1.5 + 1 / 30, abs=1e-5)
    assert merged[1]["start_s"] == pytest.approx(2.5 - 1 / 30, abs=1e-5)
    assert merged[1]["end_s"] == pytest.approx(3.0 + 1 / 30, abs=1e-5)
    assert merged[2]["start_s"] == pytest.approx(3.8 - 1 / 30, abs=1e-5)
    assert merged[2]["end_s"] == pytest.approx(4.2 + 1 / 30, abs=1e-5)


def test_merge_brief_three_frame_window_covers_hold_plus_one_frame() -> None:
    digest = patterns.text_sha256(_fake_key("f"))
    box = (100.0, 100.0, 200.0, 30.0)
    # Decimated stream for a 3-frame flash on frames 20..22 of a 30 fps 1.5 s clip.
    decimated = [
        (0.0, []),
        (0.5, []),
        (round(20 / 30, 6), [("key", digest, box)]),
        (round(23 / 30, 6), []),
        (round(38 / 30, 6), []),
    ]
    merged_decimated = merge(decimated, duration_s=1.5, width=1000, height=500)
    assert len(merged_decimated) == 1
    assert merged_decimated[0]["start_s"] == pytest.approx(19 / 30, abs=1e-5)
    assert merged_decimated[0]["end_s"] == pytest.approx(24 / 30, abs=1e-5)

    # Matching on each individual frame 20, 21, 22 gives the exact same window.
    per_frame = [
        (0.0, []),
        (0.5, []),
        (round(20 / 30, 6), [("key", digest, box)]),
        (round(21 / 30, 6), [("key", digest, box)]),
        (round(22 / 30, 6), [("key", digest, box)]),
        (round(23 / 30, 6), []),
    ]
    merged_per_frame = merge(per_frame, duration_s=1.5, width=1000, height=500)
    assert len(merged_per_frame) == 1
    assert merged_per_frame[0]["start_s"] == pytest.approx(19 / 30, abs=1e-5)
    assert merged_per_frame[0]["end_s"] == pytest.approx(24 / 30, abs=1e-5)


def test_merge_keeps_distinct_hashes_separate_even_when_overlapping() -> None:
    d1 = patterns.text_sha256(_fake_key("1"))
    d2 = patterns.text_sha256(_fake_key("2"))
    same_box = (100.0, 200.0, 200.0, 40.0)
    samples = [
        (0.5, [("key", d1, same_box), ("key", d2, same_box)]),
        (1.0, [("key", d1, same_box), ("key", d2, same_box)]),
        (1.5, []),
    ]
    merged = merge(samples, duration_s=3.0, width=1000, height=500)
    assert len(merged) == 2
    assert {item["text_sha256"] for item in merged} == {d1, d2}
    for item in merged:
        assert item["start_s"] == pytest.approx(0.5 - 1 / 30, abs=1e-5)
        assert item["end_s"] == pytest.approx(1.5 + 1 / 30, abs=1e-5)


def test_merge_non_overlapping_boxes_stay_apart() -> None:
    d1 = patterns.text_sha256(_fake_key("a"))
    d2 = patterns.text_sha256(_fake_key("b"))
    samples = [
        (
            1.0,
            [
                ("key", d1, (50.0, 50.0, 100.0, 20.0)),
                ("assignment", d2, (600.0, 350.0, 120.0, 20.0)),
            ],
        ),
        (
            1.5,
            [
                ("key", d1, (50.0, 50.0, 100.0, 20.0)),
                ("assignment", d2, (600.0, 350.0, 120.0, 20.0)),
            ],
        ),
    ]
    merged = merge(samples, every=0.5, duration_s=5.0, width=1000, height=500)
    assert len(merged) == 2
    assert [item["kind"] for item in merged] == ["key", "assignment"]
    assert [item["text_sha256"] for item in merged] == [d1, d2]


def test_merge_padding_and_clamping_at_frame_and_time_bounds() -> None:
    digest = patterns.text_sha256(_fake_key("c"))
    # Small height (10 px -> 0.3*10=3 < 6) uses minimum 6 px pad; top-left clamps to 0.
    # Tall height (50 px -> 0.3*50=15 > 6) uses 15 px pad; bottom-right clamps to (width, height).
    samples = [
        (0.02, [("key", digest, (2.0, 3.0, 50.0, 10.0))]),
        (0.5, []),
        (1.8, [("key", digest, (960.0, 460.0, 38.0, 50.0))]),
    ]
    merged = merge(samples, every=0.5, duration_s=2.0, width=1000, height=500)
    assert len(merged) == 2
    assert merged[0]["start_s"] == 0.0
    assert merged[0]["end_s"] == pytest.approx(0.5 + 1 / 30, abs=1e-5)
    assert merged[0]["box"] == pytest.approx([0.0, 0.0, 58.0 / 1000, 19.0 / 500])
    assert merged[1]["start_s"] == pytest.approx(1.8 - 1 / 30, abs=1e-5)
    assert merged[1]["end_s"] == 2.0
    assert merged[1]["box"] == pytest.approx([945.0 / 1000, 445.0 / 500, 55.0 / 1000, 55.0 / 500])


def test_merge_still_image_returns_none_times() -> None:
    digest = patterns.text_sha256(_fake_key("s"))
    samples = [(0.0, [("key", digest, (100.0, 100.0, 200.0, 30.0))])]
    merged = merge(samples, every=0.5, duration_s=None, width=1000, height=500)
    assert len(merged) == 1
    assert merged[0]["start_s"] is None
    assert merged[0]["end_s"] is None
    # Height 30 -> pad = 9 px on every side.
    assert merged[0]["box"] == pytest.approx([91.0 / 1000, 91.0 / 500, 218.0 / 1000, 48.0 / 500])


def test_region_id_stability() -> None:
    source_sha = hashlib.sha256(b"video-bytes").hexdigest()
    text_sha = patterns.text_sha256(_fake_key("id"))
    expected = "sb-" + hashlib.sha256(f"{source_sha}|{text_sha}|1.50".encode()).hexdigest()[:8]
    assert region_id(source_sha, text_sha, 1.5) == expected
    assert region_id(source_sha, text_sha, 1.5001) == expected
    assert region_id(source_sha, text_sha, 2.0) != expected
    still_expected = (
        "sb-" + hashlib.sha256(f"{source_sha}|{text_sha}|0.00".encode()).hexdigest()[:8]
    )
    assert region_id(source_sha, text_sha, None) == still_expected


def test_detect_source_caches_without_raw_text_and_handles_stills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(cache_root))
    secret = _fake_key("9")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake-video-content")
    still = tmp_path / "shot.png"
    still.write_bytes(b"fake-still-content")

    calls: list[tuple[Path, float, float | None, tuple[int, int] | None]] = []

    def fake_read_video(
        path: Path | str,
        *,
        start_s: float = 0.0,
        end_s: float | None = None,
        every: float = 0.5,
        frames: tuple[int, int] | None = None,
    ) -> list[tuple[float, ImageText]]:
        del every
        p = Path(path)
        calls.append((p, start_s, end_s, frames))
        line = TextLine(f"API_KEY={secret}", 0.99, (0.1, 0.2, 0.4, 0.05))
        if p.suffix == ".png":
            return [(0.0, ImageText(1000, 500, (line,)))]
        return [
            (1.0, ImageText(1000, 500, (line,))),
            (1.5, ImageText(1000, 500, (line,))),
            (2.0, ImageText(1000, 500, ())),
        ]

    monkeypatch.setattr(reader, "read_video", fake_read_video)
    assert regions.VERSION >= 5

    first = detect_source(clip, start_s=1.0, end_s=3.0)
    second = detect_source(clip, start_s=1.0, end_s=3.0)
    assert first == second
    assert len(calls) == 1
    assert len(first) == 1
    assert first[0]["id"].startswith("sb-")
    assert first[0]["kind"] == "assignment"
    assert first[0]["start_s"] == pytest.approx(1.0 - 1 / 30, abs=1e-5)
    assert first[0]["end_s"] == pytest.approx(2.0 + 1 / 30, abs=1e-5)

    # Cache files must never hold the raw matched secret text.
    cache_files = list((cache_root / "screen-text").glob("*.json"))
    assert len(cache_files) == 1
    raw_cache = cache_files[0].read_text(encoding="utf-8")
    assert secret not in raw_cache
    assert "API_KEY" not in raw_cache

    # Changing the file content invalidates the cache.
    clip.write_bytes(b"updated-video-content")
    third = detect_source(clip, start_s=1.0, end_s=3.0)
    assert len(calls) == 2
    assert third[0]["id"] != first[0]["id"]

    # Changing VERSION invalidates the cache.
    monkeypatch.setattr(regions, "VERSION", regions.VERSION + 1)
    fourth = detect_source(clip, start_s=1.0, end_s=3.0)
    assert len(calls) == 3
    assert fourth == third

    # Still image yields None start/end times.
    still_regions = detect_source(still, start_s=0.0, end_s=None)
    assert len(still_regions) == 1
    assert still_regions[0]["start_s"] is None
    assert still_regions[0]["end_s"] is None

    # Frame-range mode uses its own cache key distinct from time mode and other frame ranges.
    calls_before_frames = len(calls)
    by_frames = detect_source(clip, frames=(30, 90))
    by_frames_cached = detect_source(clip, frames=(30, 90))
    assert by_frames == by_frames_cached
    assert len(calls) == calls_before_frames + 1
    assert calls[-1][3] == (30, 90)
    detect_source(clip, frames=(30, 120))
    assert len(calls) == calls_before_frames + 2
    assert calls[-1][3] == (30, 120)


def test_plan_load_save_and_strict_validation(tmp_path: Path) -> None:
    root = _write_project(tmp_path / "proj")
    assert load_plan(root) == {"schema": PLAN_SCHEMA, "added": [], "dropped": []}

    valid_plan = {
        "schema": PLAN_SCHEMA,
        "added": [{"id": "add-1", "start_s": 1.0, "end_s": 3.5, "box": [10, 20, 100, 40]}],
        "dropped": [{"id": "sb-0123abcd", "text_sha256": "f" * 64}],
    }
    saved = save_plan(root, valid_plan)
    assert saved == valid_plan
    assert load_plan(root) == valid_plan
    assert (root / PLAN_FILE).is_file()

    # Dropped entry with also_sha256 is validated, canonicalized, and omitted when empty.
    with_also = save_plan(
        root,
        {
            "schema": PLAN_SCHEMA,
            "added": [],
            "dropped": [
                {
                    "id": "sb-0123abcd",
                    "text_sha256": "f" * 64,
                    "also_sha256": ["b" * 64, "a" * 64, "b" * 64, "f" * 64],
                },
                {
                    "id": "sb-89abcdef",
                    "text_sha256": "e" * 64,
                    "also_sha256": [],
                },
            ],
        },
    )
    assert with_also["dropped"] == [
        {"id": "sb-0123abcd", "text_sha256": "f" * 64, "also_sha256": ["a" * 64, "b" * 64]},
        {"id": "sb-89abcdef", "text_sha256": "e" * 64},
    ]
    assert regions.dropped_hashes(with_also) == frozenset(
        {"f" * 64, "a" * 64, "b" * 64, "e" * 64}
    )

    # Corrupt JSON fails naming the file.
    (root / PLAN_FILE).write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValidationError) as caught:
        load_plan(root)
    assert PLAN_FILE in caught.value.parameter

    bad_cases: list[tuple[dict[str, Any], str]] = [
        ({**valid_plan, "schema": "yap-studio/wrong@1"}, "schema"),
        ({**valid_plan, "extra": 1}, "extra"),
        ({**valid_plan, "added": "nope"}, "added"),
        ({**valid_plan, "dropped": {}}, "dropped"),
        (
            {
                **valid_plan,
                "added": [{"id": "add-0", "start_s": 0, "end_s": 1, "box": [0, 0, 10, 10]}],
            },
            "added[0].id",
        ),
        (
            {
                **valid_plan,
                "added": [
                    {"id": "add-1", "start_s": 0, "end_s": 1, "box": [0, 0, 10, 10]},
                    {"id": "add-1", "start_s": 2, "end_s": 3, "box": [0, 0, 10, 10]},
                ],
            },
            "added[1].id",
        ),
        (
            {
                **valid_plan,
                "added": [{"id": "add-1", "start_s": -1, "end_s": 1, "box": [0, 0, 10, 10]}],
            },
            "added[0].start_s",
        ),
        (
            {
                **valid_plan,
                "added": [{"id": "add-1", "start_s": 2, "end_s": 2, "box": [0, 0, 10, 10]}],
            },
            "added[0].end_s",
        ),
        (
            {
                **valid_plan,
                "added": [{"id": "add-1", "start_s": 0, "end_s": 1, "box": [0, 0, 7, 10]}],
            },
            "added[0].box",
        ),
        (
            {
                **valid_plan,
                "added": [{"id": "add-1", "start_s": 0, "end_s": 1, "box": [True, 0, 10, 10]}],
            },
            "added[0].box",
        ),
        (
            {**valid_plan, "dropped": [{"id": "bad-id", "text_sha256": "a" * 64}]},
            "dropped[0].id",
        ),
        (
            {**valid_plan, "dropped": [{"id": "sb-0123abcd", "text_sha256": "not-hex"}]},
            "dropped[0].text_sha256",
        ),
        (
            {
                **valid_plan,
                "dropped": [
                    {"id": "sb-0123abcd", "text_sha256": "a" * 64},
                    {"id": "sb-0123abcd", "text_sha256": "b" * 64},
                ],
            },
            "dropped[1].id",
        ),
        (
            {
                **valid_plan,
                "dropped": [
                    {"id": "sb-0123abcd", "text_sha256": "a" * 64, "also_sha256": "b" * 64}
                ],
            },
            "dropped[0].also_sha256",
        ),
        (
            {
                **valid_plan,
                "dropped": [
                    {"id": "sb-0123abcd", "text_sha256": "a" * 64, "also_sha256": ["not-hex"]}
                ],
            },
            "dropped[0].also_sha256",
        ),
    ]
    for bad_plan, expected_field in bad_cases:
        (root / PLAN_FILE).write_text(json.dumps(bad_plan), encoding="utf-8")
        with pytest.raises(ValidationError) as err:
            load_plan(root)
        assert err.value.parameter == expected_field


def test_picture_regions_unavailable_returns_measured_false(tmp_path: Path) -> None:
    root = _write_project(tmp_path / "proj", video_type="screen_recording")
    added_entry = {"id": "add-1", "start_s": 0.5, "end_s": 2.0, "box": [20, 30, 100, 40]}
    save_plan(root, {"schema": PLAN_SCHEMA, "added": [added_entry], "dropped": []})
    timeline = ResolvedTimeline((), (), (), 120, 0)

    # Default conftest fixture patches reader.unavailable_reason().
    result = picture_regions(root, timeline, cut=root / "cut/cut.mp4")
    assert result == {
        "measured": False,
        "reason": "screen text is not read in tests",
        "regions": [],
        "added": [added_entry],
        "dropped": [],
    }


def test_picture_regions_scans_sources_respects_video_type_and_skips_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    root = _write_project(tmp_path / "proj", video_type="screen_recording")
    cut = root / "cut/cut.mp4"
    cut.parent.mkdir(parents=True, exist_ok=True)
    cut.write_bytes(b"cut-video")
    rel_vid = root / "broll/screencast-demo.mp4"
    rel_vid.parent.mkdir(parents=True, exist_ok=True)
    rel_vid.write_bytes(b"insert-video")
    abs_img = tmp_path / "retained/slide.png"
    abs_img.parent.mkdir(parents=True, exist_ok=True)
    abs_img.write_bytes(b"overlay-image")

    cut_secret = _fake_key("c")
    vid_secret = _fake_key("v")
    img_secret = _fake_key("i")

    seen_calls: list[tuple[str, float, float | None]] = []

    def fake_read_video(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5
    ) -> list[tuple[float, ImageText]]:
        del every
        p = Path(path)
        seen_calls.append((p.name, start_s, end_s))
        if p.name == "cut.mp4":
            line = TextLine(cut_secret, 0.99, (0.1, 0.1, 0.4, 0.04))
            return [(1.0, ImageText(1080, 1920, (line,)))]
        if p.name == "screencast-demo.mp4":
            line = TextLine(vid_secret, 0.99, (0.2, 0.2, 0.3, 0.05))
            return [(3.0, ImageText(1920, 1080, (line,)))]
        if p.name == "slide.png":
            line = TextLine(img_secret, 0.99, (0.1, 0.5, 0.5, 0.06))
            return [(0.0, ImageText(1200, 800, (line,)))]
        return []

    monkeypatch.setattr(reader, "read_video", fake_read_video)

    elements = (
        _media_element(
            "ins-1",
            "insert",
            "broll/screencast-demo.mp4",
            start_frame=60,
            end_frame=120,
            in_s=2.0,
            speed=1.5,
        ),
        _media_element("ovl-1", "overlay", abs_img, start_frame=120, end_frame=180),
        ResolvedElement("tit-1", "title", "agent", 0, 60, "front", {"lines": ["Hello"]}),
    )
    timeline = ResolvedTimeline(elements, (), (), 240, 0)

    first = picture_regions(root, timeline, cut=cut)
    assert first["measured"] is True
    assert first["reason"] is None
    assert [r.source for r in first["regions"]] == ["cut", "ins-1", "ovl-1"]
    assert all(isinstance(r, Region) for r in first["regions"])
    # Used windows: cut whole, ins-1 [2.0, 2.0 + 2*1.5 = 5.0], ovl-1 still whole.
    assert seen_calls == [
        ("cut.mp4", 0.0, None),
        ("screencast-demo.mp4", 2.0, 5.0),
        ("slide.png", 0.0, None),
    ]

    # Drop cut region by id, and overlay region by text_sha256 (with a different id).
    cut_region, ins_region, img_region = first["regions"]
    save_plan(
        root,
        {
            "schema": PLAN_SCHEMA,
            "added": [],
            "dropped": [
                {"id": cut_region.id, "text_sha256": "0" * 64},
                {"id": "sb-deadbeef", "text_sha256": img_region.text_sha256},
            ],
        },
    )
    filtered = picture_regions(root, timeline, cut=cut)
    assert [r.id for r in filtered["regions"]] == [ins_region.id]
    assert filtered["dropped"] == [cut_region.id, img_region.id]

    # When video_type is not screen_recording, the cut is skipped.
    _write_project(root, video_type="talking_head")
    save_plan(root, {"schema": PLAN_SCHEMA, "added": [], "dropped": []})
    talking = picture_regions(root, timeline, cut=cut)
    assert [r.source for r in talking["regions"]] == ["ins-1", "ovl-1"]


def test_picture_regions_two_secrets_same_line_dropping_one_keeps_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    root = _write_project(tmp_path / "proj", video_type="screen_recording")
    cut = root / "cut/cut.mp4"
    cut.parent.mkdir(parents=True, exist_ok=True)
    cut.write_bytes(b"two-secret-cut")

    secret_a = _fake_key("a")
    secret_b = _fake_key("b")
    line = TextLine(f"{secret_a} {secret_b}", 0.99, (0.1, 0.2, 0.6, 0.05))
    empty = ImageText(1280, 720, ())

    monkeypatch.setattr(
        reader,
        "read_video",
        lambda *_a, **_kw: [
            (0.0, empty),
            (0.5, ImageText(1280, 720, (line,))),
            (1.0, ImageText(1280, 720, (line,))),
            (1.5, empty),
        ],
    )
    timeline = ResolvedTimeline((), (), (), 120, 0)
    monkeypatch.setattr(
        "yap_studio.project.status.ProjectContext.resolved_timeline",
        lambda self, **kwargs: timeline,
    )

    initial = picture_regions(root, timeline, cut=cut)
    assert len(initial["regions"]) == 2
    by_hash = {region.text_sha256: region for region in initial["regions"]}
    assert set(by_hash) == {patterns.text_sha256(secret_a), patterns.text_sha256(secret_b)}
    region_a = by_hash[patterns.text_sha256(secret_a)]
    region_b = by_hash[patterns.text_sha256(secret_b)]
    assert region_a.id != region_b.id

    blur_drop(str(root), region_a.id)
    after = picture_regions(root, timeline, cut=cut)
    assert [region.id for region in after["regions"]] == [region_b.id]
    assert after["dropped"] == [region_a.id]

    listed = blur_list(str(root))
    dropped_by_id = {item["id"]: item["dropped"] for item in listed["regions"]}
    assert dropped_by_id == {region_a.id: True, region_b.id: False}


def test_blur_list_add_and_drop_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    root = _write_project(tmp_path / "proj", video_type="screen_recording", shape="vertical")
    cut = root / "cut/cut.mp4"
    cut.parent.mkdir(parents=True, exist_ok=True)
    cut.write_bytes(b"cut-video")
    clip = root / "broll/screencast-clip.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"broll-video")
    still = root / "broll/page.png"
    still.write_bytes(b"broll-image")

    cut_secret = _fake_key("x")
    clip_secret = _fake_key("y")
    still_secret = _fake_key("z")

    def fake_read_video(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5
    ) -> list[tuple[float, ImageText]]:
        del start_s, end_s, every
        name = Path(path).name
        if name == "cut.mp4":
            line = TextLine(cut_secret, 0.99, (0.1, 0.1, 0.3, 0.04))
            return [
                (0.0, ImageText(1080, 1920, ())),
                (1.0, ImageText(1080, 1920, (line,))),
                (1.5, ImageText(1080, 1920, ())),
            ]
        if name == "screencast-clip.mp4":
            # Clip is used at [10.0, 16.0] with speed=2.0 on output [3.0, 6.0].
            # Match at t=10.0 holds to t=11.0; padded by 1/30 s -> mapped to output [3.0, ~3.5167].
            line = TextLine(clip_secret, 0.99, (0.2, 0.2, 0.3, 0.05))
            return [
                (10.0, ImageText(1920, 1080, (line,))),
                (11.0, ImageText(1920, 1080, ())),
            ]
        if name == "page.png":
            line = TextLine(still_secret, 0.99, (0.1, 0.2, 0.4, 0.05))
            return [(0.0, ImageText(1000, 1000, (line,)))]
        return []

    monkeypatch.setattr(reader, "read_video", fake_read_video)

    timeline = ResolvedTimeline(
        elements=(
            _media_element(
                "ins-1",
                "insert",
                "broll/screencast-clip.mp4",
                start_frame=90,
                end_frame=180,
                in_s=10.0,
                speed=2.0,
            ),
            _media_element("bg-1", "background", "broll/page.png", start_frame=180, end_frame=240),
        ),
        findings=(),
        snapped_anchors=(),
        total_frames=300,
        end_hold_frames=0,
    )
    monkeypatch.setattr(
        "yap_studio.project.status.ProjectContext.resolved_timeline",
        lambda self, **kwargs: timeline,
    )

    listed = blur_list(str(root))
    assert listed["measured"] is True
    assert listed["reason"] is None
    assert listed["added"] == []
    by_source = {item["source"]: item for item in listed["regions"]}
    assert set(by_source) == {"cut", "ins-1", "bg-1"}
    assert by_source["cut"]["video_s"] == pytest.approx([1.0 - 1 / 30, 1.5 + 1 / 30], abs=1e-5)
    assert by_source["ins-1"]["video_s"] == pytest.approx(
        [3.0, 3.0 + (1.0 + 1 / 30) / 2.0], abs=1e-5
    )
    assert by_source["bg-1"]["video_s"] == [6.0, 8.0]
    assert all(item["dropped"] is False for item in listed["regions"])

    # Add two manual blur boxes and verify next hint & monotonic ids.
    expected_next = f"Run yap-studio run {shlex.quote(str(root))} to render with the change."
    added1 = blur_add(str(root), 1.0, 3.0, 100, 200, 300, 80)
    assert added1["next"] == expected_next
    assert added1["added"] == [
        {"id": "add-1", "start_s": 1.0, "end_s": 3.0, "box": [100, 200, 300, 80]}
    ]
    added2 = blur_add(str(root), 4.0, 5.5, 0, 0, 1080, 1920)
    assert [item["id"] for item in added2["added"]] == ["add-1", "add-2"]

    # Drop add-1; next add gets add-3 (no id reuse collision).
    dropped_add = blur_drop(str(root), "add-1")
    assert dropped_add["next"] == expected_next
    assert [item["id"] for item in dropped_add["added"]] == ["add-2"]
    added3 = blur_add(str(root), 0.0, 1.0, 10, 10, 8, 8)
    assert [item["id"] for item in added3["added"]] == ["add-2", "add-3"]

    # Drop a detected region by sb- id; records {id, text_sha256} and marks dropped=True.
    target = by_source["cut"]
    dropped_sb = blur_drop(str(root), target["id"])
    assert dropped_sb["next"] == expected_next
    assert dropped_sb["dropped"] == [
        {"id": target["id"], "text_sha256": target["text_sha256"]}
    ]
    # Dropping the same sb- id a second time is idempotent.
    dropped_again = blur_drop(str(root), target["id"])
    assert len(dropped_again["dropped"]) == 1

    listed_after = blur_list(str(root))
    by_source_after = {item["source"]: item for item in listed_after["regions"]}
    assert by_source_after["cut"]["dropped"] is True
    assert by_source_after["ins-1"]["dropped"] is False
    assert [item["id"] for item in listed_after["added"]] == ["add-2", "add-3"]

    # Unknown ids raise ValidationError.
    for unknown in ("add-99", "sb-00000000", "other", ""):
        with pytest.raises(ValidationError) as err:
            blur_drop(str(root), unknown)
        assert err.value.parameter == "id"


def test_blur_add_validation_for_vertical_and_horizontal_canvas(tmp_path: Path) -> None:
    vert = _write_project(tmp_path / "vert", shape="vertical")
    horiz = _write_project(tmp_path / "horiz", shape="horizontal")

    bad_vertical = [
        (-0.1, 1.0, 0, 0, 10, 10, "start_s"),
        (float("nan"), 1.0, 0, 0, 10, 10, "start_s"),
        (2.0, 2.0, 0, 0, 10, 10, "end_s"),
        (3.0, 2.0, 0, 0, 10, 10, "end_s"),
        (0.0, 1.0, -1, 0, 10, 10, "x"),
        (0.0, 1.0, 0, -1, 10, 10, "y"),
        (0.0, 1.0, 0, 0, 7, 10, "width"),
        (0.0, 1.0, 0, 0, 10, 7, "height"),
        (0.0, 1.0, True, 0, 10, 10, "x"),
        (0.0, 1.0, 1075, 0, 8, 10, "width"),
        (0.0, 1.0, 0, 1915, 10, 8, "height"),
    ]
    for start_s, end_s, x, y, w, h, field in bad_vertical:
        with pytest.raises(ValidationError) as err:
            blur_add(str(vert), start_s, end_s, x, y, w, h)
        assert err.value.parameter == field

    # Horizontal canvas is 1920x1080: x=1500+200 fits, y=1000+100 overflows.
    ok = blur_add(str(horiz), 0.0, 1.0, 1500, 900, 200, 100)
    assert ok["added"][0]["box"] == [1500, 900, 200, 100]
    with pytest.raises(ValidationError) as err:
        blur_add(str(horiz), 0.0, 1.0, 0, 1000, 100, 100)
    assert err.value.parameter == "height"

    with pytest.raises(InputError):
        blur_add(str(tmp_path / "missing-project"), 0.0, 1.0, 0, 0, 10, 10)


def test_operations_are_registry_ready_and_imports_stay_light() -> None:
    for name, fn in (
        ("blur_list", blur_list),
        ("blur_add", blur_add),
        ("blur_drop", blur_drop),
    ):
        op = Op(name, fn, summary=name, side_effects="test")
        schema = op.input_schema()
        assert schema["type"] == "object"
        assert "project" in schema["properties"]

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import yap_studio.screen_blur.regions\n"
            "for forbidden in ('numpy', 'yap_studio.stages', 'yap_studio.feedback', "
            "'yap_studio.project'):\n"
            "    assert forbidden not in sys.modules, forbidden\n",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def _write_catalog(config_root: Path, entries: list[tuple[str, str, int]]) -> None:
    """Write a validated media catalog with (sha256, media_type, size) video entries."""
    assets = config_root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    items = [
        {
            "id": f"m{idx}",
            "sha256": digest,
            "bytes": size,
            "kind": "video",
            "media_type": media_type,
            "media_type_by": "agent",
            "format": "mov,mp4",
            "codec": "h264",
            "width": 1920,
            "height": 1080,
            "rotation": 0,
            "orientation": "horizontal",
            "duration_s": 5.0,
            "fps": "30/1",
            "variable_frame_rate": False,
            "color_transfer": "bt709",
            "hdr": None,
            "has_audio": False,
            "camera": None,
            "provenance": {"kind": "own", "source": None, "license": None, "url": None},
            "locations": [],
            "added_at": "2026-01-01T00:00:00Z",
            "description": None,
            "decisions": [],
            "next_decision": 1,
            "sheet": None,
            "speech": None,
        }
        for idx, (digest, media_type, size) in enumerate(entries, 1)
    ]
    (assets / "catalog.json").write_text(
        json.dumps(
            {
                "schema": "yap-studio/media-catalog@1",
                "next_id": len(items) + 1,
                "items": items,
                "index": {},
            }
        ),
        encoding="utf-8",
    )


def test_detection_and_screen_ranges_read_all_picture_elements_regardless_of_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not hasattr(regions, "is_screen_media")
    assert not hasattr(regions, "_catalog_media_types")

    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    root = _write_project(tmp_path / "proj", video_type="talking_head")
    cut = root / "cut/cut.mp4"
    cut.parent.mkdir(parents=True, exist_ok=True)
    cut.write_bytes(b"cut-video")

    broll = root / "broll"
    broll.mkdir()
    unknown_cam_name = broll / "IMG_1234.mov"
    unknown_cam_name.write_bytes(b"uncataloged-video-bytes")
    catalog_sr = broll / "opaque_name.mp4"
    catalog_sr.write_bytes(b"catalog-screen-recording-bytes")
    catalog_clip = broll / "demo.mp4"
    catalog_clip.write_bytes(b"catalog-clip-screen-recording-bytes")
    still = broll / "slide.png"
    still.write_bytes(b"still-image-bytes")

    catalog_sr_bytes = catalog_sr.read_bytes()
    catalog_clip_bytes = catalog_clip.read_bytes()
    _write_catalog(
        tmp_path / "config",
        [
            (
                hashlib.sha256(catalog_sr_bytes).hexdigest(),
                "screen_recording",
                len(catalog_sr_bytes),
            ),
            (
                hashlib.sha256(catalog_clip_bytes).hexdigest(),
                "clip",
                len(catalog_clip_bytes),
            ),
        ],
    )

    secret_clip = _fake_key("0")
    secret_cat = _fake_key("1")
    secret_unknown = _fake_key("2")
    secret_still = _fake_key("3")
    seen_files: list[str] = []

    def fake_read_video(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5
    ) -> list[tuple[float, ImageText]]:
        del start_s, end_s, every
        name = Path(path).name
        seen_files.append(name)
        if name == "demo.mp4":
            line = TextLine(secret_clip, 0.99, (0.1, 0.05, 0.4, 0.05))
            return [(0.5, ImageText(1280, 720, (line,)))]
        if name == "opaque_name.mp4":
            line = TextLine(secret_cat, 0.99, (0.1, 0.1, 0.4, 0.05))
            return [(0.5, ImageText(1280, 720, (line,)))]
        if name == "IMG_1234.mov":
            line = TextLine(secret_unknown, 0.99, (0.1, 0.2, 0.4, 0.05))
            return [(0.5, ImageText(1280, 720, (line,)))]
        if name == "slide.png":
            line = TextLine(secret_still, 0.99, (0.1, 0.3, 0.4, 0.05))
            return [(0.0, ImageText(1280, 720, (line,)))]
        pytest.fail(f"talking-head cut should not be read: {name}")

    monkeypatch.setattr(reader, "read_video", fake_read_video)

    timeline = ResolvedTimeline(
        elements=(
            _media_element(
                "ins-cat-clip",
                "insert",
                "broll/demo.mp4",
                start_frame=0,
                end_frame=60,
            ),
            _media_element(
                "ins-unknown",
                "insert",
                "broll/IMG_1234.mov",
                start_frame=180,
                end_frame=240,
            ),
            _media_element(
                "ins-cat", "insert", "broll/opaque_name.mp4", start_frame=60, end_frame=120
            ),
            _media_element(
                "ovl-still", "overlay", "broll/slide.png", start_frame=90, end_frame=150
            ),
        ),
        findings=(),
        snapped_anchors=(),
        total_frames=300,
        end_hold_frames=0,
    )

    # Every insert/overlay/background is included regardless of catalog media_type:
    # [0, 2), [2, 4), and [3, 5) merge into (0.0, 5.0), sorted before (6.0, 8.0).
    assert screen_ranges(root, timeline) == [(0.0, 5.0), (6.0, 8.0)]

    detected = picture_regions(root, timeline, cut=cut)
    assert detected["measured"] is True
    assert seen_files == ["demo.mp4", "IMG_1234.mov", "opaque_name.mp4", "slide.png"]
    assert [r.source for r in detected["regions"]] == [
        "ins-cat-clip",
        "ins-unknown",
        "ins-cat",
        "ovl-still",
    ]

    # A talking-head timeline with no insert/overlay/background has no screen ranges.
    talking_only = ResolvedTimeline(
        elements=(
            ResolvedElement(
                id="zoom-1",
                kind="zoom",
                lane="agent",
                start_frame=0,
                end_frame=60,
                layer="base",
                payload={"move": "punch"},
            ),
        ),
        findings=(),
        snapped_anchors=(),
        total_frames=120,
        end_hold_frames=0,
    )
    assert screen_ranges(root, talking_only) == []

    # screen_recording project covers the whole video (including end hold).
    _write_project(root, video_type="screen_recording")
    sr_timeline = ResolvedTimeline((), (), (), total_frames=180, end_hold_frames=30)
    assert screen_ranges(root, sr_timeline) == [(0.0, 7.0)]


def test_edge_token_spans_finds_token_fragments_and_ignores_benign_text() -> None:
    fragment = "C3d4E5f6" + "G7h8I9j0" + "K1l2M3n"
    assert len(fragment) == 23
    assert patterns.find_secrets(fragment) == []
    assert patterns.edge_token_spans(fragment) == [(0, 23)]
    assert patterns.edge_token_spans(f"  {fragment}  ") == [(2, 25)]

    # Ordinary words, paths, short runs, and low-entropy strings are ignored.
    assert patterns.edge_token_spans("internationalization configuration_value") == []
    assert patterns.edge_token_spans("hello world 1234567890") == []
    assert patterns.edge_token_spans("/var/data/Documents/file2026") == []
    assert patterns.edge_token_spans("src/yap_studio/v2/report") == []
    assert patterns.edge_token_spans("foo/bar/baz/qux123") == []
    assert patterns.edge_token_spans("A1b2C3d4E5f6G7h") == []
    assert patterns.edge_token_spans("a1111111111111111111") == []


def test_screen_recording_reads_take_before_crop_maps_box_and_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yap_studio import ffmpeg

    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    root = tmp_path / "sr-proj"
    (root / "takes").mkdir(parents=True)
    (root / "cut").mkdir(parents=True)

    take = root / "takes/t1.mov"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=1920x1080:r=30:d=5",
            "-frames:v",
            "150",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(take),
        ],
        timeout_s=30,
    )
    cut = root / "cut/cut.mp4"
    cut.write_bytes(b"cut-video-placeholder")

    project = Project(
        name="demo",
        takes=(Take(id="t1", path="takes/t1.mov", crop_x=0.5),),
        video_type="screen_recording",
        shape="vertical",
    )
    (root / "project.json").write_text(
        json.dumps(project.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    # Piece 1: source [0, 1] -> output [0, 1] (out_f0=0, 30 frames).
    # Piece 2: source [2, 5] -> output [1, 4] (src_f0=60, out_f0=30, 90 frames).
    (root / "cut/spans.json").write_text(
        json.dumps(
            {
                "sources": {"t1": "../takes/t1.mov"},
                "fps": "30/1",
                "segments": [
                    {"source": "t1", "start": "0", "end": "1"},
                    {"source": "t1", "start": "2", "end": "5"},
                ],
            }
        ),
        encoding="utf-8",
    )

    secret = "s" + "k-test-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    crossing_line = TextLine(
        f"API_KEY={secret}",
        0.99,
        (120 / 1920, 300 / 1080, 900 / 1920, 44 / 1080),
    )
    offscreen_line = TextLine(
        f"SECRET={secret}",
        0.99,
        (10 / 1920, 100 / 1080, 150 / 1920, 40 / 1080),
    )
    calls: list[tuple[Path, float, float | None, tuple[int, int] | None]] = []

    def fake_read_video(
        path: Path | str,
        *,
        start_s: float = 0.0,
        end_s: float | None = None,
        every: float = 0.5,
        frames: tuple[int, int] | None = None,
    ) -> list[tuple[float, ImageText]]:
        del every
        p = Path(path).resolve()
        calls.append((p, start_s, end_s, frames))
        if p == take.resolve():
            if frames == (0, 30):
                return [
                    (0.0, ImageText(1920, 1080, (offscreen_line,))),
                    (0.5, ImageText(1920, 1080, ())),
                ]
            return [
                (2.0, ImageText(1920, 1080, ())),
                (2.5, ImageText(1920, 1080, (crossing_line, offscreen_line))),
                (3.0, ImageText(1920, 1080, (crossing_line,))),
                (3.5, ImageText(1920, 1080, (crossing_line,))),
                (4.0, ImageText(1920, 1080, ())),
            ]
        return [(start_s, ImageText(1080, 1920, ()))]

    monkeypatch.setattr(reader, "read_video", fake_read_video)

    timeline = ResolvedTimeline((), (), (), 120, 0)
    result = picture_regions(root, timeline, cut=cut)
    assert result["measured"] is True
    assert calls[:2] == [
        (take.resolve(), 0.0, None, (0, 30)),
        (take.resolve(), 0.0, None, (60, 150)),
    ]
    # Clipped crossing_line also reads its source frames and cut window to link visible_sha256.
    assert len(calls) == 4
    assert calls[2] == (take.resolve(), 0.0, None, (74, 121))
    assert calls[3][0] == cut.resolve()
    assert calls[3][1] == pytest.approx(1.5 - 1 / 30, abs=1e-5)
    assert calls[3][2] == pytest.approx(3.0 + 1 / 30, abs=1e-5)
    assert calls[3][3] is None

    # Offscreen line is dropped; crossing line is mapped and clipped to [0, 1080] x [0, 1920].
    assert len(result["regions"]) == 1
    region = result["regions"][0]
    assert region.source == "cut"
    assert region.kind == "assignment"

    # Expected box math: pad = max(6.0, 0.3 * 44) = 13.2 in source px.
    scale = 1920 / 1080
    x0 = (1920 * scale - 1080) * 0.5
    pad = 13.2
    expected_right_px = (120 + 900 + pad) * scale - x0
    expected_top_px = (300 - pad) * scale
    expected_bottom_px = (300 + 44 + pad) * scale
    assert region.box[0] == 0.0
    assert region.box[1] == pytest.approx(expected_top_px / 1920, abs=1e-6)
    assert region.box[2] == pytest.approx(expected_right_px / 1080, abs=1e-6)
    assert region.box[3] == pytest.approx((expected_bottom_px - expected_top_px) / 1920, abs=1e-6)

    # Expected times: source [2.5 - 1/30, 4.0 + 1/30] mapped with src_f0=60, out_f0=30 -> -1.0 s.
    assert region.start_s == pytest.approx(1.5 - 1 / 30, abs=1e-5)
    assert region.end_s == pytest.approx(3.0 + 1 / 30, abs=1e-5)

    # Mismatched timeline frame count falls back to reading cut.mp4.
    calls.clear()
    fallback = picture_regions(root, ResolvedTimeline((), (), (), 90, 0), cut=cut)
    assert fallback["measured"] is True
    assert calls == [(cut.resolve(), 0.0, None, None)]


def _mean_gray_luma(path: Path) -> float:
    from yap_studio import ffmpeg

    raw = ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            "scale=1:1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        timeout_s=30,
        binary=True,
    ).stdout
    assert len(raw) == 1
    return float(raw[0])


def test_vfr_take_frame_before_cut_start_selected_by_fps30_is_scanned_and_blurred(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yap_studio import ffmpeg

    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    root = tmp_path / "vfr-proj"
    (root / "takes").mkdir(parents=True)
    (root / "cut").mkdir(parents=True)

    # Build a real VFR take where frame 2 (black) sits at t = 0.990 s (< 1.0 s = src_f0/30),
    # while fps=30:round=near assigns it to conformed frame 30 (t = 1.000 s). Frame 3 (white)
    # sits at t = 1.040 s -> conformed frame 31, so only conformed frame 30 is black.
    take = root / "takes/t1.mp4"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=320x180:r=1:d=6",
            "-vf",
            (
                "drawbox=x=0:y=0:w=iw:h=ih:c=black:t=fill:enable='eq(n,2)',"
                "settb=1/1000,"
                "setpts='if(eq(N,0),0,if(eq(N,1),500,if(eq(N,2),990,"
                "if(eq(N,3),1040,if(eq(N,4),2000,2500)))))'"
            ),
            "-fps_mode",
            "vfr",
            "-enc_time_base",
            "1/1000",
            "-video_track_timescale",
            "1000",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(take),
        ],
        timeout_s=30,
    )
    cut = root / "cut/cut.mp4"
    cut.write_bytes(b"cut-placeholder")

    project = Project(
        name="demo",
        takes=(Take(id="t1", path="takes/t1.mp4", crop_x=0.5),),
        video_type="screen_recording",
        shape="horizontal",
    )
    (root / "project.json").write_text(
        json.dumps(project.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    # Piece 1: source [0, 0.5] -> out [0, 15). Piece 2: source [1, 2] -> out [15, 45).
    (root / "cut/spans.json").write_text(
        json.dumps(
            {
                "sources": {"t1": "../takes/t1.mp4"},
                "fps": "30/1",
                "segments": [
                    {"source": "t1", "start": "0", "end": "0.5"},
                    {"source": "t1", "start": "1", "end": "2"},
                ],
            }
        ),
        encoding="utf-8",
    )

    secret = _fake_key("v")
    secret_line = TextLine(f"API_KEY={secret}", 0.99, (0.2, 0.3, 0.5, 0.1))

    def fake_read_images(image_paths: list[Path]) -> list[ImageText]:
        out: list[ImageText] = []
        for frame_path in image_paths:
            luma = _mean_gray_luma(frame_path)
            lines = (secret_line,) if luma < 80.0 else ()
            out.append(ImageText(320, 180, lines))
        return out

    monkeypatch.setattr(reader, "read_images", fake_read_images)

    timeline = ResolvedTimeline((), (), (), 45, 0)
    result = picture_regions(root, timeline, cut=cut)
    assert result["measured"] is True
    assert len(result["regions"]) == 1
    region = result["regions"][0]
    assert region.source == "cut"
    assert region.kind == "assignment"
    # Piece 2 starts at out_f0 = 15 (0.5 s); the secret on conformed frame 30 starts there.
    assert region.start_s == pytest.approx(15 / 30, abs=1e-5)
    assert region.end_s is not None and region.end_s > 15 / 30


def test_match_frames_allowed_regular_hit_does_not_hide_separate_edge_fragment() -> None:
    regular = _fake_key("r")
    fragment = "C3d4E5f6" + "G7h8I9j0" + "K1l2M3n"
    assert patterns.find_secrets(fragment) == []
    assert patterns.edge_token_spans(fragment) == [(0, len(fragment))]

    edge_line = TextLine(f"API_KEY={regular} {fragment}", 0.99, (0.0, 0.3, 0.8, 0.04))
    frames = [(0.5, ImageText(1080, 1920, (edge_line,)))]

    for allowed_hash in (patterns.text_sha256(f"API_KEY={regular}"), patterns.text_sha256(regular)):
        matched = regions.match_frames(frames, allowed=frozenset({allowed_hash}))
        assert len(matched) == 1
        _, line_hits = matched[0]
        assert len(line_hits) == 1
        kind, digest, _ = line_hits[0]
        assert kind == "edge_fragment"
        assert digest == patterns.text_sha256(fragment)


def test_blur_drop_cropped_region_records_also_sha256_and_passes_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import synth

    from yap_studio import ffmpeg
    from yap_studio.verify import _verify, verify

    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    root = tmp_path / "cropped-drop-proj"
    (root / "takes").mkdir(parents=True)
    (root / "cut").mkdir(parents=True)
    (root / "final").mkdir(parents=True)

    take = root / "takes/t1.mov"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=1920x1080:r=30:d=3",
            "-frames:v",
            "90",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(take),
        ],
        timeout_s=30,
    )
    cut = root / "cut/cut.mp4"
    cut.write_bytes(b"cropped-cut-video")
    final_video = synth.calib_source(root / "final/demo.mov", seconds=2, size="160x90")

    project = Project(
        name="demo",
        takes=(Take(id="t1", path="takes/t1.mov", crop_x=0.5),),
        video_type="screen_recording",
        shape="vertical",
    )
    (root / "project.json").write_text(
        json.dumps(project.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    (root / "cut/spans.json").write_text(
        json.dumps(
            {
                "sources": {"t1": "../takes/t1.mov"},
                "fps": "30/1",
                "segments": [{"source": "t1", "start": "0", "end": "3"}],
            }
        ),
        encoding="utf-8",
    )

    secret = "s" + "k-test-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    full_text = f"API_KEY={secret}"
    visible_fragment = "E5f6G7h8" + "I9j0K1l2" + "M3n4"
    adjacent_secret = _fake_key("q")
    adjacent_text = f"API_KEY={adjacent_secret}"
    unrelated_fragment = "Z9y8X7w6" + "V5u4T3s2" + "R1q0"
    assert patterns.find_secrets(visible_fragment) == []
    assert patterns.edge_token_spans(visible_fragment) == [(0, len(visible_fragment))]

    # Full line crosses left crop edge in 1920x1080 -> mapped to x=0..0.62, y=0.266..0.331 in cut.
    take_line = TextLine(full_text, 0.99, (120 / 1920, 300 / 1080, 900 / 1920, 44 / 1080))
    # Visible cropped tail sits on the same row; adjacent_line is directly below on its own row
    # (padded box y=0.318..0.382 touches mapped box y=0.266..0.331 without same-row overlap).
    cut_fragment_line = TextLine(visible_fragment, 0.99, (0.0, 0.28, 0.45, 0.04))
    cut_adjacent_line = TextLine(adjacent_text, 0.99, (0.0, 0.33, 0.50, 0.04))
    cut_unrelated_line = TextLine(unrelated_fragment, 0.99, (0.0, 0.80, 0.45, 0.04))
    both_lines_video = synth.calib_source(root / "final/demo-both.mov", seconds=2, size="160x90")

    def fake_read_video(
        path: Path | str,
        *,
        start_s: float = 0.0,
        end_s: float | None = None,
        every: float = 0.5,
        frames: tuple[int, int] | None = None,
    ) -> list[tuple[float, ImageText]]:
        del end_s, every, frames
        p = Path(path).resolve()
        if p == take.resolve():
            return [
                (0.0, ImageText(1920, 1080, ())),
                (1.0, ImageText(1920, 1080, (take_line,))),
                (1.5, ImageText(1920, 1080, (take_line,))),
                (2.0, ImageText(1920, 1080, ())),
            ]
        if p == cut.resolve():
            return [
                (
                    start_s,
                    ImageText(
                        1080, 1920, (cut_fragment_line, cut_adjacent_line, cut_unrelated_line)
                    ),
                ),
            ]
        if p == final_video.resolve():
            return [
                (0.0, ImageText(1080, 1920, ())),
                (1.0, ImageText(1080, 1920, (cut_fragment_line,))),
                (1.5, ImageText(1080, 1920, ())),
            ]
        if p == both_lines_video.resolve():
            return [
                (0.0, ImageText(1080, 1920, ())),
                (1.0, ImageText(1080, 1920, (cut_fragment_line, cut_adjacent_line))),
                (1.5, ImageText(1080, 1920, ())),
            ]
        return []

    monkeypatch.setattr(reader, "read_video", fake_read_video)
    timeline = ResolvedTimeline((), (), (), 90, 0)
    monkeypatch.setattr(
        "yap_studio.project.status.ProjectContext.resolved_timeline",
        lambda self, **kwargs: timeline,
    )

    initial = picture_regions(root, timeline, cut=cut)
    assert len(initial["regions"]) == 1
    region = initial["regions"][0]
    fragment_hash = patterns.text_sha256(visible_fragment)
    adjacent_hash = patterns.text_sha256(adjacent_text)
    # Confirm the adjacent row's padded box actually touches the mapped box vertically,
    # yet its hash is excluded because the vertical overlap is under half the smaller height.
    cut_detected = detect_source(cut, start_s=region.start_s or 0.0, end_s=region.end_s)
    adjacent_box = next(
        item["box"] for item in cut_detected if item["text_sha256"] == adjacent_hash
    )
    assert regions._intersects(
        (
            region.box[0],
            region.box[1],
            region.box[0] + region.box[2],
            region.box[1] + region.box[3],
        ),
        (
            adjacent_box[0],
            adjacent_box[1],
            adjacent_box[0] + adjacent_box[2],
            adjacent_box[1] + adjacent_box[3],
        ),
    )
    assert region.text_sha256 == patterns.text_sha256(full_text)
    assert region.visible_sha256 == (fragment_hash,)
    assert adjacent_hash not in region.visible_sha256

    # Before dropping, verify fails on the visible cropped fragment.
    before_verify = verify(str(final_video), asr="none", loudness="note")
    assert before_verify["checks"]["privacy.secret"]["status"] == "fail"

    # Drop the region -> plan records also_sha256 with the visible fragment hash.
    dropped = blur_drop(str(root), region.id)
    assert dropped["dropped"] == [
        {
            "id": region.id,
            "text_sha256": region.text_sha256,
            "also_sha256": [fragment_hash],
        }
    ]

    # picture_regions lists it as dropped (and drops by visible_sha256 match too).
    after_drop = picture_regions(root, timeline, cut=cut)
    assert after_drop["regions"] == []
    assert after_drop["dropped"] == [region.id]

    # verify passes via project plan discovery (allowed_text=None) AND explicit dropped_hashes.
    plan = load_plan(root)
    assert regions.dropped_hashes(plan) == frozenset({region.text_sha256, fragment_hash})
    via_plan = verify(str(final_video), asr="none", loudness="note")
    assert via_plan["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "pass",
        "reason": None,
    }
    via_explicit = _verify(
        str(final_video),
        asr="none",
        loudness="note",
        screen_text=True,
        allowed_text=regions.dropped_hashes(plan),
    )
    assert via_explicit["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "pass",
        "reason": None,
    }

    # A video showing both the dropped fragment and the adjacent row's real secret still fails.
    both_after_drop = verify(str(both_lines_video), asr="none", loudness="note")
    assert both_after_drop["checks"]["privacy.secret"]["status"] == "fail"
    both_findings = [
        row for row in both_after_drop["findings"] if row["check"] == "privacy.secret"
    ]
    assert len(both_findings) == 1
    assert both_findings[0]["evidence"]["kind"] == "assignment"

    # Dropping by visible_sha256 alone (different id & primary hash) also marks the region dropped.
    save_plan(
        root,
        {
            "schema": PLAN_SCHEMA,
            "added": [],
            "dropped": [{"id": "sb-deadbeef", "text_sha256": fragment_hash}],
        },
    )
    by_visible = picture_regions(root, timeline, cut=cut)
    assert by_visible["regions"] == []
    assert by_visible["dropped"] == [region.id]


def test_screen_recording_webcam_fit_maps_into_letterbox_without_clipping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yap_studio import ffmpeg

    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    root = tmp_path / "webcam-fit-blur"
    (root / "takes").mkdir(parents=True)
    (root / "cut").mkdir(parents=True)

    take = root / "takes/t1.mov"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=1920x1080:r=30:d=2",
            "-frames:v",
            "60",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(take),
        ],
        timeout_s=30,
    )
    cut = root / "cut/cut.mp4"
    cut.write_bytes(b"cut-video-placeholder")

    project_path = root / "project.json"
    webcam_project = Project(
        name="demo",
        takes=(Take(id="t1", path="takes/t1.mov", crop_x=0.5, webcam="takes/cam.mp4"),),
        video_type="screen_recording",
        shape="vertical",
    )
    project_path.write_text(
        json.dumps(webcam_project.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    (root / "cut/spans.json").write_text(
        json.dumps(
            {
                "sources": {"t1": "../takes/t1.mov"},
                "fps": "30/1",
                "segments": [{"source": "t1", "start": "0", "end": "2"}],
            }
        ),
        encoding="utf-8",
    )

    secret = "s" + "k-test-" + "W1e2B3c4A5m6F7i8T9a0B1c2D3e4"
    left_line = TextLine(
        f"API_KEY={secret}",
        0.99,
        (20 / 1920, 300 / 1080, 900 / 1920, 50 / 1080),
    )
    calls: list[tuple[Path, float, float | None, tuple[int, int] | None]] = []

    def fake_read_video(
        path: Path | str,
        *,
        start_s: float = 0.0,
        end_s: float | None = None,
        every: float = 0.5,
        frames: tuple[int, int] | None = None,
    ) -> list[tuple[float, ImageText]]:
        del every
        p = Path(path).resolve()
        calls.append((p, start_s, end_s, frames))
        if p == take.resolve():
            return [
                (0.0, ImageText(1920, 1080, ())),
                (0.5, ImageText(1920, 1080, (left_line,))),
                (1.0, ImageText(1920, 1080, (left_line,))),
                (1.5, ImageText(1920, 1080, ())),
            ]
        return [(start_s, ImageText(1080, 1920, ()))]

    monkeypatch.setattr(reader, "read_video", fake_read_video)

    timeline = ResolvedTimeline((), (), (), 60, 0)
    fit_result = picture_regions(root, timeline, cut=cut)
    assert fit_result["measured"] is True
    # Fit take places the full 1920x1080 source inside the letterbox: not clipped, no cut read.
    assert calls == [(take.resolve(), 0.0, None, (0, 60))]
    assert len(fit_result["regions"]) == 1
    fit_region = fit_result["regions"][0]
    assert fit_region.source == "cut"
    assert fit_region.visible_sha256 == ()

    pad = max(6.0, 0.3 * 50)
    fit_scale = 0.5625
    band_y0 = 656.25
    band_y1 = band_y0 + 607.5
    bx, by, bw, bh = fit_region.box
    assert 0.0 < bx and bx + bw <= 1.0
    assert band_y0 / 1920 <= by and by + bh <= band_y1 / 1920
    assert bx == pytest.approx((20 - pad) * fit_scale / 1080, abs=2 / 1080)
    assert by == pytest.approx((band_y0 + (300 - pad) * fit_scale) / 1920, abs=2 / 1920)
    assert bw == pytest.approx((900 + 2 * pad) * fit_scale / 1080, abs=2 / 1080)
    assert bh == pytest.approx((50 + 2 * pad) * fit_scale / 1920, abs=2 / 1920)

    # Same line on a cover take (without webcam) maps to the cover crop and clips at the left edge.
    cover_project = Project(
        name="demo",
        takes=(Take(id="t1", path="takes/t1.mov", crop_x=0.5),),
        video_type="screen_recording",
        shape="vertical",
    )
    project_path.write_text(
        json.dumps(cover_project.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    calls.clear()
    cover_result = picture_regions(root, timeline, cut=cut)
    assert cover_result["measured"] is True
    # Take OCR hits the cache; clipped cover box reads region frames and cut for visible_sha256.
    assert len(calls) == 2
    assert calls[0] == (take.resolve(), 0.0, None, (14, 46))
    assert calls[1][0] == cut.resolve()
    assert len(cover_result["regions"]) == 1
    cover_region = cover_result["regions"][0]
    cover_scale = 1920 / 1080
    crop_x0 = (1920 * cover_scale - 1080) * 0.5
    assert cover_region.box[0] == 0.0
    assert cover_region.box[1] == pytest.approx((300 - pad) * cover_scale / 1920, abs=1e-6)
    assert cover_region.box[2] == pytest.approx(
        ((20 + 900 + pad) * cover_scale - crop_x0) / 1080, abs=1e-6
    )
    assert cover_region.box[3] == pytest.approx((50 + 2 * pad) * cover_scale / 1920, abs=1e-6)

    # Second call hits both the region cache and the visible-fragment cache.
    calls.clear()
    cover_cached = picture_regions(root, timeline, cut=cut)
    assert cover_cached == cover_result
    assert calls == []


def test_blur_drop_same_line_cropped_false_positive_keeps_real_key_blurred_and_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import synth

    from yap_studio import ffmpeg
    from yap_studio.verify import _verify, verify

    cache_root = tmp_path / "cache"
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(cache_root))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    root = tmp_path / "same-line-cropped-proj"
    (root / "takes").mkdir(parents=True)
    (root / "cut").mkdir(parents=True)
    (root / "final").mkdir(parents=True)

    take = root / "takes/t1.mov"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=1920x1080:r=30:d=3",
            "-frames:v",
            "90",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(take),
        ],
        timeout_s=30,
    )
    cut = root / "cut/cut.mp4"
    cut.write_bytes(b"same-line-cut-video")
    final_video = synth.calib_source(root / "final/demo.mov", seconds=2, size="160x90")

    project = Project(
        name="demo",
        takes=(Take(id="t1", path="takes/t1.mov", crop_x=0.5),),
        video_type="screen_recording",
        shape="vertical",
    )
    (root / "project.json").write_text(
        json.dumps(project.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    (root / "cut/spans.json").write_text(
        json.dumps(
            {
                "sources": {"t1": "../takes/t1.mov"},
                "fps": "30/1",
                "segments": [{"source": "t1", "start": "0", "end": "3"}],
            }
        ),
        encoding="utf-8",
    )

    fp_secret = "s" + "k-test-" + "F1p2A3l4S5e6P7o8S9i0T1i2V3e4"
    fp_full = f"API_KEY={fp_secret}"
    fp_fragment = "S5e6P7o8" + "S9i0T1i2" + "V3e4"
    real_key = "s" + "k-test-" + "R9e8A7l6K5e4Y3v2A1l0U9e8X7z6"
    assert patterns.find_secrets(fp_fragment) == []
    assert patterns.edge_token_spans(fp_fragment) == [(0, len(fp_fragment))]

    take_line = TextLine(
        f"{fp_full} {real_key}",
        0.99,
        (120 / 1920, 300 / 1080, 1200 / 1920, 44 / 1080),
    )
    cut_line = TextLine(f"{fp_fragment} {real_key}", 0.99, (0.0, 0.28, 0.85, 0.04))

    def fake_read_video(
        path: Path | str,
        *,
        start_s: float = 0.0,
        end_s: float | None = None,
        every: float = 0.5,
        frames: tuple[int, int] | None = None,
    ) -> list[tuple[float, ImageText]]:
        del end_s, every, frames
        p = Path(path).resolve()
        if p == take.resolve():
            return [
                (0.0, ImageText(1920, 1080, ())),
                (1.0, ImageText(1920, 1080, (take_line,))),
                (1.5, ImageText(1920, 1080, (take_line,))),
                (2.0, ImageText(1920, 1080, ())),
            ]
        if p == cut.resolve():
            return [(start_s, ImageText(1080, 1920, (cut_line,)))]
        if p == final_video.resolve():
            return [
                (0.0, ImageText(1080, 1920, ())),
                (1.0, ImageText(1080, 1920, (cut_line,))),
                (1.5, ImageText(1080, 1920, ())),
            ]
        return []

    monkeypatch.setattr(reader, "read_video", fake_read_video)
    timeline = ResolvedTimeline((), (), (), 90, 0)
    monkeypatch.setattr(
        "yap_studio.project.status.ProjectContext.resolved_timeline",
        lambda self, **kwargs: timeline,
    )

    initial = picture_regions(root, timeline, cut=cut)
    assert len(initial["regions"]) == 2
    by_hash = {region.text_sha256: region for region in initial["regions"]}
    fp_hash = patterns.text_sha256(fp_full)
    real_hash = patterns.text_sha256(real_key)
    fp_fragment_hash = patterns.text_sha256(fp_fragment)
    assert set(by_hash) == {fp_hash, real_hash}

    fp_region = by_hash[fp_hash]
    real_region = by_hash[real_hash]
    assert fp_region.visible_sha256 == (fp_fragment_hash,)
    assert real_region.visible_sha256 == ()

    dropped = blur_drop(str(root), fp_region.id)
    assert dropped["dropped"] == [
        {
            "id": fp_region.id,
            "text_sha256": fp_hash,
            "also_sha256": [fp_fragment_hash],
        }
    ]

    # Real key stays active (still blurred); only the false-positive region is dropped.
    after_drop = picture_regions(root, timeline, cut=cut)
    assert [region.id for region in after_drop["regions"]] == [real_region.id]
    assert after_drop["dropped"] == [fp_region.id]

    # Verify with the plan's allowed hashes still FAILS on the real key.
    plan = load_plan(root)
    allowed = regions.dropped_hashes(plan)
    assert allowed == frozenset({fp_hash, fp_fragment_hash})
    assert real_hash not in allowed

    via_plan = verify(str(final_video), asr="none", loudness="note")
    assert via_plan["checks"]["privacy.secret"]["status"] == "fail"
    plan_findings = [row for row in via_plan["findings"] if row["check"] == "privacy.secret"]
    assert len(plan_findings) == 1
    assert plan_findings[0]["evidence"]["kind"] == "key"

    via_explicit = _verify(
        str(final_video),
        asr="none",
        loudness="note",
        screen_text=True,
        allowed_text=allowed,
    )
    assert via_explicit["checks"]["privacy.secret"]["status"] == "fail"
    explicit_findings = [
        row for row in via_explicit["findings"] if row["check"] == "privacy.secret"
    ]
    assert len(explicit_findings) == 1
    assert explicit_findings[0]["evidence"]["kind"] == "key"

    # Cache files must never hold any raw fake-key text.
    cache_files = list((cache_root / "screen-text").glob("*.json"))
    assert len(cache_files) >= 2
    for cache_file in cache_files:
        raw = cache_file.read_text(encoding="utf-8")
        lowered = raw.lower()
        for forbidden in (fp_secret, fp_fragment, real_key, "api_key", "sk-test"):
            assert forbidden.lower() not in lowered


def test_visible_fragment_requires_at_least_12_normalized_chars_and_caches_hashes_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(cache_root))

    take = tmp_path / "take.mp4"
    take.write_bytes(b"take-bytes")
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(b"cut-bytes")

    secret = "s" + "k-test-" + "A1b2C3d4E5f6G7h8I9j0"
    full_text = f"API_KEY={secret}"
    source_hash = patterns.text_sha256(full_text)

    short_key = "s" + "k-test-" + "A1b"  # 11 normalized chars (< 12)
    short_ws_assignment = "API_KEY = " + "s" + "k"  # 12 raw chars, 10 normalized chars (< 12)
    valid_mid_fragment = "s" + "k-test-" + "A1b2"  # 12 normalized chars (both ends cropped)
    assert len(regions._normalize_text(short_key)) == 11
    assert len(regions._normalize_text(short_ws_assignment)) == 10
    assert len(regions._normalize_text(valid_mid_fragment)) == 12
    assert patterns.find_secrets(short_key) != []
    assert patterns.find_secrets(short_ws_assignment) != []
    assert patterns.find_secrets(valid_mid_fragment) != []

    take_line = TextLine(full_text, 0.99, (0.1, 0.3, 0.6, 0.04))
    cut_short_key_line = TextLine(short_key, 0.99, (0.0, 0.28, 0.3, 0.04))
    cut_short_ws_line = TextLine(short_ws_assignment, 0.99, (0.0, 0.28, 0.3, 0.04))
    cut_valid_line = TextLine(valid_mid_fragment.lower(), 0.99, (0.0, 0.28, 0.3, 0.04))
    mapped_box = (0.0, 0.26, 0.6, 0.08)

    calls: list[Path] = []

    def fake_read_video(
        path: Path | str,
        *,
        start_s: float = 0.0,
        end_s: float | None = None,
        every: float = 0.5,
        frames: tuple[int, int] | None = None,
    ) -> list[tuple[float, ImageText]]:
        del end_s, every, frames
        p = Path(path).resolve()
        calls.append(p)
        if p == take.resolve():
            return [(1.0, ImageText(1920, 1080, (take_line,)))]
        if p == cut.resolve():
            return [
                (
                    start_s,
                    ImageText(
                        1080,
                        1920,
                        (cut_short_key_line, cut_short_ws_line, cut_valid_line),
                    ),
                )
            ]
        return []

    monkeypatch.setattr(reader, "read_video", fake_read_video)

    first = regions._visible_fragment_hashes(
        take, (30, 60), cut, 1.0, 2.0, source_hash, mapped_box
    )
    assert first == (patterns.text_sha256(valid_mid_fragment),)
    assert patterns.text_sha256(short_key) not in first
    assert patterns.text_sha256(short_ws_assignment) not in first
    assert calls == [take.resolve(), cut.resolve()]

    # Second call hits the fragments cache without calling read_video.
    calls.clear()
    second = regions._visible_fragment_hashes(
        take, (30, 60), cut, 1.0, 2.0, source_hash, mapped_box
    )
    assert second == first
    assert calls == []

    # Cache file contains only 64-hex hashes and zero raw key text.
    cache_files = list((cache_root / "screen-text").glob("*.json"))
    assert len(cache_files) == 1
    raw = cache_files[0].read_text(encoding="utf-8")
    payload = json.loads(raw)
    assert payload == {
        "schema": regions._FRAGMENTS_CACHE_SCHEMA,
        "version": regions.VERSION,
        "hashes": [patterns.text_sha256(valid_mid_fragment)],
    }
    lowered = raw.lower()
    for forbidden in (secret, short_key, valid_mid_fragment, "api_key", "sk-test"):
        assert forbidden.lower() not in lowered

    # Bumping VERSION invalidates the fragments cache.
    monkeypatch.setattr(regions, "VERSION", regions.VERSION + 1)
    third = regions._visible_fragment_hashes(
        take, (30, 60), cut, 1.0, 2.0, source_hash, mapped_box
    )
    assert third == first
    assert calls == [take.resolve(), cut.resolve()]
