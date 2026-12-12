"""Cover preferences, review decision proposals, and synthetic pixel checks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from yap_studio import ffmpeg
from yap_studio.errors import InputError
from yap_studio.review.model import Comment
from yap_studio.taste import covers as cover_checks
from yap_studio.taste import store
from yap_studio.taste.covers import (
    CORAL_SHARE_LIMIT,
    check_covers,
    coral_share,
    cover_rules,
    decision_proposals,
    is_coral_hex,
    is_cover,
    record_cover_decision,
    shot_hash,
)
from yap_studio.taste.model import TasteError, validate_body


@pytest.fixture(autouse=True)
def isolated_taste(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))


def cover_body(rule="no_coral_text", *, sentence="No coral text on covers.") -> dict:
    return {"scope": "covers", "condition": None, "sentence": sentence,
            "machine": {"kind": "cover_check", "rule": rule},
            "sources": [{"type": "statement", "quote": "No coral text.", "date": "2026-12-09"}],
            "context": None}


def approved_cover(rule="no_coral_text") -> dict:
    identity = store.add_proposals(cover_body(rule))[0].id
    store.approve(identity)
    return next(r for r in store.load_taste().rules if r["id"] == identity)


def write_image(path: Path, rgb: np.ndarray) -> Path:
    raw = path.with_suffix(".rgb")
    raw.write_bytes(rgb.astype(np.uint8).tobytes())
    height, width = rgb.shape[:2]
    pixel_format = "rgba" if rgb.shape[-1] == 4 else "rgb24"
    ffmpeg.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", pixel_format,
                "-video_size", f"{width}x{height}", "-i", str(raw), "-frames:v", "1", str(path)],
               timeout_s=30)
    return path


def test_cover_scope_and_supersession() -> None:
    body = cover_body()
    assert validate_body(body) == body
    first = approved_cover()["id"]
    second = store.add_proposals({**body, "sentence": "Avoid coral lettering."})[0].id
    assert store.approve(second).superseded_ids == (first,)
    rules = {r["id"]: r for r in store.load_taste().rules}
    assert rules[first]["status"] == "superseded"
    assert rules[first]["superseded_by"] == second
    assert rules[second]["status"] == "approved"


@pytest.mark.parametrize("machine,scope", [
    ({"kind": "cover_check", "rule": "unknown"}, "covers"),
    ({"kind": "cover_check", "rule": "no_coral_text", "extra": True}, "covers"),
    ({"kind": "cover_check"}, "covers"),
    ({"kind": "cover_check", "rule": "no_repeated_shot"}, "cards"),
])
def test_bad_cover_machine(machine, scope) -> None:
    with pytest.raises(TasteError):
        validate_body({**cover_body(), "machine": machine, "scope": scope})


@pytest.mark.parametrize("source", [
    {"type": "statement", "quote": "x" * 500, "date": "2024-02-29"},
    {"type": "decision", "media_sha256": "a" * 64, "media_name": "a" * 255,
     "decision": "approved"},
    {"type": "decision", "media_sha256": "b" * 64, "media_name": "cover.png",
     "decision": "scrapped"},
])
def test_cover_sources(source) -> None:
    assert validate_body({**cover_body(), "sources": [source]})["sources"] == [source]


@pytest.mark.parametrize("changes", [
    {"quote": ""}, {"quote": "x" * 501}, {"quote": None}, {"date": "2026-02-30"},
    {"date": "2026-2-03"}, {"date": "2026-12-09T00:00:00Z"}, {"date": None}, {"extra": 1},
])
def test_bad_statement_source(changes) -> None:
    source = {**cover_body()["sources"][0], **changes}
    with pytest.raises(TasteError):
        validate_body({**cover_body(), "sources": [source]})


@pytest.mark.parametrize("changes", [
    {"media_sha256": "a" * 63}, {"media_sha256": "g" * 64}, {"decision": "notes"},
    {"media_name": ""}, {"media_name": "a" * 256}, {"media_name": "a/b.png"},
    {"media_name": "a\\b.png"}, {"media_name": "a\x00b.png"}, {"extra": 1},
])
def test_bad_decision_source(changes) -> None:
    source = {"type": "decision", "media_sha256": "a" * 64, "media_name": "cover.png",
              "decision": "approved", **changes}
    with pytest.raises(TasteError):
        validate_body({**cover_body(), "sources": [source]})


@pytest.mark.parametrize("kind", ["statement", "decision"])
def test_new_sources_require_every_field(kind) -> None:
    source = (cover_body()["sources"][0] if kind == "statement" else
              {"type": "decision", "media_sha256": "a" * 64, "media_name": "cover.png",
               "decision": "approved"})
    for key in source:
        with pytest.raises(TasteError):
            validate_body({**cover_body(), "sources": [{k: v for k, v in source.items()
                                                       if k != key}]})


@pytest.mark.parametrize("decision,expected", [
    ("approved", "Approved cover: cover.png (aaaaaaaaaaaa). Use it as a reference for new covers."),
    ("scrapped", "Scrapped cover: cover.png (aaaaaaaaaaaa). Avoid covers like this one."),
])
def test_decision_bodies(decision, expected) -> None:
    body, = decision_proposals(media_path="/renders/cover.png", media_sha256="a" * 64,
                               decision=decision, comments=())
    assert body["sentence"] == expected
    assert body["machine"] is None and body["condition"] is None
    assert body["sources"] == [{"type": "decision", "media_sha256": "a" * 64,
                                "media_name": "cover.png", "decision": decision}]
    assert validate_body(body) == body
    long, = decision_proposals(media_path="/" + "dir/" * 150 + "a" * 240 + ".png",
                               media_sha256="b" * 64, decision=decision, comments=())
    assert "…" in long["sentence"] and len(long["sentence"]) <= 280
    assert len(long["context"]) == 500
    validate_body(long)


def test_notes_keep_creator_words_and_skip_handled() -> None:
    comment = Comment("c1", "fix", None, "  More contrast\nless clutter.  ", None, None,
                      0, None, "2026-12-09", "2026-12-09")
    long = replace(comment, id="c2", kind="note", text="word " * 150)
    bodies = decision_proposals(media_path="cover.png", media_sha256="a" * 64, decision="notes",
                                comments=[comment, long, replace(comment, done={}),
                                          replace(comment, text=" \n ")])
    assert len(bodies) == 2
    assert bodies[0]["sentence"] == "Cover note: More contrast less clutter."
    assert bodies[0]["sources"] == [{"type": "comment", "media_sha256": "a" * 64,
                                    "comment_id": "c1", "label": "fix", "start_frame": None,
                                    "end_frame": None, "quote": comment.text}]
    assert bodies[1]["sentence"].startswith("Cover note: ")
    assert len(bodies[1]["sentence"]) == 280
    assert bodies[1]["sources"][0]["label"] is None
    assert len(bodies[1]["sources"][0]["quote"]) == 500
    for body in bodies:
        validate_body(body)


@pytest.mark.parametrize("path,expected", [
    ("still.PNG", True), ("photo.jpg", True), ("image.JPEG", True), ("image.webp", True),
    ("covers/video.mp4", False), ("cover.mov", False), ("cover.txt", False),
])
def test_is_cover(path, expected) -> None:
    assert is_cover(path) is expected


def test_record_decision_only_writes_nonempty_cover_proposals() -> None:
    kwargs = {"media_sha256": "a" * 64, "decision": "approved"}
    assert record_cover_decision(media_path="cover.mp4", **kwargs) == []
    assert record_cover_decision(media_path="still.png", media_sha256="a" * 64,
                                 decision="notes") == []
    assert not store.proposals_path().exists()
    result = record_cover_decision(media_path="still.png", **kwargs)
    assert result == [{"id": store.load_proposals().pending[0]["id"], "status": "added"}]
    assert store.load_proposals().pending[0]["scope"] == "covers"
    assert store.load_taste().rules == ()


def test_cover_rules_filter_status_and_scope() -> None:
    approved = approved_cover()
    pending = store.add_proposals(cover_body("no_repeated_shot"))[0].id
    rejected = store.add_proposals({**cover_body(), "sentence": "Rejected rule."})[0].id
    store.reject(rejected)
    store.add_proposals({**cover_body(), "scope": "cards", "machine": None})
    result = cover_rules()
    assert result["rules"] == [approved]
    assert [p["id"] for p in result["proposals"]] == [pending]
    assert cover_rules(store.load_taste(), store.load_proposals()) == result


@pytest.mark.parametrize("color,expected", [
    ("#E8452C", True), ("#FF6B4A", True), ("#F26B3A", True), ("#FF7F50", True),
    ("#E9573F", True), ("#FF8C00", True), ("#FFFFFF", False), ("#101010", False),
    ("#FF2E88", False), ("#2E86FF", False), ("#F5D0B5", False), ("#FFD400", False),
    ("#e8452c", True), ("#FF0020", True), ("#fff", False), ("coral", False),
])
def test_coral_hex(color, expected) -> None:
    assert is_coral_hex(color) is expected


@pytest.mark.parametrize("color,expected", [("#E8452C", "fail"), ("#FFFFFF", "pass")])
def test_flat_text_check(tmp_path, color, expected) -> None:
    rgb = np.full((640, 360, 3), 100, dtype=np.uint8)
    rgb[100:200, 100:200] = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    path = write_image(tmp_path / "cover.png", rgb)
    rule = approved_cover()
    result = check_covers([path])
    assert result["status"] == expected
    assert result["checked"] == [str(path)] and result["rules"] == [rule["id"]]
    if expected == "fail":
        finding, = result["findings"]
        assert finding["rule_id"] == rule["id"] and finding["check"] == "no_coral_text"
        assert finding["status"] == "fail" and finding["paths"] == [str(path)]
        assert finding["evidence"] == {"share": round(10000 / (640 * 360), 4),
                                       "color": "#E8452C"}
    else:
        assert result["findings"] == []


def test_skin_gradient_and_nonportrait_image(tmp_path) -> None:
    gradient = np.linspace([245, 208, 181], [198, 134, 66], 240).astype(np.uint8)
    rgb = np.broadcast_to(gradient, (120, 240, 3)).copy()
    assert coral_share(rgb) == (0, None)
    path = write_image(tmp_path / "skin.png", rgb)
    approved_cover()
    assert check_covers([path])["status"] == "pass"


def test_coral_share_combines_colours_and_returns_median() -> None:
    rgb = np.array([[[240, 60, 0], [250, 80, 0]],
                    [[255, 90, 0], [100, 100, 100]]], dtype=np.uint8)
    assert coral_share(rgb) == (.75, (250, 80, 0))


@pytest.mark.parametrize("color,expected", [
    ([240, 20, 0], True),   # Hue 5 degrees.
    ([240, 120, 0], True),  # Hue 30 degrees.
    ([240, 19, 0], False),
    ([240, 121, 0], False),
    ([240, 100, 72], True),  # Saturation 0.70.
    ([240, 100, 73], False),
    ([204, 40, 0], True),  # Value 0.80.
    ([203, 40, 0], False),
    ([255, 140, 0], False),  # Planned colour gate accepts a wider range.
    ([0, 240, 60], False), ([60, 0, 240], False), ([240, 0, 60], False),
    ([255, 255, 255], False), ([0, 0, 0], False),
])
def test_coral_pixel_hsv_bounds(color, expected) -> None:
    rgb = np.array([[color]], dtype=np.uint8)
    with np.errstate(all="raise"):
        assert coral_share(rgb) == ((1.0, tuple(color)) if expected else (0.0, None))


def test_thin_coral_stripes_across_many_colours_fail(tmp_path) -> None:
    rgb = np.full((640, 360, 3), 100, dtype=np.uint8)
    palette = np.linspace([232, 70, 44], [255, 107, 74], 96).astype(np.uint8)
    for row in range(12):
        rgb[200 + row * 4, 80 + row:176 + row] = palette
    assert coral_share(rgb)[0] == pytest.approx(.005)
    path = write_image(tmp_path / "thin-stripes.png", rgb)
    approved_cover()
    result = check_covers([path])
    assert result["status"] == "fail"
    finding, = result["findings"]
    assert finding["evidence"]["share"] == .005


@pytest.mark.parametrize("pixels,expected", [(29, "pass"), (30, "fail"), (31, "fail")])
def test_coral_share_limit_is_inclusive(monkeypatch, pixels, expected) -> None:
    rgb = np.full((100, 100, 3), 100, dtype=np.uint8)
    rgb.reshape(-1, 3)[:pixels] = [240, 60, 0]
    assert CORAL_SHARE_LIMIT == .003
    assert coral_share(rgb)[0] == pixels / 10000
    rgba = np.dstack((rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)))
    monkeypatch.setattr(cover_checks, "_rgb", lambda _path: rgba)
    result = check_covers(["boundary.png"], rules=[approved_cover()])
    assert result["status"] == expected
    assert len(result["findings"]) == int(expected == "fail")


def test_repeated_shots(tmp_path) -> None:
    rgb = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None], (128, 256, 3)).copy()
    a = write_image(tmp_path / "first.png", rgb)
    b = write_image(tmp_path / "same.png", rgb)
    c = write_image(tmp_path / "different.png", rgb[:, ::-1])
    assert 0 <= shot_hash(rgb) < 2**64
    assert (shot_hash(rgb) ^ shot_hash(rgb[:, ::-1])).bit_count() == 64
    rule = approved_cover("no_repeated_shot")
    result = check_covers([a, b, c])
    assert result["status"] == "fail"
    finding, = result["findings"]
    assert finding["rule_id"] == rule["id"]
    assert finding["check"] == "no_repeated_shot"
    assert finding["paths"] == [str(a), str(b)] and finding["evidence"] == {"distance": 0}
    assert a.name in finding["message"] and b.name in finding["message"]
    assert check_covers([a, c])["status"] == "pass"


@pytest.mark.parametrize("distance,expected", [(11, "fail"), (12, "fail"), (13, "pass")])
def test_repeated_shot_distance_limit(monkeypatch, distance, expected) -> None:
    monkeypatch.setattr(cover_checks, "_rgb", lambda _path: np.zeros((8, 9, 4), dtype=np.uint8))
    hashes = iter([0, (1 << distance) - 1])
    monkeypatch.setattr(cover_checks, "shot_hash", lambda _rgb, _alpha: next(hashes))
    result = check_covers(["first.png", "second.png"], rules=[approved_cover("no_repeated_shot")])
    assert result["status"] == expected
    assert len(result["findings"]) == int(expected == "fail")
    if result["findings"]:
        assert result["findings"][0]["evidence"] == {"distance": distance}


def test_no_approved_machine_rules(tmp_path) -> None:
    image = write_image(tmp_path / "red.png", np.full((32, 32, 3), [232, 69, 44]))
    store.add_proposals(cover_body())
    assert check_covers([image]) == {"checked": [str(image)], "rules": [], "findings": [],
                                    "skipped": [], "status": "no_rules"}
    rule = approved_cover()
    assert check_covers([image], rules=[{**rule, "status": "revoked"}])["status"] == "no_rules"
    assert check_covers([image], rules=[{**rule, "machine": None}])["status"] == "no_rules"


@pytest.mark.parametrize("contents", [None, b"not an image"])
def test_unreadable_cover_is_input_error(tmp_path, contents) -> None:
    path = tmp_path / "bad.png"
    if contents is not None:
        path.write_bytes(contents)
    with pytest.raises(InputError):
        check_covers([path], rules=[])


@pytest.mark.parametrize("decision", ["approved", "scrapped"])
def test_same_named_cover_decisions_keep_separate_examples(decision) -> None:
    for digest in ("a" * 64, "b" * 64, "a" * 64):
        record_cover_decision(media_path="cover.png", media_sha256=digest, decision=decision)
    proposals = store.load_proposals().pending
    assert len(proposals) == 2
    assert {p["sources"][0]["media_sha256"] for p in proposals} == {"a" * 64, "b" * 64}


@pytest.mark.parametrize("check", ["no_coral_text", "no_repeated_shot"])
def test_conditional_cover_checks_are_skipped(tmp_path, check) -> None:
    image = write_image(tmp_path / "coral.png", np.full((32, 32, 3), [232, 69, 44]))
    rule = {**approved_cover(check),
            "condition": {"text": "When the headline is small", "tags": []}}
    result = check_covers([image, image], rules=[rule])
    assert result["status"] == "no_rules"
    assert result["rules"] == [] and result["findings"] == []
    assert result["skipped"] == [{"rule_id": rule["id"], "reason": "condition_needs_judgement"}]
    unconditional = {**rule, "id": "unconditional", "condition": None}
    result = check_covers([image, image], rules=[rule, unconditional])
    assert result["status"] == "fail" and result["rules"] == ["unconditional"]
    assert all(row["rule_id"] == "unconditional" for row in result["findings"])
    assert result["skipped"] == [{"rule_id": rule["id"], "reason": "condition_needs_judgement"}]


def test_transparent_coral_pixels_do_not_fail_cover_check(tmp_path) -> None:
    rgba = np.full((640, 360, 4), [232, 69, 44, 0], dtype=np.uint8)
    rgba[100:200, 100:200] = [255, 255, 255, 255]
    image = write_image(tmp_path / "transparent.png", rgba)
    approved_cover()
    result = check_covers([image])
    assert result["status"] == "pass" and result["findings"] == []


def test_coral_share_alpha_threshold_uses_all_pixels_in_denominator() -> None:
    rgb = np.full((2, 2, 3), [240, 60, 0], dtype=np.uint8)
    alpha = np.array([[0, 127], [128, 255]], dtype=np.uint8)
    assert coral_share(rgb, alpha) == (.5, (240, 60, 0))


def test_repeated_shots_composite_transparency_over_white(tmp_path) -> None:
    rgba = np.zeros((640, 360, 4), dtype=np.uint8)
    rgba[..., :3] = np.arange(360, dtype=np.uint16)[None, :, None] % 256
    rgba[:, 180:, 3] = 128
    alpha = rgba[..., 3:] / 255
    white_composite = (rgba[..., :3] * alpha + 255 * (1 - alpha)).round().astype(np.uint8)
    transparent = write_image(tmp_path / "transparent.png", rgba)
    opaque = write_image(tmp_path / "white.png", white_composite)
    approved_cover("no_repeated_shot")
    result = check_covers([transparent, opaque])
    assert result["findings"][0]["evidence"] == {"distance": 0}


@pytest.mark.parametrize("decision", ["approved", "scrapped"])
def test_decision_proposals_include_video_metadata_and_context(decision: str) -> None:
    video = {"name": "demo-v1.mp4", "sha256": "c" * 64, "version": "v1"}
    body, = decision_proposals(
        media_path="/renders/v1-option-1-photo.png", media_sha256="a" * 64,
        decision=decision, comments=(), video=video,
    )
    assert body["sources"] == [{
        "type": "decision",
        "media_sha256": "a" * 64,
        "media_name": "v1-option-1-photo.png",
        "decision": decision,
        "video_name": "demo-v1.mp4",
        "video_sha256": "c" * 64,
        "video_version": "v1",
    }]
    assert body["context"].endswith(" for demo-v1.mp4")
    assert validate_body(body) == body

    result = record_cover_decision(
        media_path="/renders/v1-option-1-photo.png", media_sha256="a" * 64,
        decision=decision, video=video,
    )
    assert len(result) == 1
    saved = store.load_proposals().pending[0]
    assert saved["sources"][0]["video_name"] == "demo-v1.mp4"
    assert saved["sources"][0]["video_sha256"] == "c" * 64
    assert saved["sources"][0]["video_version"] == "v1"
    assert saved["context"].endswith(" for demo-v1.mp4")


def test_notes_proposals_append_video_to_context_when_given() -> None:
    comment = Comment("c1", "fix", None, "Brighter text", None, None,
                      0, None, "2026-12-10", "2026-12-10")
    body, = decision_proposals(
        media_path="/renders/v1-option-1-photo.png", media_sha256="a" * 64,
        decision="notes", comments=[comment],
        video={"name": "demo-v1.mp4", "sha256": "c" * 64, "version": "v1"},
    )
    assert body["context"].endswith(" for demo-v1.mp4")
    assert validate_body(body) == body


@pytest.mark.parametrize("bad", [
    {"video_name": "demo-v1.mp4"},
    {"video_name": "bad/name.mp4", "video_sha256": "c" * 64, "video_version": "v1"},
    {"video_name": "demo-v1.mp4", "video_sha256": "short", "video_version": "v1"},
    {"video_name": "demo-v1.mp4", "video_sha256": "c" * 64, "video_version": ""},
])
def test_bad_decision_source_video_fields(bad: dict) -> None:
    source = {
        "type": "decision", "media_sha256": "a" * 64, "media_name": "cover.png",
        "decision": "approved", **bad,
    }
    with pytest.raises(TasteError):
        validate_body({**cover_body(), "sources": [source]})


def test_choice_proposals_learn_look_and_words_separately():
    choice = {"look": "a", "look_label": "Bold boxes", "words": "w1",
              "lines": ["First", "headline"]}
    proposals = decision_proposals(media_path="option.png", media_sha256="a" * 64,
                                   decision="approved", comments=(), cover_choice=choice)
    assert [p["sentence"] for p in proposals] == [
        "Approved cover look: Bold boxes (a) on option.png. Use this visual style as a reference.",
        'Approved cover words: "First / headline" on option.png. Use this wording as a reference.',
    ]
    look, words = [p["sources"][0] for p in proposals]
    assert look["cover_part"] == "look" and look["look_id"] == "a"
    assert words["cover_part"] == "words" and words["lines"] == ["First", "headline"]
    assert all(p["scope"] == "covers" for p in proposals)
    choice["lines"] = ["x" * 80] * 4
    long = decision_proposals(media_path="x" * 240 + ".png", media_sha256="a" * 64,
                             decision="approved", comments=(), cover_choice=choice)
    assert all(len(p["sentence"]) <= 280 and len(p["context"]) <= 500 for p in long)


def test_choice_proposals_can_be_saved():
    proposals = record_cover_decision(media_path="option.png", media_sha256="a" * 64,
                                     decision="approved", cover_choice={
                                         "look": "a", "look_label": "Plain", "words": None,
                                         "lines": ["Headline"],
                                     })
    assert len(proposals) == 2
    queued = store.load_proposals().pending
    assert len(queued) == 2
    assert {p["id"] for p in queued} == {p["id"] for p in proposals}
    assert {p["sources"][0]["cover_part"] for p in queued} == {"look", "words"}


@pytest.mark.parametrize("metadata", [
    {"cover_part": "look"}, {"cover_part": "words"}, {"look_id": "look._-1"},
    {"look_id": "a" * 64}, {"lines": ["x" * 80] * 4},
    {"cover_part": "look", "look_id": "a"},
    {"cover_part": "words", "lines": ["First", "headline"]},
])
def test_decision_source_cover_metadata(metadata):
    source = {"type": "decision", "media_sha256": "a" * 64, "media_name": "option.png",
              "decision": "approved", **metadata}
    assert validate_body({**cover_body(), "sources": [source]})["sources"] == [source]


@pytest.mark.parametrize("metadata", [
    {"cover_part": "both"}, {"cover_part": None}, {"cover_part": True},
    {"look_id": ""}, {"look_id": "a" * 65}, {"look_id": "a/b"}, {"look_id": None},
    {"lines": None}, {"lines": "Headline"}, {"lines": []}, {"lines": ["x"] * 5},
    {"lines": [""]}, {"lines": ["x" * 81]}, {"lines": [None]}, {"lines": [1]},
])
def test_bad_decision_source_cover_metadata(metadata):
    source = {"type": "decision", "media_sha256": "a" * 64, "media_name": "option.png",
              "decision": "approved", **metadata}
    with pytest.raises(TasteError):
        validate_body({**cover_body(), "sources": [source]})
