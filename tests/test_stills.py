"""Midpoint stills sheet engine, automatic placement checks, and contact sheet geometry."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import synth
from test_assemble import (
    _add_overlay,
)
from test_assemble import (
    project as project,  # noqa: F401
)
from test_assemble import (
    refuse_unexpected_matte_work as refuse_unexpected_matte_work,  # noqa: F401
)
from test_assemble_picture import overlay_image
from test_cli_captions import fake_layers as fake_layers  # noqa: F401
from test_cut import write_json
from test_stage_captions import set_elements
from test_stage_graphics import graphic, title

from yap_studio import cli, ffmpeg, receipt
from yap_studio.canvas import canvas
from yap_studio.errors import ValidationError
from yap_studio.faces.model import Box, FaceBox, FacesData, VideoIdentity
from yap_studio.project.status import ProjectContext
from yap_studio.stages import assemble as stage
from yap_studio.stages import assemble_picture, stills, tall_box
from yap_studio.stages.captions import captions
from yap_studio.stages.graphics import graphics
from yap_studio.stages.music import music
from yap_studio.stages.timeline import ResolvedElement, add_timeline


def _run_stills(
    project_dir: Path,
    *,
    snapshot: stage.AssemblySnapshot | None = None,
    retained_name: str = "retained-stills",
    frame=None,
    platform: str = "none",
) -> dict:
    context = ProjectContext(project_dir)
    snap = snapshot if snapshot is not None else stage.assembly_snapshot(context)
    retained = project_dir / retained_name
    timeline = stage._retained(snap, retained)
    return stills.make_stills(
        project_dir, snap, retained, timeline, frame=frame, platform=platform,
    )


def _add_insert(
    project_dir: Path,
    *,
    element_id: str = "broll-insert",
    lavfi: str = "color=green:s=1080x1920",
    fit: str = "cover",
    crop: list[int] | None = None,
    start_s: float = 1.2,
    hold_s: float = 1.0,
) -> Path:
    image = overlay_image(project_dir / f"{element_id}.png", lavfi)
    media: dict = {"path": image.name, "sha256": receipt.sha256_file(image), "fit": fit}
    if crop is not None:
        media["crop"] = crop
    fragment = project_dir / f"{element_id}-fragment.json"
    write_json(fragment, {
        "schema": "yap-studio/timeline@1",
        "elements": [{
            "id": element_id, "kind": "insert",
            "start": {"time": start_s}, "hold_s": hold_s,
            "media": media,
        }],
    })
    add_timeline(project_dir, fragment, lane="broll").require_valid()
    captions(project_dir)
    graphics(project_dir)
    music(project_dir)
    return image


def _check_map(still_entry: dict) -> dict[str, dict]:
    return {item["check"]: item for item in still_entry["checks"]}


def test_visible_fraction_modes() -> None:
    # contain always shows 100% of both axes regardless of aspect mismatch.
    assert stills.visible_fraction(1920, 1080, 1080, 1920, "contain") == (1.0, 1.0)
    assert stills.visible_fraction(320, 160, 400, 400, "contain") == (1.0, 1.0)

    # cover wide-into-square crops half the width; tall-into-square crops height to 56.25%.
    assert stills.visible_fraction(320, 160, 400, 400, "cover") == pytest.approx((0.5, 1.0))
    assert stills.visible_fraction(1080, 1920, 400, 400, "cover") == pytest.approx((1.0, 0.5625))

    # matched aspect ratios show the whole source in cover mode.
    assert stills.visible_fraction(320, 160, 400, 200, "cover") == pytest.approx((1.0, 1.0))
    assert stills.visible_fraction(1080, 1920, 1080, 1920, "cover") == pytest.approx((1.0, 1.0))

    # explicit crop computes cover fit on the cropped source dimensions.
    assert stills.visible_fraction(
        1920, 1080, 1080, 1920, "crop", crop=(656, 0, 608, 1080),
    ) == pytest.approx((1080 / (608 * 1920 / 1080), 1.0))
    assert stills.visible_fraction(
        1920, 1080, 1080, 1920, "crop", crop=(0, 0, 1280, 720),
    ) == pytest.approx((0.31640625, 1.0))
    assert stills.visible_fraction(1280, 720, 1080, 1920, "crop") == pytest.approx(
        (0.31640625, 1.0),
    )

    with pytest.raises(ValueError):
        stills.visible_fraction(0, 100, 100, 100, "cover")
    with pytest.raises(ValueError):
        stills.visible_fraction(100, 100, 100, 100, "unknown")


def test_word_at_span_and_nearest() -> None:
    words = [
        {"id": "t1:0", "text": "First", "start": 0.1, "end": 0.5},
        {"id": "t1:1", "text": "words", "start": 0.6, "end": 1.0},
    ]
    assert stills._word_at(words, 0.3) == {"text": "First", "id": "t1:0", "time_s": 0.1}
    assert stills._word_at(words, 0.5) == {"text": "First", "id": "t1:0", "time_s": 0.1}
    assert stills._word_at(words, 0.57) == {"text": "words", "id": "t1:1", "time_s": 0.6}
    assert stills._word_at(words, 0.0) == {"text": "First", "id": "t1:0", "time_s": 0.1}
    assert stills._word_at([], 0.3) is None


def test_failure_lines_filters_only_failed_checks() -> None:
    doc = {
        "stills": [
            {
                "checks": [
                    {"check": "stills.frame", "status": "pass", "message": "ok"},
                    {"check": "stills.safe_area", "status": "warn", "message": "warn msg"},
                    {"check": "stills.whole", "status": "fail", "message": "fail 1"},
                    {"check": "stills.face", "status": "skipped", "message": "faces not measured"},
                ],
            },
            {
                "checks": [
                    {"check": "stills.frame", "status": "fail", "message": "fail 2"},
                ],
            },
        ],
    }
    assert stills.failure_lines(doc) == ["fail 1", "fail 2"]


def test_clean_plan_lists_every_graphic_with_word_and_decodes_sheet(project: Path) -> None:
    set_elements(
        project,
        title(start={"time": 1.2}, hold_s=0.6),
        graphic(start={"time": 1.9}, hold_s=0.8),
    )
    _add_overlay(project, box=(60, 400, 400, 200), lavfi="color=red:s=320x160")
    _add_insert(
        project, element_id="broll-clean", lavfi="color=green:s=1080x1920",
        fit="cover", start_s=2.8, hold_s=1.0,
    )

    doc = _run_stills(project)
    assert doc["schema"] == stills.SCHEMA
    assert doc["frames_total"] == 120
    assert doc["seconds"] >= 0
    assert doc["failed"] == 0, (
        f"unexpected failures ({doc['seconds']}s): {stills.failure_lines(doc)}"
    )
    assert stills.failure_lines(doc) == []
    assert doc["sheet"] == "stills/sheet.png"

    by_id = {item["id"]: item for item in doc["stills"]}
    assert set(by_id) == {"agent-title", "agent-tag", "broll-photo", "broll-clean"}
    assert [item["index"] for item in doc["stills"]] == [1, 2, 3, 4]
    assert [item["frame"] for item in doc["stills"]] == sorted(
        item["frame"] for item in doc["stills"]
    )

    # Check word assignment against cut/cut-words.json ("First" 0.1-0.5, "words" 0.6-1.0).
    assert by_id["broll-photo"]["kind"] == "overlay"
    assert by_id["broll-photo"]["label"] == "photo.png"
    assert by_id["broll-photo"]["word"] == {"text": "words", "id": "t1:1", "time_s": 0.6}
    assert by_id["agent-title"]["kind"] == "title"
    assert by_id["agent-title"]["word"] == {"text": "words", "id": "t1:1", "time_s": 0.6}
    assert by_id["agent-tag"]["kind"] == "card"
    assert by_id["agent-tag"]["word"] == {"text": "words", "id": "t1:1", "time_s": 0.6}
    assert by_id["broll-clean"]["kind"] == "insert"
    assert by_id["broll-clean"]["word"] == {"text": "words", "id": "t1:1", "time_s": 0.6}

    # Faces are not measured in this fixture -> skipped without failing.
    assert _check_map(by_id["broll-photo"])["stills.face"] == {
        "check": "stills.face", "status": "skipped", "message": "faces not measured",
    }
    assert _check_map(by_id["agent-title"])["stills.face"] == {
        "check": "stills.face", "status": "skipped", "message": "faces not measured",
    }
    assert _check_map(by_id["broll-clean"])["stills.safe_area"]["status"] == "skipped"
    assert _check_map(by_id["broll-clean"])["stills.face"]["status"] == "skipped"

    # Every still PNG decodes at canvas size, and sheet.png decodes at exact grid size.
    for entry in doc["stills"]:
        still_path = project / entry["image"]
        assert still_path.is_file()
        info = ffmpeg.probe(still_path, count_frames=False)
        assert (info.width, info.height) == (1080, 1920)

    sheet_path = project / doc["sheet"]
    assert sheet_path.is_file()
    sheet_info = ffmpeg.probe(sheet_path, count_frames=False)
    assert (sheet_info.width, sheet_info.height) == stills.sheet_dimensions(4, canvas("vertical"))

    saved = json.loads((project / "stills/stills.json").read_bytes())
    assert saved == doc

    # Re-running make_stills cleanly replaces owned PNGs and stills.json.
    rerun = _run_stills(project, retained_name="retained-stills-2")
    assert rerun["failed"] == 0
    assert (project / "stills/sheet.png").is_file()


def test_cropped_overlay_fails_stills_whole(project: Path) -> None:
    _add_overlay(project, box=(120, 400, 400, 400), lavfi="color=red:s=320x160")

    doc = _run_stills(project)
    assert doc["failed"] == 1
    entry, = doc["stills"]
    assert entry["status"] == "fail"
    whole = _check_map(entry)["stills.whole"]
    assert whole["status"] == "fail"
    assert '"broll-photo"' in whole["message"]
    assert '"words"' in whole["message"]
    assert "50%" in whole["message"]
    assert "width" in whole["message"]
    assert stills.failure_lines(doc) == [whole["message"]]

    # Verify red fail border on the sheet tile.
    sheet_info = ffmpeg.probe(project / doc["sheet"], count_frames=False)
    assert (sheet_info.width, sheet_info.height) == stills.sheet_dimensions(1, canvas("vertical"))
    raw = ffmpeg.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(project / doc["sheet"]),
        "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], timeout_s=60, binary=True).stdout
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(sheet_info.height, sheet_info.width, 3)
    assert tuple(int(c) for c in pixels[0, 0]) == stills.BORDER_COLOURS["fail"]


def test_card_pushed_over_edge_fails_stills_frame(project: Path) -> None:
    set_elements(project, graphic(start={"time": 0.2}, hold_s=0.6))
    captions(project)
    graphics(project)
    music(project)

    snapshot = stage.assembly_snapshot(ProjectContext(project))
    shifted = replace(
        snapshot,
        title_layers=[{**snapshot.title_layers[0], "x": -100}],
    )
    doc = _run_stills(project, snapshot=shifted)
    assert doc["failed"] == 1
    entry, = doc["stills"]
    frame_check = _check_map(entry)["stills.frame"]
    assert frame_check["status"] == "fail"
    assert '"agent-tag"' in frame_check["message"]
    assert '"First"' in frame_check["message"]
    assert "cut off at the left edge" in frame_check["message"]
    assert entry["box"]["x"] < 0
    assert frame_check["message"] in stills.failure_lines(doc)

    # Pushing past the right and bottom edges reports both edges.
    shifted_rb = replace(
        snapshot,
        title_layers=[{**snapshot.title_layers[0], "x": 980, "y": 1880}],
    )
    doc_rb = _run_stills(project, snapshot=shifted_rb, retained_name="retained-rb")
    frame_rb = _check_map(doc_rb["stills"][0])["stills.frame"]
    assert frame_rb["status"] == "fail"
    assert "right and bottom edges" in frame_rb["message"]

    # Inside the canvas (stills.frame passes) but deep above the safe area fails stills.safe_area.
    high_card = replace(
        snapshot,
        title_layers=[{**snapshot.title_layers[0], "y": 40}],
    )
    doc_high = _run_stills(project, snapshot=high_card, retained_name="retained-high")
    checks_high = _check_map(doc_high["stills"][0])
    assert checks_high["stills.frame"]["status"] == "pass"
    assert checks_high["stills.safe_area"]["status"] == "fail"
    assert "outside the safe area" in checks_high["stills.safe_area"]["message"]


def test_face_check_strict_overlap_and_behind_skip(
    project: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _add_overlay(project, box=(120, 400, 400, 200), lavfi="color=red:s=320x160")
    cut_path = project / "cut/cut.mp4"
    cut_sha = receipt.sha256_file(cut_path)

    def make_faces(box: Box) -> FacesData:
        frame = (FaceBox(box, 0.95, "detected"),)
        return FacesData(
            "measured", None,
            VideoIdentity("cut.mp4", cut_sha, 120, Fraction(30), 1080, 1920),
            {"name": "fake"}, {"every": 2}, (frame,) * 120, (),
        )

    # Strict overlap fails stills.face.
    monkeypatch.setattr(stills, "cached_cut_faces",
                        lambda root, cut: make_faces(Box(200, 450, 120, 140)))
    doc_hit = _run_stills(project, retained_name="retained-hit")
    assert doc_hit["failed"] == 1
    face_hit = _check_map(doc_hit["stills"][0])["stills.face"]
    assert face_hit["status"] == "fail"
    assert "covers the face at" in face_hit["message"]

    # Touching the edge / sitting above the face box (inside hair range) must NOT fail.
    monkeypatch.setattr(stills, "cached_cut_faces",
                        lambda root, cut: make_faces(Box(200, 600, 120, 140)))
    doc_clear = _run_stills(project, retained_name="retained-clear")
    assert doc_clear["failed"] == 0
    assert _check_map(doc_clear["stills"][0])["stills.face"]["status"] == "pass"

    # A card on the behind layer skips stills.face, while a title is always checked.
    set_elements(
        project,
        title(start={"time": 1.2}, hold_s=0.6),
        graphic(start={"time": 2.0}, hold_s=0.6),
    )
    captions(project)
    graphics(project)
    music(project)
    snapshot = stage.assembly_snapshot(ProjectContext(project))
    title_layer = next(item for item in snapshot.title_layers if item["id"] == "agent-title")
    card_layer = next(item for item in snapshot.title_layers if item["id"] == "agent-tag")
    behind_card = {**card_layer, "layer": "behind"}
    monkeypatch.setattr(stills, "cached_cut_faces",
                        lambda root, cut: make_faces(Box(
                            title_layer["x"] + 10, title_layer["y"] + 10, 80, 80,
                        )))
    doc_behind = _run_stills(
        project,
        snapshot=replace(snapshot, title_layers=[title_layer, behind_card]),
        retained_name="retained-behind",
    )
    by_id = {item["id"]: item for item in doc_behind["stills"]}
    assert _check_map(by_id["agent-title"])["stills.face"]["status"] == "fail"
    assert _check_map(by_id["agent-tag"])["stills.face"]["status"] == "skipped"


def test_contain_overlay_uses_visible_content_box_and_no_padding_bars(
    project: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 2:1 image (320x160) in a tall 400x800 box -> fitted 400x200 at (120, 700),
    # leaving top padding y in [400, 700) and bottom padding y in [900, 1200).
    _add_overlay(project, box=(120, 400, 400, 800), fit="contain", lavfi="color=red:s=320x160")
    cut_path = project / "cut/cut.mp4"
    cut_sha = receipt.sha256_file(cut_path)

    def make_faces(box: Box) -> FacesData:
        frame = (FaceBox(box, 0.95, "detected"),)
        return FacesData(
            "measured", None,
            VideoIdentity("cut.mp4", cut_sha, 120, Fraction(30), 1080, 1920),
            {"name": "fake"}, {"every": 2}, (frame,) * 120, (),
        )

    # Face overlaps the empty top padding (y=450..590) but clears the content (y=700..900).
    monkeypatch.setattr(
        stills, "cached_cut_faces",
        lambda root, cut: make_faces(Box(200, 450, 120, 140)),
    )
    doc = _run_stills(project, retained_name="retained-contain")
    assert doc["failed"] == 0, f"unexpected failures: {stills.failure_lines(doc)}"
    entry, = doc["stills"]
    assert _check_map(entry)["stills.face"]["status"] == "pass"
    assert entry["box"] == {"x": 120, "y": 700, "w": 400, "h": 200}

    # The still PNG must keep the cut picture (not black padding) above and below the content.
    still_raw = ffmpeg.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(project / entry["image"]),
        "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], timeout_s=60, binary=True).stdout
    still_px = np.frombuffer(still_raw, dtype=np.uint8).reshape(1920, 1080, 3)

    cut_raw = ffmpeg.run([
        "ffmpeg", "-nostdin", "-v", "error",
        *stills._seek_args(entry["frame"]), "-i", str(cut_path),
        "-vf", "trim=end_frame=1,setpts=0,format=rgb24",
        "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], timeout_s=60, binary=True).stdout
    cut_px = np.frombuffer(cut_raw, dtype=np.uint8).reshape(1920, 1080, 3)

    top_pad = still_px[400:700, 120:520]
    bottom_pad = still_px[900:1200, 120:520]
    cut_top = cut_px[400:700, 120:520]
    cut_bottom = cut_px[900:1200, 120:520]
    assert float(cut_top.mean()) > 20.0
    assert float(cut_bottom.mean()) > 20.0
    assert np.array_equal(top_pad, cut_top)
    assert np.array_equal(bottom_pad, cut_bottom)

    # Visible content region shows the red overlay.
    content = still_px[700:900, 120:520]
    assert float(content[:, :, 0].mean()) > 200.0
    assert float(content[:, :, 1].mean()) < 40.0
    assert float(content[:, :, 2].mean()) < 40.0

    # A face overlapping the visible content itself must still fail stills.face.
    monkeypatch.setattr(
        stills, "cached_cut_faces",
        lambda root, cut: make_faces(Box(200, 720, 120, 140)),
    )
    doc_hit = _run_stills(project, retained_name="retained-contain-hit")
    assert doc_hit["failed"] == 1
    assert _check_map(doc_hit["stills"][0])["stills.face"]["status"] == "fail"


def test_insert_fits_and_skipped_full_frame_items(project: Path) -> None:
    # Landscape 320x160 insert on vertical canvas:
    # cover fails, contain passes, explicit crop warns, split skips.
    _add_insert(project, element_id="broll-cover", lavfi="color=red:s=320x160",
                fit="cover", start_s=0.1, hold_s=0.8)
    _add_insert(project, element_id="broll-contain", lavfi="color=blue:s=320x160",
                fit="contain", start_s=1.0, hold_s=0.8)
    _add_insert(project, element_id="broll-crop", lavfi="color=yellow:s=320x160",
                fit="crop", crop=[0, 0, 320, 160], start_s=2.0, hold_s=0.8)

    snapshot = stage.assembly_snapshot(ProjectContext(project))
    split_media = dict(snapshot.timeline.elements[0].payload["media"])
    split_media["fit"] = "split"
    split_el = ResolvedElement(
        "broll-split", "insert", "broll", 90, 114, "front",
        {"media": split_media, "motion": "still"},
    )
    bg_el = ResolvedElement(
        "broll-bg", "background", "broll", 0, 30, "behind",
        {"media": dict(snapshot.timeline.elements[0].payload["media"])},
    )
    tall_el = ResolvedElement(
        "broll-tall", "overlay", "broll", 0, 30, "behind",
        {"media": dict(snapshot.timeline.elements[0].payload["media"]),
         "placement": "tall_behind", "box_px": [0, 0, 1080, 1920]},
    )
    skipped_layers = [
        {"id": "agent-ch", "kind": "chapter", "layer": "front",
         "path": "cut/cut.mp4", "x": 0, "y": 0, "width": 1080, "height": 1920,
         "start_frame": 0, "frames": 30},
        {"id": "agent-letters", "kind": "title", "layer": "front", "letters": True,
         "path": "cut/cut.mp4", "x": 0, "y": 0, "width": 1080, "height": 1920,
         "start_frame": 0, "frames": 30},
        {"id": "agent-feed", "kind": "graphic", "layer": "front", "full_frame": True,
         "path": "cut/cut.mp4", "x": 0, "y": 0, "width": 1080, "height": 1920,
         "start_frame": 0, "frames": 30},
    ]
    retained = project / "retained-inserts"
    timeline = stage._retained(snapshot, retained)
    split_retained = replace(
        split_el,
        payload={**split_el.payload,
                 "media": {**timeline.elements[0].payload["media"], "fit": "split"}},
    )
    augmented_snapshot = replace(snapshot, title_layers=skipped_layers)
    augmented_timeline = replace(
        timeline,
        elements=(*timeline.elements, split_retained, bg_el, tall_el),
    )

    doc = stills.make_stills(project, augmented_snapshot, retained, augmented_timeline)
    by_id = {item["id"]: item for item in doc["stills"]}
    assert _check_map(by_id["broll-cover"])["stills.whole"]["status"] == "fail"
    assert _check_map(by_id["broll-contain"])["stills.whole"]["status"] == "pass"
    assert _check_map(by_id["broll-crop"])["stills.whole"]["status"] == "warn"
    assert "%" in _check_map(by_id["broll-crop"])["stills.whole"]["message"]
    assert _check_map(by_id["broll-split"])["stills.whole"]["status"] == "skipped"
    assert doc["failed"] == 1
    assert doc["warned"] == 1

    skipped_ids = {item["id"]: item["kind"] for item in doc["skipped"]}
    assert skipped_ids == {
        "agent-ch": "chapter",
        "agent-letters": "title",
        "agent-feed": "graphic",
        "broll-bg": "background",
        "broll-tall": "overlay",
    }
    assert all(item["reason"] for item in doc["skipped"])


def test_video_card_window_and_horizontal_safe_area_skip(project: Path) -> None:
    style = ProjectContext(project).render_style().data
    style["graphics"]["card_kinds_on"] = ["video_card"]
    write_json(project / "assembly-style.json", style)
    source = synth.picture_source(project / "clip.mov", "color=c=red:s=320x180:r=30", 120)
    clip = {"path": source.name, "sha256": receipt.sha256_file(source)}
    set_elements(project, graphic(template="video_card", slots={"clip": clip}, hold_s=1.5))
    captions(project)
    graphics(project)
    music(project)

    doc = _run_stills(project, retained_name="retained-vc")
    entry, = doc["stills"]
    assert entry["kind"] == "card"
    assert _check_map(entry)["stills.whole"]["status"] == "pass"
    assert doc["failed"] == 0

    # Non-9:16 canvas skips safe_area instead of failing.
    doc_wide = _run_stills(project, retained_name="retained-vc-wide", frame=canvas("horizontal"))
    assert _check_map(doc_wide["stills"][0])["stills.safe_area"]["status"] == "skipped"

    # A mismatched card window fails stills.whole; a self window is skipped.
    snap = stage.assembly_snapshot(ProjectContext(project))
    layer = snap.title_layers[0]
    win = layer["windows"][0]
    cropped_layer = {**layer, "windows": [{**win, "width": 300, "height": 300}]}
    doc_crop_win = _run_stills(
        project, snapshot=replace(snap, title_layers=[cropped_layer]),
        retained_name="retained-vc-crop",
    )
    assert _check_map(doc_crop_win["stills"][0])["stills.whole"]["status"] == "fail"

    self_layer = {**layer, "windows": [{**win, "source": {"kind": "self"}}]}
    doc_self_win = _run_stills(
        project, snapshot=replace(snap, title_layers=[self_layer]),
        retained_name="retained-vc-self",
    )
    assert _check_map(doc_self_win["stills"][0])["stills.whole"]["status"] == "skipped"


def test_multirow_sheet_and_empty_cleanup(project: Path) -> None:
    image = overlay_image(project / "tile.png", "color=red:s=320x160")
    digest = receipt.sha256_file(image)
    fragment = project / "five.json"
    write_json(fragment, {
        "schema": "yap-studio/timeline@1",
        "elements": [
            {
                "id": f"broll-tile-{idx}", "kind": "overlay",
                "start": {"time": idx * 0.7}, "hold_s": 0.6,
                "media": {"path": image.name, "sha256": digest},
                "placement": "box", "box": [120, 400, 400, 200], "fit": "cover",
            }
            for idx in range(5)
        ],
    })
    add_timeline(project, fragment, lane="broll").require_valid()
    captions(project)
    graphics(project)
    music(project)

    doc = _run_stills(project, retained_name="retained-5")
    assert len(doc["stills"]) == 5
    assert doc["failed"] == 0
    sheet_info = ffmpeg.probe(project / doc["sheet"], count_frames=False)
    assert (sheet_info.width, sheet_info.height) == stills.sheet_dimensions(5, canvas("vertical"))
    assert (project / "stills/005.png").is_file()

    # Running on an empty plan cleans up old PNGs and sets sheet to None.
    empty_snap = stage.assembly_snapshot(ProjectContext(project))
    empty_retained = project / "retained-empty"
    empty_tl = replace(stage._retained(empty_snap, empty_retained), elements=())
    empty_doc = stills.make_stills(
        project, replace(empty_snap, title_layers=[]), empty_retained, empty_tl,
    )
    assert empty_doc["stills"] == []
    assert empty_doc["sheet"] is None
    assert empty_doc["failed"] == 0
    assert not (project / "stills/001.png").exists()
    assert not (project / "stills/sheet.png").exists()


def _forbid_render_picture(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("render_picture must not run")

    monkeypatch.setattr(assemble_picture, "render_picture", boom)
    monkeypatch.setattr(stage, "render_picture", boom)


def test_assemble_stops_before_render_picture_on_cropped_overlay(
    project: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _add_overlay(project, box=(120, 400, 400, 400), lavfi="color=red:s=320x160")
    _forbid_render_picture(monkeypatch)

    with pytest.raises(stage.AssemblyError) as caught:
        stage.assemble(project)

    assert caught.value.code == "assembly_checks_failed"
    assert "stills.whole" in caught.value.checks
    assert '"broll-photo"' in caught.value.message
    assert '"words"' in caught.value.message
    assert "stills/sheet.png" in (caught.value.suggested_action or "")
    assert (project / "stills/sheet.png").is_file()
    assert (project / "stills/stills.json").is_file()
    assert not list((project / "final").glob("*.mp4"))

    saved = json.loads((project / "final/receipt.json").read_bytes())
    assert saved["status"] == "failed"
    assert saved["asserts"][0]["id"] == "stills"
    assert saved["asserts"][0]["pass"] is False
    assert saved["stills"]["failed"] == 1


def test_assemble_clean_plan_records_stills_summary_in_receipt(project: Path) -> None:
    _add_overlay(project, box=(120, 400, 400, 200), lavfi="color=red:s=320x160")

    result = stage.assemble(project)
    assert result["status"] == "verified"
    assert (project / result["out"]).is_file()
    assert (project / "stills/sheet.png").is_file()

    saved = json.loads((project / "final/receipt.json").read_bytes())
    assert saved["stills"]["count"] == 1
    assert saved["stills"]["failed"] == 0
    assert saved["stills"]["warned"] == 0
    assert saved["stills"]["seconds"] >= 0
    assert saved["stills"]["sheet"] == "stills/sheet.png"


def test_assemble_allow_violations_continues_past_stills_failure(project: Path) -> None:
    _add_overlay(project, box=(120, 400, 400, 400), lavfi="color=red:s=320x160")

    result = stage.assemble(project, allow_violations=True)
    assert result["status"] == "verified"
    assert (project / result["out"]).is_file()
    assert (project / "stills/sheet.png").is_file()

    saved = json.loads((project / "final/receipt.json").read_bytes())
    assert saved["stills"]["count"] == 1
    assert saved["stills"]["failed"] == 1

    # A subsequent normal assemble must not noop past the overridden stills failure.
    with pytest.raises(stage.AssemblyError) as caught:
        stage.assemble(project)
    assert caught.value.code == "assembly_checks_failed"


def test_assemble_stills_mode_checks_without_rendering_final(
    project: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_render_picture(monkeypatch)
    _add_overlay(project, box=(120, 400, 400, 400), lavfi="color=red:s=320x160")

    failed = stage.assemble(project, stills=True)
    assert failed["status"] == "failed"
    assert failed["stills"] == "stills/stills.json"
    assert failed["sheet"] == "stills/sheet.png"
    assert failed["count"] == 1
    assert failed["failed"] == 1
    assert failed["warned"] == 0
    assert failed["seconds"] >= 0
    assert len(failed["failures"]) == 1
    assert '"broll-photo"' in failed["failures"][0]
    assert "refreshed" in failed
    assert (project / "stills/sheet.png").is_file()
    assert not (project / "final").exists()

    _add_overlay(project, box=(120, 400, 400, 200), lavfi="color=red:s=320x160")
    clean = stage.assemble(project, stills=True)
    assert clean["status"] == "verified"
    assert clean["failed"] == 0
    assert clean["count"] == 1
    assert clean["failures"] == []
    assert (project / "stills/sheet.png").is_file()
    assert not (project / "final").exists()


def test_cli_assemble_stills_exit_codes_and_output(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_render_picture(monkeypatch)
    _add_overlay(project, box=(120, 400, 400, 400), lavfi="color=red:s=320x160")

    assert cli.main(["assemble", str(project), "--stills", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "failed"
    assert payload["failed"] == 1
    assert payload["sheet"] == "stills/sheet.png"
    assert len(payload["failures"]) == 1

    assert cli.main(["assemble", str(project), "--stills"]) == 1
    captured = capsys.readouterr()
    assert f"Stills sheet: {project / 'stills/sheet.png'}" in captured.out
    assert "1 failed" in captured.out
    assert "fail: " in captured.err
    assert '"broll-photo"' in captured.err

    _add_overlay(project, box=(120, 400, 400, 200), lavfi="color=red:s=320x160")
    assert cli.main(["assemble", str(project), "--stills", "--json"]) == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["status"] == "verified"
    assert ok_payload["failed"] == 0

    assert cli.main(["assemble", str(project), "--stills"]) == 0
    ok_captured = capsys.readouterr()
    assert f"Stills sheet: {project / 'stills/sheet.png'}" in ok_captured.out
    assert "0 failed" in ok_captured.out
    assert ok_captured.err == ""


def test_assemble_refuses_stills_with_frames(
    project: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValidationError, match="cannot combine --stills with --frames"):
        stage.assemble(project, stills=True, frames=(0, 30))

    assert cli.main(["assemble", str(project), "--stills", "--frames", "0-30"]) == 2
    assert "cannot combine --stills with --frames" in capsys.readouterr().err


def test_face_check_maps_faces_through_zoom(
    project: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_elements(project, graphic(start={"time": 1.6}, hold_s=0.8))
    captions(project)
    graphics(project)
    music(project)

    cut_sha = receipt.sha256_file(project / "cut/cut.mp4")
    # Raw face sits at y in [1000, 1140]; at card midpoint (frame 60, peak of zoom
    # [15, 105) with peak_scale=1.10 around y=0), the mapped face shifts to y in [1100, 1254].
    raw_frame = (FaceBox(Box(480, 1000, 120, 140), 0.95, "detected"),)
    raw_faces = FacesData(
        "measured", None,
        VideoIdentity("cut.mp4", cut_sha, 120, Fraction(30), 1080, 1920),
        {"name": "fake"}, {"every": 2}, (raw_frame,) * 120, (),
    )
    monkeypatch.setattr(stills, "cached_cut_faces", lambda root, cut: raw_faces)

    zoom_el = ResolvedElement(
        "agent-zoom", "zoom", "agent", 15, 105, "front",
        {"peak_scale": 1.10, "center": [0.5, 0.0]},
    )
    base_snapshot = stage.assembly_snapshot(ProjectContext(project))
    snapshot = replace(
        base_snapshot,
        timeline=replace(
            base_snapshot.timeline,
            elements=(*base_snapshot.timeline.elements, zoom_el),
        ),
    )
    card = next(item for item in snapshot.title_layers if item["id"] == "agent-tag")
    center_x = (1080 - card["width"]) // 2

    # Overlaps raw face (y1=1030 > 1000) but clears the zoomed face (y1=1030 < 1100).
    clear_after_zoom = {**card, "x": center_x, "y": 1030 - card["height"]}
    doc_clear = _run_stills(
        project,
        snapshot=replace(snapshot, title_layers=[clear_after_zoom]),
        retained_name="retained-zoom-clear",
    )
    assert _check_map(doc_clear["stills"][0])["stills.face"]["status"] == "pass"
    assert doc_clear["failed"] == 0

    # Clears raw face (y=1180 > 1140) but overlaps the zoomed face (y=1180 < 1254).
    hit_after_zoom = {**card, "x": center_x, "y": 1180}
    doc_hit = _run_stills(
        project,
        snapshot=replace(snapshot, title_layers=[hit_after_zoom]),
        retained_name="retained-zoom-hit",
    )
    face_hit = _check_map(doc_hit["stills"][0])["stills.face"]
    assert face_hit["status"] == "fail"
    assert "covers the face at" in face_hit["message"]
    assert doc_hit["failed"] == 1


def test_face_check_skips_insert_empty_frames_and_mapping_errors(
    project: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_elements(project, graphic(start={"time": 0.7}, hold_s=0.6))
    captions(project)
    graphics(project)
    music(project)

    cut_sha = receipt.sha256_file(project / "cut/cut.mp4")
    raw_frame = (FaceBox(Box(480, 800, 120, 140), 0.95, "detected"),)
    raw_faces = FacesData(
        "measured", None,
        VideoIdentity("cut.mp4", cut_sha, 120, Fraction(30), 1080, 1920),
        {"name": "fake"}, {"every": 2}, (raw_frame,) * 120, (),
    )
    monkeypatch.setattr(stills, "cached_cut_faces", lambda root, cut: raw_faces)

    snapshot = stage.assembly_snapshot(ProjectContext(project))
    card = next(item for item in snapshot.title_layers if item["id"] == "agent-tag")
    on_raw_face = {**card, "x": (1080 - card["width"]) // 2, "y": 800}

    # Add a full-frame insert covering frames 15..45 onto the timeline so the card's
    # midpoint (frame 30) lands on a mapped frame with no faces; must not fail.
    image = overlay_image(project / "insert-cover.png", "color=green:s=1080x1920")
    insert_el = ResolvedElement(
        "broll-insert", "insert", "broll", 15, 45, "front",
        {"media": {"path": image.name, "sha256": receipt.sha256_file(image), "fit": "cover"},
         "motion": "still"},
    )
    snap_with_insert = replace(
        snapshot,
        title_layers=[on_raw_face],
        timeline=replace(snapshot.timeline, elements=(*snapshot.timeline.elements, insert_el)),
    )
    retained = project / "retained-insert-clear"
    tl_with_insert = replace(
        stage._retained(snapshot, retained),
        elements=(*stage._retained(snapshot, retained).elements, replace(
            insert_el,
            payload={**insert_el.payload,
                     "media": {**insert_el.payload["media"], "path": str(image)}},
        )),
    )
    doc_insert = stills.make_stills(project, snap_with_insert, retained, tl_with_insert)
    by_id = {item["id"]: item for item in doc_insert["stills"]}
    assert _check_map(by_id["agent-tag"])["stills.face"]["status"] == "pass"
    assert doc_insert["failed"] == 0

    # If picture_faces raises (e.g. stale captions for camera_3d), fall back to skipped
    # with the reason included instead of failing the stills step.
    def stale_captions(*args, **kwargs):
        raise stage.StaleStageError("captions")

    monkeypatch.setattr(stills, "picture_faces", stale_captions)
    doc_fallback = _run_stills(
        project,
        snapshot=replace(snapshot, title_layers=[on_raw_face]),
        retained_name="retained-map-error",
    )
    by_id_fb = {item["id"]: item for item in doc_fallback["stills"]}
    face_fb = _check_map(by_id_fb["agent-tag"])["stills.face"]
    assert face_fb["status"] == "skipped"
    assert "faces not measured" in face_fb["message"]
    assert "captions" in face_fb["message"]
    assert doc_fallback["failed"] == 0


def test_scroll_overlay_still_shows_midpoint_scroll_offset(project: Path) -> None:
    box = (120, 400, 400, 400)
    bx, by, bw, bh = box
    # 400x1600 tall page (4x box height) with distinct 200 px horizontal colour bands:
    # 0..200 red, 200..400 green, 400..600 blue, 600..800 yellow, 800..1600 cyan.
    page = overlay_image(
        project / "scroll-page.png",
        "color=red:s=400x1600,"
        "drawbox=x=0:y=200:w=400:h=200:c=green:t=fill,"
        "drawbox=x=0:y=400:w=400:h=200:c=blue:t=fill,"
        "drawbox=x=0:y=600:w=400:h=200:c=yellow:t=fill,"
        "drawbox=x=0:y=800:w=400:h=800:c=cyan:t=fill",
    )
    fragment = project / "scroll-overlay-fragment.json"
    write_json(fragment, {
        "schema": "yap-studio/timeline@1",
        "elements": [{
            "id": "broll-scroll",
            "kind": "overlay",
            "start": {"time": 0.2},
            "hold_s": 3.0,
            "media": {"path": page.name, "sha256": receipt.sha256_file(page)},
            "placement": "box",
            "box": list(box),
            "fit": "cover",
            "motion": "scroll",
        }],
    })
    resolved = add_timeline(project, fragment, lane="broll").require_valid()
    captions(project)
    graphics(project)
    music(project)

    item, = resolved.elements
    frames = item.end_frame - item.start_frame
    page_h = tall_box.page_height(400, 1600, bw)

    doc = _run_stills(project, retained_name="retained-scroll")
    assert doc["failed"] == 0, f"unexpected failures: {stills.failure_lines(doc)}"
    entry, = doc["stills"]
    assert entry["id"] == "broll-scroll"
    assert _check_map(entry)["stills.whole"]["status"] == "skipped"

    local_m = entry["frame"] - item.start_frame
    expected_offset = tall_box.scroll_offsets(frames, page_h, bh)[local_m]
    assert expected_offset == 388

    still_raw = ffmpeg.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(project / entry["image"]),
        "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], timeout_s=60, binary=True).stdout
    still_px = np.frombuffer(still_raw, dtype=np.uint8).reshape(1920, 1080, 3)
    box_px = still_px[by : by + bh, bx : bx + bw]

    # At offset 388: box rows 0..12 are green (388..400), rows 12..212 are blue (400..600),
    # and rows 212..400 are yellow (600..788). At offset 0 (top), rows 0..200 would be red.
    blue_band = box_px[40:180, 40:360]
    assert float(blue_band[:, :, 2].mean()) > 200.0
    assert float(blue_band[:, :, 0].mean()) < 40.0
    assert float(blue_band[:, :, 1].mean()) < 40.0

    yellow_band = box_px[240:380, 40:360]
    assert float(yellow_band[:, :, 0].mean()) > 200.0
    assert float(yellow_band[:, :, 1].mean()) > 200.0
    assert float(yellow_band[:, :, 2].mean()) < 40.0

    # Verify the band boundaries sit at the exact scroll offset (within 1 px for yuv420p chroma).
    blue_rows = np.flatnonzero(
        (box_px[:, 200, 2] > 180) & (box_px[:, 200, 0] < 60) & (box_px[:, 200, 1] < 60)
    )
    assert abs(int(blue_rows[0]) - (400 - expected_offset)) <= 1
    assert abs(int(blue_rows[-1]) - (600 - expected_offset - 1)) <= 1

    # Non-scroll drift overlays must still keep drift motion off in stills.
    drift_img = overlay_image(
        project / "drift-box.png",
        "color=red:s=400x400,drawbox=x=20:y=20:w=360:h=360:c=blue:t=fill",
    )
    drift_pngs: dict[str, bytes] = {}
    for motion in ("none", "drift"):
        write_json(fragment, {
            "schema": "yap-studio/timeline@1",
            "elements": [{
                "id": f"broll-{motion}",
                "kind": "overlay",
                "start": {"time": 0.2},
                "hold_s": 1.0,
                "media": {"path": drift_img.name, "sha256": receipt.sha256_file(drift_img)},
                "placement": "box",
                "box": list(box),
                "fit": "cover",
                "motion": motion,
            }],
        })
        add_timeline(project, fragment, lane="broll", replace_lane=True).require_valid()
        captions(project)
        graphics(project)
        music(project)
        motion_doc = _run_stills(project, retained_name=f"retained-{motion}")
        drift_pngs[motion] = (project / motion_doc["stills"][0]["image"]).read_bytes()
    assert drift_pngs["drift"] == drift_pngs["none"]

