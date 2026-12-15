"""Webcam bottom-corner caption lift for fixed and avoid_face placements."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from test_captions_render import _phrases, _style
from test_faces_mapping import _cut
from test_stage_captions import _disable_face_helper, make_project, set_elements
from test_timeline import write

from yap_studio import paths
from yap_studio.captions import CaptionWord, build_phrases
from yap_studio.faces.clearance import (
    CaptionPhrase,
    Layout,
    check_layout,
    face_clearance_px,
    gap_px,
)
from yap_studio.faces.mapping import map_picture_faces
from yap_studio.faces.model import Box
from yap_studio.project.receipts import StageRun, read_receipt
from yap_studio.project.status import ProjectContext, cut_inputs
from yap_studio.render.hyperframes import LayerResult
from yap_studio.stages import captions as caption_stage
from yap_studio.stages import green_screen as green
from yap_studio.stages.captions import (
    LayerPlan,
    apply_webcam_offsets,
    caption_band_geometry,
    caption_layer_plan,
    caption_layout,
    caption_offsets,
    caption_snapshot,
    captions,
    render_layer_plan,
)
from yap_studio.stages.timeline import ResolvedElement, ResolvedTimeline


@pytest.mark.parametrize(("shape", "size"), [("vertical", (1080, 1920)),
                                             ("horizontal", (1920, 1080))])
@pytest.mark.parametrize("corner", ["bottom_right", "bottom_left"])
def test_fixed_placement_lifts_bottom_corner_phrases_only(
    shape: str, size: tuple[int, int], corner: str,
) -> None:
    style = _style(placement="fixed")
    phrases = _phrases(style)
    plan = caption_layer_plan(phrases, style, frames=90, shape=shape)
    slots = json.loads(plan.variables["phrases"])
    geometry = caption_band_geometry(
        style.data["captions"],
        safe_bottom_px=style.data["internal"]["caption_safe_bottom_px"],
    )
    base_placements = caption_offsets(slots, geometry, None, style)
    assert [item["offset_px"] for item in base_placements] == [0, 0, 0]

    # Phrase 0 (0.2-0.7s, f6..21) overlaps bottom corner [0, 30);
    # phrase 1 (1.0-1.5s, f30..45) falls in off [30, 50);
    # phrase 2 (1.8-2.3s, f54..69) falls in top_left [50, 90).
    timeline = ResolvedTimeline(
        (
            ResolvedElement("cam-bot", "webcam", "agent", 0, 30, "front",
                            {"layout": "corner", "corner": corner}),
            ResolvedElement("cam-off", "webcam", "agent", 30, 50, "front",
                            {"layout": "off", "corner": "bottom_right"}),
            ResolvedElement("cam-top", "webcam", "agent", 50, 90, "front",
                            {"layout": "corner", "corner": "top_left"}),
        ),
        (), (), 90, 0, webcam=size,
    )
    lifted = apply_webcam_offsets(base_placements, plan, timeline, style)
    box = green.webcam_box(corner, size)
    clearance = face_clearance_px(style.data)
    expected_lift = math.floor(box.y - clearance - (plan.y + plan.height))

    assert lifted[0]["offset_px"] == expected_lift < 0
    assert lifted[0]["reason"] == "raised for webcam box"
    assert plan.y + plan.height + lifted[0]["offset_px"] <= box.y - clearance
    assert lifted[1]["offset_px"] == 0
    assert lifted[1]["reason"] == "kept: fixed caption placement"
    assert lifted[2]["offset_px"] == 0
    assert lifted[2]["reason"] == "kept: fixed caption placement"

    replanned = caption_layer_plan(
        phrases, style, frames=90,
        offsets=[item["offset_px"] for item in lifted], shape=shape,
    )
    assert replanned.y == plan.y + expected_lift
    assert [slot["offset_px"] for slot in json.loads(replanned.variables["phrases"])] == [
        expected_lift, 0, 0,
    ]


@pytest.mark.parametrize(("shape", "size"), [("vertical", (1080, 1920)),
                                             ("horizontal", (1920, 1080))])
@pytest.mark.parametrize(
    "payload",
    [
        {"layout": "corner", "corner": "top_left"},
        {"layout": "corner", "corner": "top_right"},
        {"layout": "full", "corner": "bottom_right"},
        {"layout": "off", "corner": "bottom_right"},
    ],
)
def test_top_corners_full_off_and_no_webcam_keep_zero(
    shape: str, size: tuple[int, int], payload: dict[str, str],
) -> None:
    style = _style(placement="fixed")
    phrases = _phrases(style)
    plan = caption_layer_plan(phrases, style, frames=90, shape=shape)
    slots = json.loads(plan.variables["phrases"])
    geometry = caption_band_geometry(
        style.data["captions"],
        safe_bottom_px=style.data["internal"]["caption_safe_bottom_px"],
    )
    base = caption_offsets(slots, geometry, None, style)

    timeline = ResolvedTimeline(
        (ResolvedElement("cam", "webcam", "agent", 0, 90, "front", payload),),
        (), (), 90, 0, webcam=size,
    )
    assert apply_webcam_offsets(base, plan, timeline, style) == base

    no_webcam = ResolvedTimeline((), (), (), 90, 0, webcam=None)
    assert apply_webcam_offsets(base, plan, no_webcam, style) == base


def test_webcam_lift_respects_existing_higher_offset_and_middle_position() -> None:
    style = _style(placement="avoid_face")
    phrases = _phrases(style)
    plan = caption_layer_plan(phrases, style, frames=90, shape="vertical")
    box = green.webcam_box("bottom_right", (1080, 1920))
    clearance = face_clearance_px(style.data)
    needed = math.floor(box.y - clearance - (plan.y + plan.height))
    assert needed < 0

    timeline = ResolvedTimeline((), (), (), 90, 0, webcam=(1080, 1920))
    existing = [
        {"slot": 0, "text": "First phrase.", "offset_px": needed - 120,
         "reason": "moved up to clear head"},
        {"slot": 1, "text": "Second phrase.", "offset_px": -20,
         "reason": "moved up 20 px"},
        {"slot": 2, "text": "Third phrase.", "offset_px": 0,
         "reason": "kept: clear of the head"},
    ]
    lifted = apply_webcam_offsets(existing, plan, timeline, style)
    assert lifted[0] == existing[0]
    assert lifted[1]["offset_px"] == needed
    assert lifted[1]["reason"] == "raised for webcam box"
    assert lifted[2]["offset_px"] == needed
    assert lifted[2]["reason"] == "raised for webcam box"

    # A middle-positioned caption already above box.y - clearance is not pushed down.
    middle_style = _style(placement="fixed", position="middle", top_px=1180)
    middle_plan = caption_layer_plan(phrases, middle_style, frames=90, shape="vertical")
    assert middle_plan.y + middle_plan.height <= box.y - clearance
    middle_base = [
        {"slot": i, "text": f"p{i}", "offset_px": 0, "reason": "kept: fixed caption placement"}
        for i in range(3)
    ]
    assert apply_webcam_offsets(middle_base, middle_plan, timeline, middle_style) == middle_base


@pytest.mark.parametrize(("shape", "size"), [("horizontal", (1920, 1080)),
                                             ("vertical", (1080, 1920))])
def test_captions_stage_lifts_bottom_webcam_and_preserves_no_webcam(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: str,
    size: tuple[int, int],
) -> None:
    _disable_face_helper(monkeypatch)
    rendered_plans: list[LayerPlan] = []

    def fake_render(plan: LayerPlan, _work: Path, out: Path, **_kwargs: object) -> LayerResult:
        rendered_plans.append(plan)
        out.write_bytes(b"synthetic-caption-layer")
        return LayerResult(out, plan.frames, plan.width, plan.height, plan.frames / 30)

    monkeypatch.setattr(caption_stage, "render_layer_plan", fake_render)
    root = make_project(tmp_path, trailing_picture=False)

    style_data = json.loads((root / "style.json").read_bytes())
    style_data["captions"]["placement"] = "fixed"
    write(root / "style.json", style_data)

    project_data = json.loads((root / "project.json").read_bytes())
    project_data["shape"] = shape
    project_data["video_type"] = "screen_recording"
    write(root / "project.json", project_data)

    def record_cut() -> None:
        previous_cut = read_receipt(root / "cut")
        assert previous_cut is not None
        with StageRun(root, "cut") as run:
            for name, digest in cut_inputs(ProjectContext(root)).items():
                run.record_inputs(name, digest)
            run.outputs.update({item["path"]: item for item in previous_cut["outputs"]})
            run.finish(extra={"plan": previous_cut["plan"]})

    record_cut()

    # Without a webcam: no picture:layouts input, no offsets, byte-identical plan.
    no_cam_snapshot = caption_snapshot(ProjectContext(root))
    assert "picture:layouts" not in no_cam_snapshot.inputs
    captions(root)
    no_cam_receipt = read_receipt(root / "captions")
    assert no_cam_receipt is not None
    assert no_cam_receipt["caption_placement"]["phrases"] == []
    assert no_cam_receipt["caption_placement"]["kept_phrases"] == len(no_cam_snapshot.phrases)
    assert no_cam_receipt["layer"]["y"] == no_cam_snapshot.plan.y
    assert no_cam_receipt["layer"]["height"] == no_cam_snapshot.plan.height

    # Attach a webcam: frames [0, 30) default bottom_right (phrase 0 at 0.1-0.45s),
    # frames [30, 90) top_left (phrase 1 at 1.5-1.9s).
    project_data["takes"][0]["webcam"] = project_data["takes"][0]["path"]
    project_data["takes"][0]["webcam_offset_s"] = 0.0
    write(root / "project.json", project_data)
    record_cut()
    set_elements(root, {
        "id": "agent-cam-top", "kind": "webcam", "lane": "agent",
        "start": {"time": 1.0}, "end": {"time": 3.0},
        "layout": "corner", "corner": "top_left",
    })

    rendered_plans.clear()
    cam_context = ProjectContext(root)
    cam_snapshot = caption_snapshot(cam_context)
    cam_style = cam_context.render_style()
    captions(root)
    cam_receipt = read_receipt(root / "captions")
    assert cam_receipt is not None

    box = green.webcam_box("bottom_right", size)
    clearance = face_clearance_px(cam_style.data)
    expected_lift = math.floor(
        box.y - clearance - (cam_snapshot.plan.y + cam_snapshot.plan.height)
    )
    assert expected_lift < 0

    phrases_report = cam_receipt["caption_placement"]["phrases"]
    assert len(phrases_report) == 1
    assert phrases_report[0]["slot"] == 0
    assert phrases_report[0]["offset_px"] == expected_lift
    assert phrases_report[0]["reason"] == "raised for webcam box"
    assert cam_receipt["caption_placement"]["kept_phrases"] == 1

    assert cam_receipt["layer"]["y"] == cam_snapshot.plan.y + expected_lift
    assert cam_snapshot.plan.y + cam_snapshot.plan.height + expected_lift <= box.y - clearance
    assert len(rendered_plans) == 1
    rendered_slots = json.loads(rendered_plans[0].variables["phrases"])
    assert [slot["offset_px"] for slot in rendered_slots] == [expected_lift, 0]


@pytest.mark.parametrize(("shape", "size"), [("horizontal", (1920, 1080)),
                                             ("vertical", (1080, 1920))])
def test_check_layout_clears_lifted_caption_and_flags_overlap(
    shape: str, size: tuple[int, int],
) -> None:
    width, height = size
    cut = _cut(60)
    cut = replace(cut, video=replace(cut.video, width=width, height=height))
    timeline = ResolvedTimeline((), (), (), 60, 0, webcam=size)
    mapped, _ = map_picture_faces(cut, timeline, zooms=(), video=cut.video)
    box = green.webcam_box("bottom_right", size)
    style = _style(placement="fixed")
    clearance = face_clearance_px(style.data)

    # Bottom exactly face_clearance_px above box.y clears the webcam box with no face violation.
    caption_h = 94
    clear_box = Box(400, box.y - clearance - caption_h, width - 500, caption_h)
    assert clear_box.x1 > box.x
    clear_layout = Layout(
        width, height, (),
        (CaptionPhrase("caption-0", "Clear phrase", (clear_box,), 6, 21),),
    )
    clear_report = check_layout(mapped, clear_layout, margin_px=clearance)
    assert clear_report.status == "pass"
    assert [item for item in clear_report.violations if item.kind == "face"] == []

    # Overlapping the webcam box reports a face violation.
    overlap_box = Box(400, box.y + 10, width - 500, caption_h)
    overlap_layout = Layout(
        width, height, (),
        (CaptionPhrase("caption-0", "Overlapping phrase", (overlap_box,), 6, 21),),
    )
    overlap_report = check_layout(mapped, overlap_layout, margin_px=clearance)
    assert overlap_report.status == "fail"
    face_violations = [item for item in overlap_report.violations if item.kind == "face"]
    assert len(face_violations) == 1
    assert face_violations[0].target_id == "caption-0"


@pytest.mark.render
@pytest.mark.parametrize(("shape", "size"), [("horizontal", (1920, 1080)),
                                             ("vertical", (1080, 1920))])
def test_real_render_lifted_caption_boxes_clear_webcam_box(
    tmp_path: Path, shape: str, size: tuple[int, int],
) -> None:
    style = _style(
        highlight="none", placement="fixed", size_px=76,
        max_words_per_phrase=8, max_characters_per_phrase=48,
    )
    words = [
        CaptionWord(f"w{i}", word, 0.1 + i * 0.1, 0.2 + i * 0.1)
        for i, word in enumerate(
            ("Wide", "caption", "reaches", "into", "the", "corner.")
        )
    ]
    phrases = build_phrases(words, style.data["captions"])
    assert len(phrases) == 1

    baseline = caption_layer_plan(phrases, style, frames=30, shape=shape)
    slots = json.loads(baseline.variables["phrases"])
    geometry = caption_band_geometry(
        style.data["captions"],
        safe_bottom_px=style.data["internal"]["caption_safe_bottom_px"],
    )
    timeline = ResolvedTimeline((), (), (), 30, 0, webcam=size)
    placements = apply_webcam_offsets(
        caption_offsets(slots, geometry, None, style), baseline, timeline, style,
    )
    assert placements[0]["offset_px"] < 0
    assert placements[0]["reason"] == "raised for webcam box"

    lifted_plan = caption_layer_plan(
        phrases, style, frames=30,
        offsets=[item["offset_px"] for item in placements], shape=shape,
    )
    with paths.operation():
        rendered = render_layer_plan(
            lifted_plan, tmp_path / f"lifted-{shape}", tmp_path / f"lifted-{shape}.mov",
        )
    layout = caption_layout(rendered.checks, lifted_plan)
    assert layout["measured"] is True
    assert len(layout["captions"]) == 1

    box = green.webcam_box("bottom_right", size)
    webcam_rect = Box(box.x, box.y, box.width, box.height)
    clearance = face_clearance_px(style.data)
    boxes = layout["captions"][0]["boxes"]
    # Confirm the unlifted phrase would overlap the webcam box horizontally and vertically.
    assert max(b["x"] + b["w"] for b in boxes) > box.x
    assert max(b["y"] + b["h"] for b in boxes) - placements[0]["offset_px"] > box.y
    for measured_box in boxes:
        glyph = Box(measured_box["x"], measured_box["y"], measured_box["w"], measured_box["h"])
        assert glyph.y1 <= box.y - clearance
        assert gap_px(glyph, webcam_rect) >= clearance

    cut = _cut(30)
    cut = replace(cut, video=replace(cut.video, width=size[0], height=size[1]))
    mapped, _ = map_picture_faces(cut, timeline, zooms=(), video=cut.video)
    report = check_layout(mapped, Layout.from_dict(layout), margin_px=clearance)
    assert report.status == "pass"
    assert [item for item in report.violations if item.kind == "face"] == []
