"""Partial caption layer rendering, fallback reasons, and frame-exact reuse."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import synth
from test_cli_captions import fake_layers as fake_layers
from test_stage_captions import _disable_face_helper, set_elements
from test_stage_captions import no_face_helper as no_face_helper
from test_timeline import write

from yap_studio import ffmpeg, receipt
from yap_studio.captions import phrase_keys
from yap_studio.errors import OutputPathError
from yap_studio.project.receipts import StageRun, read_receipt
from yap_studio.project.status import (
    ProjectContext,
    cut_inputs,
    fillers_inputs,
    ingest_inputs,
)
from yap_studio.stages import captions as caption_stage
from yap_studio.stages.captions import (
    LayerAssets,
    LayerPlan,
    add_caption_halos,
    caption_frame_window,
    caption_render_span,
    caption_snapshot,
    captions,
    layer_identity,
)


def _packet_hashes(path: Path) -> list[str]:
    result = ffmpeg.run(
        ["ffmpeg", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "framemd5", "-"],
        timeout_s=60,
    )
    return [
        line.split(",")[-1].strip()
        for line in result.stdout.splitlines()
        if line and not line.startswith("#")
    ]


def _make_long_project(root: Path, *, seconds: int = 10) -> Path:
    """Build a synthetic 10 s project with three widely separated caption phrases."""
    frames = seconds * 30
    source = synth.calib_source(root / "source.mov", seconds=seconds, size="160x90")
    write(root / "project.json", {
        "schema": "yap-studio/project@1",
        "name": "partial-sample",
        "style": "style.json",
        "asr": {"engine": "none"},
        "takes": [{"id": "t1", "path": source.name}],
        "word_fixes": {},
    })
    write(root / "style.json", {
        "schema_version": 1,
        "name": "Partial style",
        "captions": {"size_px": 48, "highlight_style": "underline"},
        "hook": {"style": "quiet_serif", "duration_s": 1.1, "size_px": 48},
    })
    inputs = ingest_inputs(ProjectContext(root))
    words = [
        {"id": f"t1:{i}", "text": text, "start": start, "end": end}
        for i, (text, start, end) in enumerate([
            ("First", 0.4, 0.6), ("phrase.", 0.65, 0.9),
            ("Middle", 4.6, 4.9), ("words.", 5.0, 5.4),
            ("Final", 8.5, 8.8), ("lines.", 8.9, 9.3),
        ])
    ]
    staged = write(root / "staged-words.json", {
        "schema": "yap-studio/words@1",
        "take": "t1",
        "take_sha256": inputs["take:t1"],
        "time_base": "source",
        "audio_offset_s": 0,
        "engine": "none",
        "model": None,
        "transcript_sha256": "1" * 64,
        "words": words,
    })
    with StageRun(root, "ingest") as run:
        for name, digest in inputs.items():
            run.record_inputs(name, digest)
        run.replace_output(root / "ingest/t1/words.json", staged)
        run.finish()
    hashes = {"t1": receipt.sha256_file(root / "ingest/t1/words.json")}
    write(root / "edit.json", {
        "schema": "yap-studio/edit@1",
        "words_sha256": hashes,
        "end_hold_s": 0.5,
        "segments": [{"id": "s1", "take": "t1", "from": {"word": "t1:0"},
                      "to": {"word": "t1:5"}}],
    })
    inputs = fillers_inputs(ProjectContext(root))
    staged = write(root / "staged-removals.json", {
        "schema": "yap-studio/removals@1",
        "removals": [],
    })
    with StageRun(root, "fillers") as run:
        for name, digest in inputs.items():
            run.record_inputs(name, digest)
        run.replace_output(root / "removals.json", staged)
        run.finish()
    inputs = cut_inputs(ProjectContext(root))
    staged = write(root / "staged-cut-words.json", {
        "schema": "yap-studio/cut-words@1",
        "time_base": "output",
        "words_sha256": hashes,
        "words": [{**word, "segment": "s1"} for word in words],
    })
    with StageRun(root, "cut") as run:
        for name, digest in inputs.items():
            run.record_inputs(name, digest)
        run.replace_output(root / "cut/cut-words.json", staged)
        staged_video = root / "staged-cut.mp4"
        staged_video.write_bytes(source.read_bytes())
        run.replace_output(root / "cut/cut.mp4", staged_video)
        run.finish(extra={"plan": {"total_frames": frames}})
    return root


def _republish_cut(
    root: Path,
    *,
    total_frames: int,
    words: list[dict[str, Any]] | None = None,
    video: Path | None = None,
) -> None:
    previous = read_receipt(root / "cut")
    assert previous is not None
    with StageRun(root, "cut") as run:
        for name, digest in previous["inputs"].items():
            run.record_inputs(name, digest)
        run.outputs.update({item["path"]: item for item in previous["outputs"]})
        if words is not None:
            doc = json.loads((root / "cut/cut-words.json").read_bytes())
            doc["words"] = words
            staged = write(root / "staged-updated-cut-words.json", doc)
            run.replace_output(root / "cut/cut-words.json", staged)
        if video is not None:
            staged_video = root / "staged-updated-cut.mp4"
            staged_video.write_bytes(video.read_bytes())
            run.replace_output(root / "cut/cut.mp4", staged_video)
        run.finish(extra={"plan": {**previous["plan"], "total_frames": total_frames}})


def test_partial_render_on_word_fix_preserves_packets_outside_span(
    tmp_path: Path, fake_layers: list[dict],
) -> None:
    root = _make_long_project(tmp_path)
    first = captions(root)
    assert first["render"] == {"mode": "full", "reason": "no_previous_layer"}
    assert read_receipt(root / "captions")["render"] == first["render"]
    assert fake_layers[0]["span"] is None and fake_layers[0]["base"] is None

    layer_path = root / "captions/captions.mov"
    before_hashes = _packet_hashes(layer_path)
    assert len(before_hashes) == 300

    project = json.loads((root / "project.json").read_bytes())
    project["word_text_fixes"] = {"t1:2": "Center"}
    write(root / "project.json", project)

    second = captions(root)
    assert not second["noop"]
    # Middle phrase runs 4.6..6.0 (build_phrases tail hold) -> frames [139, 180)
    # -> +/-15 = [124, 195) -> snapped outward to multiples of 30 = [120, 210).
    expected_span = (120, 210)
    assert second["render"] == {"mode": "partial", "frames": [120, 210]}
    record = read_receipt(root / "captions")
    assert record["render"] == second["render"]
    assert "layer_identity" in record
    assert fake_layers[1]["span"] == expected_span
    assert fake_layers[1]["base"] == layer_path

    # Span covers the changed phrase and excludes the other two phrases.
    slots = json.loads(fake_layers[1]["variables"]["phrases"])
    p0 = caption_frame_window(slots[0]["start"], slots[0]["end"], fps=30, layer_start=0)
    p1 = caption_frame_window(slots[1]["start"], slots[1]["end"], fps=30, layer_start=0)
    p2 = caption_frame_window(slots[2]["start"], slots[2]["end"], fps=30, layer_start=0)
    assert expected_span[0] <= p1[0] and p1[1] <= expected_span[1]
    assert p0[1] <= expected_span[0] and expected_span[1] <= p2[0]

    # Every frame outside [120, 210) is byte-identical to the previous layer.
    after_hashes = _packet_hashes(layer_path)
    assert len(after_hashes) == 300
    assert after_hashes[:120] == before_hashes[:120]
    assert after_hashes[210:] == before_hashes[210:]

    info = ffmpeg.probe(layer_path)
    assert info.video_frames == 300
    assert (info.color_space, info.color_transfer, info.color_primaries) == (
        "bt709", "bt709", "bt709",
    )


def test_partial_render_on_card_edit_halo_drop_and_readd(
    tmp_path: Path, fake_layers: list[dict],
) -> None:
    root = _make_long_project(tmp_path)
    card = {
        "id": "agent-card",
        "kind": "graphic",
        "template": "quote",
        "slots": {"text": "First card copy"},
        "start": {"time": 4.4},
        "hold_s": 1.2,
    }
    set_elements(root, card)
    snapshot = caption_snapshot(ProjectContext(root))
    keys = phrase_keys([phrase.word_ids for phrase in snapshot.phrases])
    windows = dict(zip(keys, snapshot.windows, strict=True))
    middle_key = keys[1]
    assert add_caption_halos(
        root,
        [{"key": middle_key, "text": snapshot.phrases[1].text, "ratio": 1.5}],
        windows,
    ) == [middle_key]

    first = captions(root)
    assert first["render"] == {"mode": "full", "reason": "no_previous_layer"}
    first_slots = json.loads(fake_layers[0]["variables"]["phrases"])
    assert [slot.get("backing") for slot in first_slots] == [None, "shadow", None]

    layer_path = root / "captions/captions.mov"
    before_hashes = _packet_hashes(layer_path)

    # Editing the card over phrase 1 changes its halo window, dropping its shadow backing.
    set_elements(root, {**card, "slots": {"text": "Edited card copy"}})
    second = captions(root)
    assert second["render"] == {"mode": "partial", "frames": [120, 210]}
    assert fake_layers[1]["span"] == (120, 210)
    second_slots = json.loads(fake_layers[1]["variables"]["phrases"])
    assert [slot.get("backing") for slot in second_slots] == [None, None, None]
    after_drop = _packet_hashes(layer_path)
    assert len(after_drop) == 300
    assert after_drop[:120] == before_hashes[:120]
    assert after_drop[210:] == before_hashes[210:]

    # Re-adding the halo for the new window renders partially again.
    snapshot2 = caption_snapshot(ProjectContext(root))
    windows2 = dict(zip(keys, snapshot2.windows, strict=True))
    assert add_caption_halos(
        root,
        [{"key": middle_key, "text": snapshot2.phrases[1].text, "ratio": 1.5}],
        windows2,
    ) == [middle_key]
    third = captions(root)
    assert third["render"] == {"mode": "partial", "frames": [120, 210]}
    assert fake_layers[2]["span"] == (120, 210)
    third_slots = json.loads(fake_layers[2]["variables"]["phrases"])
    assert [slot.get("backing") for slot in third_slots] == [None, "shadow", None]
    after_readd = _packet_hashes(layer_path)
    assert len(after_readd) == 300
    assert after_readd[:120] == before_hashes[:120]
    assert after_readd[210:] == before_hashes[210:]


def test_length_change_forces_full_render(
    tmp_path: Path, fake_layers: list[dict],
) -> None:
    root = _make_long_project(tmp_path, seconds=10)
    assert captions(root)["render"] == {"mode": "full", "reason": "no_previous_layer"}

    longer = synth.calib_source(root / "longer.mov", seconds=11, size="160x90")
    _republish_cut(root, total_frames=330, video=longer)

    second = captions(root)
    assert second["render"] == {"mode": "full", "reason": "length_changed"}
    assert read_receipt(root / "captions")["render"] == second["render"]
    assert fake_layers[1]["span"] is None and fake_layers[1]["base"] is None


@pytest.mark.parametrize("change", ["shift", "gap"])
def test_timing_change_forces_full_render(
    tmp_path: Path, fake_layers: list[dict], change: str,
) -> None:
    root = _make_long_project(tmp_path, seconds=10)
    assert captions(root)["render"] == {"mode": "full", "reason": "no_previous_layer"}

    if change == "shift":
        words = json.loads((root / "cut/cut-words.json").read_bytes())["words"]
        words[2]["start"] = 4.75
        _republish_cut(root, total_frames=300, words=words)
    else:
        set_elements(root, {
            "id": "agent-gap",
            "kind": "caption_gap",
            "start": {"time": 4.5},
            "hold_s": 1.0,
        })

    second = captions(root)
    assert second["render"] == {"mode": "full", "reason": "timing_changed"}
    assert read_receipt(root / "captions")["render"] == second["render"]
    assert fake_layers[1]["span"] is None and fake_layers[1]["base"] is None


def test_missing_or_edited_previous_layer_falls_back_to_no_previous_layer(
    tmp_path: Path, fake_layers: list[dict],
) -> None:
    root = _make_long_project(tmp_path, seconds=10)
    first = captions(root)
    assert first["render"] == {"mode": "full", "reason": "no_previous_layer"}
    assert fake_layers[0]["span"] is None

    layer_path = root / "captions/captions.mov"
    # Removing the previous layer on disk falls back to a full render with no_previous_layer.
    layer_path.unlink()
    project = json.loads((root / "project.json").read_bytes())
    project["word_text_fixes"] = {"t1:2": "Center"}
    write(root / "project.json", project)

    second = captions(root)
    assert second["render"] == {"mode": "full", "reason": "no_previous_layer"}
    assert read_receipt(root / "captions")["render"] == second["render"]
    assert fake_layers[1]["span"] is None and fake_layers[1]["base"] is None

    # Editing captions.mov on disk breaks the owned sha256: the stage must not splice from it.
    layer_path.write_bytes(b"hand edited caption layer")
    project["word_text_fixes"] = {"t1:2": "Midpoint"}
    write(root / "project.json", project)
    with pytest.raises(OutputPathError):
        captions(root)
    assert fake_layers[2]["span"] is None and fake_layers[2]["base"] is None
    assert layer_path.read_bytes() == b"hand edited caption layer"


def test_force_renders_full_layer_even_when_only_one_phrase_changed(
    tmp_path: Path, fake_layers: list[dict],
) -> None:
    root = _make_long_project(tmp_path, seconds=10)
    captions(root)

    project = json.loads((root / "project.json").read_bytes())
    project["word_text_fixes"] = {"t1:2": "Center"}
    write(root / "project.json", project)

    forced = captions(root, force=True)
    assert not forced["noop"]
    assert forced["render"] == {"mode": "full", "reason": "forced"}
    assert read_receipt(root / "captions")["render"] == forced["render"]
    assert fake_layers[1]["span"] is None and fake_layers[1]["base"] is None


def test_stage_fallback_reasons_whole_layer_no_phrase_and_layer_changed(
    tmp_path: Path, fake_layers: list[dict],
) -> None:
    root = _make_long_project(tmp_path, seconds=10)
    captions(root)

    # Stale inputs without changing any phrase or static layer fields -> no_phrase_changed.
    style = json.loads((root / "style.json").read_bytes())
    style["graphics"] = {"face_clearance_px": 48}
    write(root / "style.json", style)
    unchanged = captions(root)
    assert unchanged["render"] == {"mode": "full", "reason": "no_phrase_changed"}
    assert read_receipt(root / "captions")["render"] == unchanged["render"]
    assert fake_layers[1]["span"] is None

    # Change both first and last phrases -> contiguous span widens to [0, 300) -> span_whole_layer.
    project = json.loads((root / "project.json").read_bytes())
    project["word_text_fixes"] = {"t1:0": "Opening", "t1:4": "Closing"}
    write(root / "project.json", project)
    whole = captions(root)
    assert whole["render"] == {"mode": "full", "reason": "span_whole_layer"}
    assert read_receipt(root / "captions")["render"] == whole["render"]
    assert fake_layers[2]["span"] is None

    # Change style -> static identity changes -> layer_changed.
    style["captions"]["highlight_style"] = "color"
    write(root / "style.json", style)
    styled = captions(root)
    assert styled["render"] == {"mode": "full", "reason": "layer_changed"}
    assert read_receipt(root / "captions")["render"] == styled["render"]
    assert fake_layers[3]["span"] is None


def _identity(
    *,
    frames: int = 300,
    static: str = "s" * 64,
    slots: list[list[Any]] | None = None,
) -> dict[str, Any]:
    if slots is None:
        slots = [
            [0.4, 0.9, "a" * 64],
            [4.6, 5.4, "b" * 64],
            [8.5, 9.3, "c" * 64],
        ]
    return {"frames": frames, "static": static, "slots": slots}


@pytest.mark.parametrize(
    ("previous", "layer_ok", "expected_reason"),
    [
        (None, True, "no_previous_layer"),
        ({"status": "verified", "layer_identity": _identity()}, False, "no_previous_layer"),
        ({"layer_identity": _identity()}, True, "no_previous_layer"),
        ({"status": "publishing", "layer_identity": _identity()}, True, "no_previous_layer"),
        ({"status": "verified"}, True, "no_previous_layer"),
        ({"status": "verified", "layer_identity": {"frames": "bad", "static": "s", "slots": []}},
         True, "no_previous_layer"),
        (
            {"status": "verified", "layer_identity": {
                "frames": 300, "static": "s", "slots": [[True, 1.0, "a"]],
            }},
            True,
            "no_previous_layer",
        ),
        ({"status": "verified", "layer_identity": _identity(frames=330)}, True, "length_changed"),
        (
            {"status": "verified", "layer_identity": _identity(static="x" * 64)},
            True,
            "layer_changed",
        ),
        (
            {"status": "verified", "layer_identity": _identity(slots=[
                [0.4, 0.9, "a" * 64], [4.6, 5.4, "b" * 64],
            ])},
            True,
            "timing_changed",
        ),
        (
            {"status": "verified", "layer_identity": _identity(slots=[
                [0.4, 0.9, "x" * 64], [4.6, 5.5, "b" * 64], [8.5, 9.3, "c" * 64],
            ])},
            True,
            "timing_changed",
        ),
        (
            {"status": "verified", "layer_identity": _identity(slots=[
                [0.4, 0.9, "a" * 64], [4.6, 5.4, "b" * 64], [8.5, 9.3, "c" * 64],
            ])},
            True,
            "no_phrase_changed",
        ),
    ],
)
def test_caption_render_span_fallback_reasons(
    previous: dict[str, Any] | None, layer_ok: bool, expected_reason: str,
) -> None:
    span, render = caption_render_span(previous, _identity(), layer_ok=layer_ok, fps=30)
    assert span is None
    assert render == {"mode": "full", "reason": expected_reason}


@pytest.mark.parametrize(
    ("frames", "fps", "changed_indices", "slots", "expected_span", "expected_render"),
    [
        # Middle phrase: [139, 162) -> +/-15 = [124, 177) -> snapped [120, 180).
        (
            300, 30, {1},
            [[0.4, 0.9, "a"], [4.6, 5.4, "b"], [8.5, 9.3, "c"]],
            (120, 180), {"mode": "partial", "frames": [120, 180]},
        ),
        # Exact multiple-of-fps boundaries after +/-15:
        # start=44/30 -> win_start=45 -> -15=30 -> 30; end=75/30 -> win_end=75 -> +15=90 -> 90.
        (
            300, 30, {0},
            [[44 / 30, 75 / 30, "a"], [8.0, 9.0, "b"]],
            (30, 90), {"mode": "partial", "frames": [30, 90]},
        ),
        # One frame outside multiple-of-fps boundary snaps outward an extra second:
        # start=43/30 -> win_start=44 -> -15=29 -> 0; end=76/30 -> win_end=76 -> +15=91 -> 120.
        (
            300, 30, {0},
            [[43 / 30, 76 / 30, "a"], [8.0, 9.0, "b"]],
            (0, 120), {"mode": "partial", "frames": [0, 120]},
        ),
        # Clamps start to 0 when phrase is near beginning.
        (
            300, 30, {0},
            [[0.1, 0.4, "a"], [5.0, 6.0, "b"]],
            (0, 30), {"mode": "partial", "frames": [0, 30]},
        ),
        # Clamps end to non-multiple-of-fps frames (295).
        (
            295, 30, {1},
            [[0.5, 1.0, "a"], [8.6, 9.7, "b"]],
            (240, 295), {"mode": "partial", "frames": [240, 295]},
        ),
        # Contiguous union of two changed slots [1] and [2]:
        # [3.0, 3.5] -> [91, 105), [6.0, 6.5] -> [181, 195) -> +/-15 = [76, 210) -> [60, 210).
        (
            300, 30, {1, 2},
            [[0.2, 0.5, "a"], [3.0, 3.5, "b"], [6.0, 6.5, "c"], [9.0, 9.5, "d"]],
            (60, 210), {"mode": "partial", "frames": [60, 210]},
        ),
        # Two changed slots whose widened union covers [0, frames) -> span_whole_layer.
        (
            300, 30, {0, 2},
            [[0.4, 0.9, "a"], [4.6, 5.4, "b"], [8.5, 9.3, "c"]],
            None, {"mode": "full", "reason": "span_whole_layer"},
        ),
        # Works at non-30 fps (24 fps):
        # [2.0, 2.5] -> win=[49, 60) -> +/-15 = [34, 75) -> multiples of 24 = [24, 96).
        (
            240, 24, {1},
            [[0.2, 0.5, "a"], [2.0, 2.5, "b"], [8.0, 8.5, "c"]],
            (24, 96), {"mode": "partial", "frames": [24, 96]},
        ),
    ],
)
def test_caption_render_span_snapping_and_clamping(
    frames: int,
    fps: int,
    changed_indices: set[int],
    slots: list[list[Any]],
    expected_span: tuple[int, int] | None,
    expected_render: dict[str, Any],
) -> None:
    prev_slots = [list(slot) for slot in slots]
    curr_slots = [
        [slot[0], slot[1], slot[2] + "-changed" if idx in changed_indices else slot[2]]
        for idx, slot in enumerate(slots)
    ]
    previous = {"status": "verified", "layer_identity": _identity(frames=frames, slots=prev_slots)}
    current = _identity(frames=frames, slots=curr_slots)
    span, render = caption_render_span(previous, current, layer_ok=True, fps=fps)
    assert span == expected_span
    assert render == expected_render


def test_layer_identity_separates_static_inputs_from_phrase_slots() -> None:
    assets = LayerAssets(
        html="<html>v1</html>",
        metadata=json.dumps({"version": 1}).encode("utf-8"),
        font_css="@font-face {}",
        font_files=(("font.woff2", b"font-bytes-v1"),),
    )
    slots = [
        {"start": 0.4, "end": 0.9, "words": [{"id": "t1:0", "text": "First"}]},
        {"start": 4.6, "end": 5.4, "words": [{"id": "t1:1", "text": "Middle"}]},
    ]
    plan = LayerPlan(
        "captions", 0, 1200, 1080, 300, 0, 300,
        {"size_px": 48, "fps": 30, "phrases": json.dumps(slots)},
    )
    base = layer_identity(plan, assets)
    assert base["frames"] == 300
    assert len(base["slots"]) == 2

    # Changing a phrase's text, backing, or offset keeps static and other slots identical.
    edited_slots = [
        slots[0],
        {**slots[1], "backing": "shadow", "offset_px": -40},
    ]
    edited_plan = replace(plan, variables={**plan.variables, "phrases": json.dumps(edited_slots)})
    edited = layer_identity(edited_plan, assets)
    assert edited["static"] == base["static"]
    assert edited["slots"][0] == base["slots"][0]
    assert edited["slots"][1][:2] == base["slots"][1][:2]
    assert edited["slots"][1][2] != base["slots"][1][2]

    # Changing box, template, shape, non-phrase variables, fonts, or template html changes static.
    for mutated_plan, mutated_assets in [
        (replace(plan, x=10), assets),
        (replace(plan, y=1210), assets),
        (replace(plan, width=1060), assets),
        (replace(plan, height=320), assets),
        (replace(plan, start_frame=30), assets),
        (replace(plan, template="other"), assets),
        (replace(plan, shape="horizontal"), assets),
        (replace(plan, variables={**plan.variables, "size_px": 52}), assets),
        (plan, replace(assets, html="<html>v2</html>")),
        (plan, replace(assets, font_files=(("font.woff2", b"font-bytes-v2"),))),
    ]:
        assert layer_identity(mutated_plan, mutated_assets)["static"] != base["static"]


def test_render_layer_plan_omits_span_and_base_when_span_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    def strict_fake(
        composition_dir: Path,
        out: Path,
        *,
        frames: int,
        variables: dict[str, Any],
        fps: int = 30,
        workers: int | str = 1,
        browser_gpu: bool = True,
    ) -> Any:
        seen.append({"frames": frames, "fps": fps, "workers": workers, "browser_gpu": browser_gpu})
        return caption_stage.hyperframes.LayerResult(out, frames, 1080, 300, frames / fps)

    monkeypatch.setattr(caption_stage.hyperframes, "render_layer", strict_fake)
    plan = LayerPlan(
        "captions", 0, 1200, 1080, 300, 0, 90,
        {"font_name": "Inter", "fps": 30, "phrases": "[]"},
    )
    caption_stage.render_layer_plan(plan, tmp_path, tmp_path / "out.mov")
    assert len(seen) == 1


@pytest.mark.render
def test_real_partial_render_when_last_phrase_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()
    _disable_face_helper(monkeypatch)
    root = _make_long_project(tmp_path)
    first = captions(root)
    assert first["render"] == {"mode": "full", "reason": "no_previous_layer"}

    layer_path = root / "captions/captions.mov"
    before_hashes = _packet_hashes(layer_path)
    assert len(before_hashes) == 300

    project = json.loads((root / "project.json").read_bytes())
    project["word_text_fixes"] = {"t1:4": "Closing"}
    write(root / "project.json", project)

    second = captions(root)
    assert not second["noop"]
    assert second["render"]["mode"] == "partial"
    span_start, span_end = second["render"]["frames"]
    assert span_end == 300
    assert ffmpeg.probe(layer_path).video_frames == 300
    after_hashes = _packet_hashes(layer_path)
    assert len(after_hashes) == 300
    assert after_hashes[:span_start] == before_hashes[:span_start]
    assert after_hashes[span_start:] != before_hashes[span_start:]
