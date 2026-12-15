"""Webcam cut rendering, picture compositing, assembly inputs, and verification EDL."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import synth
from test_cut import make_project, time_segment, write_edit, write_json
from test_stage_captions import set_elements

from yap_studio import ffmpeg, receipt, webcam
from yap_studio.canvas import canvas
from yap_studio.edl import load_edit_list
from yap_studio.errors import YapError
from yap_studio.faces import detect
from yap_studio.faces import project as face_project
from yap_studio.faces.clearance import face_clearance_px, gap_px
from yap_studio.faces.model import Box, FacesData, VideoIdentity
from yap_studio.project.receipts import StageRun, projection_sha256, read_receipt
from yap_studio.project.status import (
    ProjectContext,
    cut_inputs,
    graphics_inputs,
    ingest_inputs,
    status,
)
from yap_studio.render.hyperframes import LayerResult
from yap_studio.stages import assemble as assemble_stage
from yap_studio.stages import assemble_picture, green_screen
from yap_studio.stages import graphics as graphics_stage
from yap_studio.stages.captions import captions
from yap_studio.stages.graphics import graphics, graphics_snapshot
from yap_studio.stages.music import music
from yap_studio.stages.timeline import ResolvedElement, ResolvedTimeline
from yap_studio.style import resolve

RED = (224, 32, 32)
GREEN = (32, 192, 48)
BLUE = (32, 80, 224)
ORANGE = (240, 128, 16)
CAPTION_GREEN = (32, 224, 32)


def _bt709_clip(path: Path, lavfi: str, frames: int) -> Path:
    """Encode a fast synthetic BT.709 30 fps H.264 clip."""
    ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", lavfi,
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "ultrafast", "-bf", "0", "-crf", "14",
            "-pix_fmt", "yuv420p", "-color_range", "tv",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            str(path),
        ],
        timeout_s=60,
    )
    return path


def _banded_webcam(path: Path, size: str = "320x240") -> Path:
    """Create a 3-second (90-frame) webcam clip: 0-1s red, 1-2s green, 2-3s blue."""
    ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=0xe02020:s={size}:r=30:d=1",
            "-f", "lavfi", "-i", f"color=c=0x20c030:s={size}:r=30:d=1",
            "-f", "lavfi", "-i", f"color=c=0x2050e0:s={size}:r=30:d=1",
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0,"
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]",
            "-map", "[v]", "-frames:v", "90",
            "-c:v", "libx264", "-preset", "ultrafast", "-bf", "0", "-crf", "14",
            "-pix_fmt", "yuv420p", "-color_range", "tv",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            str(path),
        ],
        timeout_s=60,
    )
    return path


def _sample_frames(
    path: Path,
    frame_indices: list[int],
    width: int,
    height: int,
    *,
    scale_to: tuple[int, int] | None = None,
) -> dict[int, np.ndarray]:
    """Decode only the requested frame indices into RGB24 arrays."""
    ordered = sorted(set(frame_indices))
    select = "+".join(f"eq(n,{index})" for index in ordered)
    vf = f"select='{select}'"
    out_w, out_h = scale_to if scale_to is not None else (width, height)
    if scale_to is not None:
        vf += f",scale={out_w}:{out_h}:flags=area"
    result = ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
            "-vf", vf, "-fps_mode", "passthrough",
            "-frames:v", str(len(ordered)),
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ],
        binary=True,
        timeout_s=60,
    )
    array = np.frombuffer(result.stdout, dtype=np.uint8).reshape(len(ordered), out_h, out_w, 3)
    return {index: array[pos] for pos, index in enumerate(ordered)}


def _assert_rgb(actual: np.ndarray, expected: tuple[int, int, int], *, atol: int = 12) -> None:
    sample = actual.mean(axis=(0, 1)) if actual.ndim == 3 else actual.astype(float)
    np.testing.assert_allclose(sample, expected, atol=atol)


def _assert_matches_screen(actual: np.ndarray, expected: np.ndarray) -> None:
    """Compare a rendered swatch to the source screen, allowing H.264 CRF 16 quantization."""
    diff = np.abs(actual.astype(float) - expected.astype(float))
    assert float(diff.mean()) < 6.0
    np.testing.assert_allclose(actual.mean(axis=(0, 1)), expected.mean(axis=(0, 1)), atol=6)


def _assert_pixel_is_screen(
    pixel: np.ndarray, screen_pixel: np.ndarray, webcam_rgb: tuple[int, int, int],
) -> None:
    """Confirm a corner-cut pixel matches the screen rather than the webcam."""
    screen_diff = float(np.abs(pixel.astype(float) - screen_pixel.astype(float)).max())
    webcam_diff = float(np.abs(pixel.astype(float) - np.array(webcam_rgb, dtype=float)).max())
    assert screen_diff < 36.0
    assert webcam_diff > 100.0
    assert screen_diff < webcam_diff / 3.0


def test_webcam_cut_segments_offsets_padding_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_dir = tmp_path / "proj"
    (project_dir / "takes").mkdir(parents=True)
    (project_dir / "cut").mkdir(parents=True)
    cam = _banded_webcam(project_dir / "takes/cam.mp4")
    screen = _bt709_clip(project_dir / "takes/screen.mp4", "color=c=black:s=160x90:r=30", 90)
    spans = project_dir / "cut/spans.json"
    write_json(spans, {
        "sources": {"t1": "../takes/screen.mp4"},
        "fps": "30/1",
        "segments": [
            {"source": "t1", "start": "0", "end": "2"},
            {"source": "t1", "start": "2.5", "end": "3"},
        ],
    })

    def write_project(offset_s: float, *, include_webcam: bool = True) -> None:
        take: dict[str, object] = {"id": "t1", "path": str(screen)}
        if include_webcam:
            take["webcam"] = "takes/cam.mp4"
            take["webcam_offset_s"] = offset_s
        write_json(project_dir / "project.json", {
            "schema": "yap-studio/project@1",
            "name": "cam-cut",
            "shape": "horizontal",
            "video_type": "screen_recording",
            "takes": [take],
        })

    frame = canvas("horizontal")

    # Positive offset (+1.0s = +30 frames): seg 1 -> webcam 30..90 (green then blue);
    # seg 2 -> webcam 105..120 (past 90f end -> cloned blue).
    write_project(1.0)
    positive = webcam.webcam_cut(project_dir, spans, frame, 75)
    assert positive.parent == (project_dir / ".yap/cache/webcam").resolve()
    assert re.fullmatch(r"[0-9a-f]{64}", positive.stem)
    info = ffmpeg.probe(positive)
    assert (info.video_frames, info.width, info.height, info.fps) == (75, 1920, 1080, 30)
    assert (info.pix_fmt, info.color_space) == ("yuv420p", "bt709")

    pos_samples = _sample_frames(positive, [10, 45, 65], 1920, 1080, scale_to=(64, 36))
    _assert_rgb(pos_samples[10], GREEN)
    _assert_rgb(pos_samples[45], BLUE)
    _assert_rgb(pos_samples[65], BLUE)

    # Cache hit: re-running with identical inputs must reuse without invoking ffmpeg.run.
    real_run = ffmpeg.run

    def fail_on_ffmpeg(args: list[str], **kwargs: object):
        if Path(args[0]).name == "ffmpeg":
            pytest.fail("Expected cached webcam cut reuse without running ffmpeg")
        return real_run(args, **kwargs)

    monkeypatch.setattr(ffmpeg, "run", fail_on_ffmpeg)
    assert webcam.webcam_cut(project_dir, spans, frame, 75) == positive
    monkeypatch.setattr(ffmpeg, "run", real_run)

    # Negative offset (-0.5s = -15 frames): seg 1 -> webcam -15..45
    # (0..14 cloned red, 15..44 real red, 45..59 real green); seg 2 -> webcam 60..75 (blue).
    write_project(-0.5)
    negative = webcam.webcam_cut(project_dir, spans, frame, 75)
    assert negative != positive
    assert ffmpeg.probe(negative).video_frames == 75
    neg_samples = _sample_frames(negative, [5, 20, 44, 45, 65], 1920, 1080, scale_to=(64, 36))
    _assert_rgb(neg_samples[5], RED)
    _assert_rgb(neg_samples[20], RED)
    _assert_rgb(neg_samples[44], RED)
    _assert_rgb(neg_samples[45], GREEN)
    _assert_rgb(neg_samples[65], BLUE)

    # Entirely negative first segment (-2.0s = -60 frames): seg 1 -> webcam -60..0 (all cloned red).
    write_project(-2.0)
    all_neg = webcam.webcam_cut(project_dir, spans, frame, 75)
    assert ffmpeg.probe(all_neg).video_frames == 75
    all_neg_samples = _sample_frames(all_neg, [0, 59, 65], 1920, 1080, scale_to=(64, 36))
    _assert_rgb(all_neg_samples[0], RED)
    _assert_rgb(all_neg_samples[59], RED)
    _assert_rgb(all_neg_samples[65], RED)

    # Missing webcam on a take used by spans refuses with an actionable YapError.
    write_project(0.0, include_webcam=False)
    with pytest.raises(YapError, match="no webcam") as missing:
        webcam.webcam_cut(project_dir, spans, frame, 75)
    assert missing.value.error_type == "picture_error"
    assert missing.value.suggested_action
    assert cam.is_file()


@pytest.mark.parametrize(
    ("shape", "total_frames", "full_range", "off_range"),
    [
        ("horizontal", 90, (30, 50), (50, 70)),
        ("vertical", 60, (20, 40), (40, 60)),
    ],
)
def test_render_picture_webcam_windows_mask_and_layer_order(
    tmp_path: Path,
    shape: str,
    total_frames: int,
    full_range: tuple[int, int],
    off_range: tuple[int, int],
) -> None:
    frame = canvas(shape)
    w, h = frame.width, frame.height
    root = tmp_path / shape
    (root / "takes").mkdir(parents=True)
    (root / "cut").mkdir(parents=True)

    cut_path = _bt709_clip(root / "cut/cut.mp4", f"testsrc2=s={w}x{h}:r=30", total_frames)
    _bt709_clip(root / "takes/cam.mp4", "color=c=0xf08010:s=320x180:r=30", total_frames)
    write_json(root / "project.json", {
        "schema": "yap-studio/project@1",
        "name": f"webcam-{shape}",
        "shape": shape,
        "video_type": "screen_recording",
        "takes": [{
            "id": "t1", "path": "cut/cut.mp4",
            "webcam": "takes/cam.mp4", "webcam_offset_s": 0.0,
        }],
    })
    write_json(root / "cut/spans.json", {
        "sources": {"t1": "../cut/cut.mp4"},
        "fps": "30/1",
        "segments": [{"source": "t1", "start": "0", "end": str(total_frames / 30)}],
    })

    elements = (
        ResolvedElement(
            "agent-full", "webcam", "agent", full_range[0], full_range[1], "front",
            {"layout": "full", "corner": "bottom_right"},
        ),
        ResolvedElement(
            "agent-off", "webcam", "agent", off_range[0], off_range[1], "front",
            {"layout": "off", "corner": "bottom_right"},
        ),
    )
    timeline = ResolvedTimeline(elements, (), (), total_frames, 0, webcam=(w, h))

    box = green_screen.webcam_box("bottom_right", (w, h))
    caption_layer = None
    cap_x = box.x + box.width // 2 - 30
    cap_y = box.y + 36
    if shape == "horizontal":
        synth.picture_source(
            root / "captions.mov",
            "color=c=0x20e020:s=60x30:r=30,format=rgba",
            total_frames,
            alpha=True,
        )
        caption_layer = {
            "path": "captions.mov", "x": cap_x, "y": cap_y,
            "width": 60, "height": 30, "start_frame": 0, "frames": total_frames,
        }

    work = root / "work"
    out = work / "picture.mp4"
    assemble_picture.render_picture(
        root, out, work_dir=work, timeline=timeline,
        title_layers=[], caption_layer=caption_layer, frame=frame,
    )
    assert ffmpeg.probe(out).video_frames == total_frames

    # Rounded-rect mask must be generated once per distinct box size, never per window/frame.
    ffgraph = (work / "picture.ffgraph").read_text(encoding="utf-8")
    assert ffgraph.count("geq=") == 1

    f_corner = 10
    f_full = (full_range[0] + full_range[1]) // 2
    f_off = (off_range[0] + off_range[1]) // 2
    picks = [f_corner, f_full, f_off]
    if off_range[1] < total_frames:
        f_corner2 = (off_range[1] + total_frames) // 2
        picks.append(f_corner2)
    else:
        f_corner2 = None

    rendered = _sample_frames(out, picks, w, h)
    screen = _sample_frames(cut_path, picks, w, h)

    cx, cy = box.x + box.width // 2, box.y + box.height // 2
    corners = (
        (box.x, box.y),
        (box.x + box.width - 1, box.y),
        (box.x, box.y + box.height - 1),
        (box.x + box.width - 1, box.y + box.height - 1),
    )

    # Default corner window: inside box shows webcam, outside and radius-cut corners show screen.
    _assert_rgb(rendered[f_corner][cy - 8 : cy + 8, cx - 8 : cx + 8], ORANGE)
    _assert_matches_screen(rendered[f_corner][80:110, 80:110], screen[f_corner][80:110, 80:110])
    for kx, ky in corners:
        _assert_pixel_is_screen(rendered[f_corner][ky, kx], screen[f_corner][ky, kx], ORANGE)

    # Full window: webcam covers the whole canvas (including outside and box corner).
    _assert_rgb(rendered[f_full][80:110, 80:110], ORANGE)
    _assert_rgb(rendered[f_full][h // 2 - 8 : h // 2 + 8, w // 2 - 8 : w // 2 + 8], ORANGE)
    _assert_rgb(rendered[f_full][box.y, box.x], ORANGE)

    # Off window: screen only, including where the corner box used to sit.
    _assert_matches_screen(rendered[f_off][80:110, 80:110], screen[f_off][80:110, 80:110])
    _assert_matches_screen(
        rendered[f_off][cy - 8 : cy + 8, cx - 8 : cx + 8],
        screen[f_off][cy - 8 : cy + 8, cx - 8 : cx + 8],
    )

    # Second default corner window (horizontal) and caption stacking above webcam.
    if f_corner2 is not None:
        _assert_rgb(rendered[f_corner2][cy - 8 : cy + 8, cx - 8 : cx + 8], ORANGE)
        _assert_pixel_is_screen(
            rendered[f_corner2][box.y, box.x], screen[f_corner2][box.y, box.x], ORANGE
        )
    if caption_layer is not None:
        cap_slice = (slice(cap_y + 5, cap_y + 25), slice(cap_x + 10, cap_x + 50))
        _assert_rgb(rendered[f_corner][cap_slice], CAPTION_GREEN)
        _assert_rgb(rendered[f_full][cap_slice], CAPTION_GREEN)


@pytest.mark.parametrize("shape", ["horizontal", "vertical"])
def test_verification_edl_includes_webcam_regions(tmp_path: Path, shape: str) -> None:
    frame = canvas(shape)
    size = (frame.width, frame.height)
    elements = (
        ResolvedElement(
            "agent-tl", "webcam", "agent", 15, 30, "front",
            {"layout": "corner", "corner": "top_left"},
        ),
        ResolvedElement(
            "agent-full", "webcam", "agent", 30, 60, "front",
            {"layout": "full", "corner": "bottom_right"},
        ),
        ResolvedElement(
            "agent-off", "webcam", "agent", 60, 75, "front",
            {"layout": "off", "corner": "bottom_right"},
        ),
    )
    snapshot = SimpleNamespace(
        small_files={"project.json": json.dumps({"shape": shape}).encode()},
        caption_layer=None,
        title_layers=[],
        grade=None,
        media={},
        sources={},
        spans={"ranges": [{"source": "t1", "start": "0", "end": "3"}]},
        timeline=ResolvedTimeline(elements, (), (), 90, 0, webcam=size),
    )
    edl = assemble_stage.verification_edl(snapshot, base=tmp_path)
    assert edl["overlays"] == [
        {
            "start_in_output": 0.0,
            "duration": 0.5,
            "region": list(green_screen.webcam_box("bottom_right", size)),
        },
        {
            "start_in_output": 0.5,
            "duration": 0.5,
            "region": list(green_screen.webcam_box("top_left", size)),
        },
        {
            "start_in_output": 1.0,
            "duration": 1.0,
            "region": [0, 0, frame.width, frame.height],
        },
        {
            "start_in_output": 2.5,
            "duration": 0.5,
            "region": list(green_screen.webcam_box("bottom_right", size)),
        },
    ]

    # Verify the rangesjson parser reads every webcam overlay region without warnings.
    edl_path = tmp_path / "verify-edl.json"
    write_json(edl_path, {**edl, "sources": {"t1": "t1.mov"}})
    parsed = load_edit_list(edl_path)
    assert not parsed.warnings
    assert len(parsed.picture_regions) == 4

    # Without a webcam, no webcam overlays are added.
    no_cam = SimpleNamespace(**{
        **snapshot.__dict__,
        "timeline": ResolvedTimeline((), (), (), 90, 0, webcam=None),
    })
    assert assemble_stage.verification_edl(no_cam, base=tmp_path)["overlays"] == []


def _screen_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, dict[str, Any], Callable[[], None]]:
    """Build a verified screen_recording project ready for assembly_snapshot."""
    monkeypatch.setattr(detect, "unavailable_reason", lambda: "Synthetic fixture")
    source = synth.loudness_master(tmp_path / "master.mov", frames=60)
    root = make_project(tmp_path / "proj", [source], word_rows=[[("Hello", 0.1, 0.5)]])
    data = json.loads((root / "project.json").read_bytes())
    fixture_style = resolve(data["style"]).data
    fixture_style["broll"]["color_match"] = "off"
    fixture_style["music"]["sound_effects_fallback"] = "none"
    write_json(root / "assembly-style.json", fixture_style)
    data["style"] = "assembly-style.json"
    data["asr"] = {"engine": "none"}
    data["music"] = {"mode": "none"}
    data["audio"] = {"mode": "preserve"}
    data["video_type"] = "screen_recording"
    write_json(root / "project.json", data)
    previous = read_receipt(root / "ingest")
    with StageRun(root, "ingest") as run:
        for name, digest in ingest_inputs(ProjectContext(root)).items():
            run.record_inputs(name, digest)
        run.outputs.update({item["path"]: item for item in previous["outputs"]})
        run.finish()
    write_edit(root, [time_segment("s1", "t1", 0, 2)], end_hold_s=0)
    picture = _bt709_clip(root / "picture.mp4", "color=c=blue:s=1080x1920:r=30", 60)
    voice = root / "voice.wav"
    ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
            "-map", "0:a:0", "-af", "atrim=end_sample=96000",
            "-c:a", "pcm_f32le", str(voice),
        ],
        timeout_s=60,
    )
    spans = root / "spans.json"
    write_json(spans, {
        "sources": {"t1": "../takes/t1.mov"}, "fps": "30/1",
        "ranges": [{"source": "t1", "start": "0", "end": "2"}],
    })
    words = root / "words.json"
    write_json(words, {
        "schema": "yap-studio/cut-words@1", "time_base": "output",
        "words_sha256": {"t1": receipt.sha256_file(root / "ingest/t1/words.json")},
        "words": [{"id": "t1:0", "text": "Hello", "segment": "s1", "start": 0.1, "end": 0.5}],
    })

    def record_cut() -> None:
        previous_cut = read_receipt(root / "cut") if (root / "cut/receipt.json").exists() else None
        inputs = cut_inputs(ProjectContext(root))
        with StageRun(root, "cut") as run:
            for name, digest in inputs.items():
                run.record_inputs(name, digest)
            if previous_cut is None:
                for name, staged in (
                    ("cut.mp4", picture), ("voice.wav", voice),
                    ("spans.json", spans), ("cut-words.json", words),
                ):
                    run.replace_output(root / "cut" / name, staged)
            else:
                run.outputs.update({item["path"]: item for item in previous_cut["outputs"]})
            run.finish(extra={"plan": {"total_frames": 60}})

    record_cut()

    # Skip browser captions via full caption_gap so assembly_snapshot needs no browser.
    set_elements(root, {"id": "agent-gap", "kind": "caption_gap",
                        "start": {"time": 0}, "hold_s": 2.0})
    captions(root)
    graphics(root)
    music(root)
    return root, data, record_cut


def test_assembly_inputs_hash_webcam_file_and_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, data, record_cut = _screen_project(tmp_path, monkeypatch)

    plain = assemble_stage.assembly_snapshot(ProjectContext(root))
    assert "project:webcam" not in plain.inputs

    # Attach a webcam file and offset: refresh cut and timeline-dependent stages, then check hash.
    cam_file = root / "takes/cam.mov"
    cam_file.write_bytes(b"webcam-v1")
    data["takes"][0]["webcam"] = "takes/cam.mov"
    data["takes"][0]["webcam_offset_s"] = 0.25
    write_json(root / "project.json", data)
    record_cut()
    captions(root)
    graphics(root)
    with_cam = assemble_stage.assembly_snapshot(ProjectContext(root))
    expected_v1 = projection_sha256({"t1": [receipt.sha256_file(cam_file), 0.25]})
    assert with_cam.inputs["project:webcam"] == expected_v1
    assert with_cam.media["webcam/t1.mov"] == cam_file.resolve()
    assert with_cam.inputs["media:webcam/t1.mov"] == receipt.sha256_file(cam_file)

    # Changing webcam_offset_s changes project:webcam.
    data["takes"][0]["webcam_offset_s"] = -0.5
    write_json(root / "project.json", data)
    shifted = assemble_stage.assembly_snapshot(ProjectContext(root))
    assert shifted.inputs["project:webcam"] != expected_v1

    # Changing webcam file bytes changes project:webcam.
    cam_file.write_bytes(b"webcam-v2-changed-bytes")
    updated = assemble_stage.assembly_snapshot(ProjectContext(root))
    assert updated.inputs["project:webcam"] != shifted.inputs["project:webcam"]
    assert updated.inputs["project:webcam"] == projection_sha256(
        {"t1": [receipt.sha256_file(cam_file), -0.5]}
    )


def test_render_picture_uses_retained_webcam_snapshot_not_live_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, data, record_cut = _screen_project(tmp_path, monkeypatch)
    # Use an external absolute webcam path to prove retained project.json rewrites it too.
    cam_file = _banded_webcam(tmp_path / "external-cam.mov")
    sha_v1 = receipt.sha256_file(cam_file)
    data["takes"][0]["webcam"] = str(cam_file)
    data["takes"][0]["webcam_offset_s"] = 1.0  # offset A: frames 0..30 land on green band
    write_json(root / "project.json", data)
    record_cut()
    captions(root)
    graphics(root)

    snapshot = assemble_stage.assembly_snapshot(ProjectContext(root))
    assert snapshot.webcams == {"t1": "webcam/t1.mov"}
    assert snapshot.inputs["media:webcam/t1.mov"] == sha_v1
    assert snapshot.inputs["project:webcam"] == projection_sha256({"t1": [sha_v1, 1.0]})

    # Mutate live project.json to offset B before _retained and render_picture consume snapshot.
    data["takes"][0]["webcam_offset_s"] = 0.0  # offset B: would land on red band
    write_json(root / "project.json", data)

    work = root / ".yap/work/retained-webcam-test"
    retained = work / "snapshot"
    timeline = assemble_stage._retained(snapshot, retained)
    assert receipt.sha256_file(retained / "webcam/t1.mov") == sha_v1
    assert json.loads((retained / "project.json").read_bytes())["takes"][0]["webcam"] == (
        "webcam/t1.mov"
    )

    # Replace the live webcam file bytes before rendering; a fresh copy from snapshot refuses.
    _bt709_clip(cam_file, "color=c=0xf08010:s=320x240:r=30", 90)
    assert receipt.sha256_file(cam_file) != sha_v1
    with pytest.raises(assemble_stage.AssemblyError, match="webcam/t1.mov changed while"):
        assemble_stage._retained(snapshot, work / "tampered")

    seen: list[tuple[Path, float]] = []
    real_piece = webcam._render_webcam_piece

    def record_piece(
        webcam_path: Path,
        info: ffmpeg.MediaInfo,
        hdr: Any,
        piece: Any,
        offset_s: float,
        frame: Any,
        target: Path,
    ) -> None:
        seen.append((webcam_path, offset_s))
        real_piece(webcam_path, info, hdr, piece, offset_s, frame, target)

    monkeypatch.setattr(webcam, "_render_webcam_piece", record_piece)

    out = work / "picture.mp4"
    assemble_picture.render_picture(
        retained,
        out,
        work_dir=work,
        timeline=timeline,
        title_layers=snapshot.title_layers,
        caption_layer=snapshot.caption_layer,
        matte_project_dir=root,
    )

    # Render read the retained webcam copy with offset A and cached under the live project.
    assert seen == [((retained / "webcam/t1.mov").resolve(), 1.0)]
    assert receipt.sha256_file(seen[0][0]) == sha_v1
    assert list((root / ".yap/cache/webcam").glob("*.mp4"))
    assert not (retained / ".yap/cache/webcam").exists()

    # Corner webcam pixels match green (v1 @ offset A=1.0), never red (B=0.0) or orange (live v2).
    box = green_screen.webcam_box("bottom_right", (1080, 1920))
    cx, cy = box.x + box.width // 2, box.y + box.height // 2
    rendered = _sample_frames(out, [10], 1080, 1920)
    _assert_rgb(rendered[10][cy - 8 : cy + 8, cx - 8 : cx + 8], GREEN)

    # The mutated live project makes a receipt written from snapshot stale.
    later = assemble_stage.assembly_snapshot(ProjectContext(root))
    assert later.inputs["project:webcam"] != snapshot.inputs["project:webcam"]
    assert later.inputs["media:webcam/t1.mov"] != snapshot.inputs["media:webcam/t1.mov"]


def test_graphics_inputs_track_webcam_windows_and_replace_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, data, record_cut = _screen_project(tmp_path, monkeypatch)
    monkeypatch.setattr(detect, "unavailable_reason", lambda: None)

    def fake_cut_faces(_project_dir: Path, cut: Path, **_kwargs: object) -> FacesData:
        frame = canvas(data.get("shape", "vertical"))
        return FacesData(
            "measured",
            None,
            VideoIdentity(cut.name, receipt.sha256_file(cut), 60, Fraction(30),
                          frame.width, frame.height),
            {"name": "synthetic-empty"},
            {"every": 2},
            ((),) * 60,
            ((0, 60),),
        )

    monkeypatch.setattr(face_project, "cut_faces", fake_cut_faces)

    def fake_render_card(snapshot: Any, _work: Path, out: Path) -> LayerResult:
        out.write_bytes(b"synthetic-card-layer")
        plan = snapshot.plan
        return LayerResult(out, plan.frames, plan.width, plan.height, plan.frames / 30)

    def fake_render_layer(plan: Any, _work: Path, out: Path, **_kwargs: object) -> LayerResult:
        out.write_bytes(b"synthetic-title-layer")
        return LayerResult(out, plan.frames, plan.width, plan.height, plan.frames / 30)

    monkeypatch.setattr(graphics_stage, "_render_card", fake_render_card)
    monkeypatch.setattr(graphics_stage, "render_layer_plan", fake_render_layer)

    face_projections: list[dict[str, Any]] = []
    real_projection = graphics_stage.projection_sha256

    def spy_projection(obj: Any) -> str:
        if isinstance(obj, dict) and {"cut", "frames", "picture"} <= obj.keys():
            face_projections.append(obj)
        return real_projection(obj)

    monkeypatch.setattr(graphics_stage, "projection_sha256", spy_projection)

    gap = {"id": "agent-gap", "kind": "caption_gap", "start": {"time": 0}, "hold_s": 2.0}
    card = {
        "id": "agent-tag", "kind": "graphic", "template": "text_tag",
        "start": {"time": 0.2}, "hold_s": 1.0, "slots": {"text": "Small steps"},
    }

    # Project without a webcam: faces projection has no "webcam" key (inputs unchanged).
    set_elements(root, gap, card)
    graphics(root)
    no_cam_context = ProjectContext(root)
    no_cam_inputs = graphics_inputs(no_cam_context)
    assert face_projections and "webcam" not in face_projections[-1]
    expected_no_cam_faces = {
        "cut": face_project.cut_faces_identity(receipt.sha256_file(root / "cut/cut.mp4")),
        "frames": 60,
        "hold": 0,
        "picture": [],
        "captions": no_cam_context.json("captions/layout.json"),
    }
    assert no_cam_inputs["faces"] == projection_sha256(expected_no_cam_faces)

    # Attach a webcam and run graphics with the webcam in bottom_right over the card window.
    (root / "takes/cam.mov").write_bytes(b"webcam-v1")
    data["takes"][0]["webcam"] = "takes/cam.mov"
    data["takes"][0]["webcam_offset_s"] = 0.0
    write_json(root / "project.json", data)
    record_cut()
    captions(root)

    def cam(corner: str) -> dict[str, Any]:
        return {
            "id": "agent-cam", "kind": "webcam", "start": {"time": 0}, "end": {"time": 2.0},
            "layout": "corner", "corner": corner,
        }

    def graphics_state() -> dict[str, Any]:
        return next(stage for stage in status(root)["stages"] if stage["name"] == "graphics")

    set_elements(root, gap, card, cam("bottom_right"))
    first = graphics(root)
    assert not first["noop"]
    first_receipt = read_receipt(root / "graphics")
    assert first_receipt is not None and first_receipt["status"] == "verified"
    assert graphics_state()["state"] == "done"
    assert face_projections[-1]["webcam"] == {
        "size": [1080, 1920],
        "windows": [[0, 60, "corner", "bottom_right"]],
    }

    margin = face_clearance_px(ProjectContext(root).render_style().data)
    br_rect = Box(*green_screen.webcam_box("bottom_right", (1080, 1920)))
    tl_rect = Box(*green_screen.webcam_box("top_left", (1080, 1920)))
    first_el = first["elements"][0]
    before_card = Box(first_el["x"], first_el["y"], first_el["width"], first_el["height"])
    assert gap_px(before_card, br_rect) >= margin
    assert gap_px(before_card, tl_rect) < margin

    # Move webcam corner bottom_right -> top_left over the card's window: stage goes stale.
    set_elements(root, gap, card, cam("top_left"))
    stale_inputs = graphics_inputs(ProjectContext(root))
    assert stale_inputs["faces"] != first_receipt["inputs"]["faces"]
    stale = graphics_state()
    assert stale["state"] == "stale"
    assert "faces" in stale["reason"]

    # Rebuilding placement moves the card clear of the new top_left webcam box.
    rebuilt_card_el = graphics_snapshot(ProjectContext(root)).graphics[0].placement()
    after_card = Box(
        rebuilt_card_el["x"], rebuilt_card_el["y"],
        rebuilt_card_el["width"], rebuilt_card_el["height"],
    )
    assert after_card != before_card
    assert gap_px(after_card, tl_rect) >= margin
    second = graphics(root)
    assert not second["noop"]
    assert second["elements"][0] == rebuilt_card_el
    assert graphics_state()["state"] == "done"

    # Horizontal title: moving webcam bottom_right -> bottom_left marks stale and clears box.
    data["shape"] = "horizontal"
    write_json(root / "project.json", data)
    record_cut()
    captions(root)

    wide_title = {
        "id": "agent-title", "kind": "title",
        "start": {"time": 0.2}, "hold_s": 1.0, "lines": ["Small steps"],
    }
    set_elements(root, gap, wide_title, cam("bottom_right"))
    wide_first = graphics(root)
    assert not wide_first["noop"]
    wide_receipt = read_receipt(root / "graphics")
    assert wide_receipt is not None
    assert graphics_state()["state"] == "done"
    assert face_projections[-1]["webcam"] == {
        "size": [1920, 1080],
        "windows": [[0, 60, "corner", "bottom_right"]],
    }

    wide_br = Box(*green_screen.webcam_box("bottom_right", (1920, 1080)))
    wide_bl = Box(*green_screen.webcam_box("bottom_left", (1920, 1080)))
    before_title = Box(**wide_first["elements"][0]["clearance"]["box"])
    assert gap_px(before_title, wide_br) >= margin
    assert gap_px(before_title, wide_bl) < margin

    set_elements(root, gap, wide_title, cam("bottom_left"))
    assert graphics_inputs(ProjectContext(root))["faces"] != wide_receipt["inputs"]["faces"]
    wide_stale = graphics_state()
    assert wide_stale["state"] == "stale"
    assert "faces" in wide_stale["reason"]

    rebuilt_title = graphics_snapshot(ProjectContext(root)).titles[0].placement()
    after_title = Box(**rebuilt_title["clearance"]["box"])
    assert after_title != before_title
    assert gap_px(after_title, wide_bl) >= margin
