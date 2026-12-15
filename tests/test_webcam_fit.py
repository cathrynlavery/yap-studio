"""Webcam screen recordings fit inside the delivery frame instead of cover-cropping."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from test_cut import make_project, time_segment, write_edit, write_json

from yap_studio import ffmpeg
from yap_studio.project.receipts import projection_sha256
from yap_studio.project.status import ProjectContext, cut_inputs
from yap_studio.stages import assemble_picture
from yap_studio.stages import cut as cut_stage
from yap_studio.stages.cut import resolve_cut
from yap_studio.stages.timeline import ResolvedElement, ResolvedTimeline


def _make_clip(path: Path, lavfi: str, frames: int, *, with_audio: bool = True) -> Path:
    """Encode a fast synthetic BT.709 30 fps H.264 clip."""
    args = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", lavfi,
    ]
    if with_audio:
        args.extend(["-f", "lavfi", "-i", f"anullsrc=r=48000:cl=mono:d={frames / 30:.3f}"])
    args.extend([
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-frames:v", str(frames),
        "-c:v", "libx264", "-preset", "ultrafast", "-bf", "0", "-crf", "14",
        "-pix_fmt", "yuv420p", "-color_range", "tv",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    ])
    if with_audio:
        args.extend(["-c:a", "aac", "-shortest"])
    args.append(str(path))
    ffmpeg.run(args, timeout_s=60)
    return path


def _decode_frame(
    path: Path,
    frame_index: int,
    width: int,
    height: int,
    *,
    vf: str | None = None,
) -> np.ndarray:
    """Decode one frame as an RGB24 array, optionally applying a filter graph first."""
    chain = f"select='eq(n,{frame_index})'"
    if vf:
        chain = f"{chain},{vf}"
    result = ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
            "-vf", chain, "-fps_mode", "passthrough",
            "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ],
        binary=True,
        timeout_s=60,
    )
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(height, width, 3)


def test_picture_fits_full_screen_width_with_webcam_and_cover_crops_without(
    tmp_path: Path,
) -> None:
    screen_src = _make_clip(tmp_path / "screen.mp4", "testsrc2=s=1920x1080:r=30", frames=30)
    root = make_project(tmp_path / "project", [screen_src], word_rows=[[("hi", 0.1, 0.4)]])
    cam_path = _make_clip(root / "takes/cam.mp4", "color=c=red:s=160x90:r=30",
                          frames=30, with_audio=False)
    write_edit(root, [time_segment("s1", "t1", 0.0, 0.5)], end_hold_s=0)

    # Render the vertical picture WITH a webcam attached: full 1920x1080 width must fit inside
    # 1080x1920 (scaled to 1080x608 and centered with black top/bottom bars).
    project_path = root / "project.json"
    data = json.loads(project_path.read_text(encoding="utf-8"))
    data["takes"][0]["webcam"] = f"takes/{cam_path.name}"
    write_json(project_path, data)

    webcam_plan = resolve_cut(root)
    webcam_out = tmp_path / "webcam-piece.mp4"
    cut_stage._picture(webcam_plan.pieces[0], webcam_plan, webcam_out, hdr=None)

    webcam_info = ffmpeg.probe(webcam_out)
    assert (webcam_info.width, webcam_info.height) == (1080, 1920)

    sample_idx = 5
    fitted = _decode_frame(webcam_out, sample_idx, 1080, 1920)
    expected_band = _decode_frame(
        screen_src,
        sample_idx,
        1080,
        608,
        vf="scale=1080:1920:force_original_aspect_ratio=decrease:force_divisible_by=2:out_range=tv",
    )

    # Top and bottom letterbox bars are black.
    assert float(fitted[:640].mean()) < 1.5
    assert int(fitted[:640].max()) < 10
    assert float(fitted[1280:].mean()) < 1.5
    assert int(fitted[1280:].max()) < 10

    # Pixel columns near the left and right edges inside the 656..1264 picture band match the
    # full-width source edges.
    band_y0 = (1920 - 608) // 2
    left_col = fitted[band_y0 + 4 : band_y0 + 604, 24]
    right_col = fitted[band_y0 + 4 : band_y0 + 604, 1056]
    assert float(np.abs(left_col.astype(float) - expected_band[4:604, 24].astype(float)).mean()) < 8
    assert (
        float(np.abs(right_col.astype(float) - expected_band[4:604, 1056].astype(float)).mean())
        < 8
    )

    # Same project WITHOUT a webcam still cover-crops (no black bars, edges are cropped center).
    data["takes"][0].pop("webcam")
    write_json(project_path, data)

    plain_plan = resolve_cut(root)
    plain_out = tmp_path / "plain-piece.mp4"
    cut_stage._picture(plain_plan.pieces[0], plain_plan, plain_out, hdr=None)

    cropped = _decode_frame(plain_out, sample_idx, 1080, 1920)
    expected_cropped = _decode_frame(
        screen_src,
        sample_idx,
        1080,
        1920,
        vf=(
            "scale=1080:1920:force_original_aspect_ratio=increase:force_divisible_by=2:out_range=tv,"
            "crop=1080:1920:x=(iw-ow)*0.5:y=(ih-oh)/2"
        ),
    )

    assert float(cropped[:640].mean()) > 20.0
    assert float(cropped[1280:].mean()) > 20.0
    assert float(np.abs(cropped.astype(float) - expected_cropped.astype(float)).mean()) < 8.0
    assert (
        float(np.abs(cropped[band_y0 + 4 : band_y0 + 604, 24].astype(float)
                     - expected_band[4:604, 24].astype(float)).mean())
        > 25.0
    )


def test_cut_inputs_adds_project_fit_only_with_referenced_webcam(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "clip.mp4", "color=c=blue:s=320x180:r=30", frames=30)
    root = make_project(
        tmp_path / "project",
        [clip, clip],
        word_rows=[[("one", 0.1, 0.4)], [("two", 0.1, 0.4)]],
    )
    write_edit(root, [time_segment("s1", "t1", 0.0, 0.5)], end_hold_s=0)

    baseline = cut_inputs(ProjectContext(root))
    assert "project:fit" not in baseline

    project_path = root / "project.json"
    data = json.loads(project_path.read_text(encoding="utf-8"))

    # A webcam on an unreferenced take must not add project:fit or disturb existing inputs.
    data["takes"][1]["webcam"] = "takes/cam2.mp4"
    write_json(project_path, data)
    assert cut_inputs(ProjectContext(root)) == baseline

    # Adding a webcam on a referenced take adds project:fit = projection_sha256("contain").
    data["takes"][0]["webcam"] = "takes/cam1.mp4"
    write_json(project_path, data)
    with_webcam = cut_inputs(ProjectContext(root))
    assert with_webcam["project:fit"] == projection_sha256("contain")
    assert {k: v for k, v in with_webcam.items() if k != "project:fit"} == baseline

    # Removing the referenced webcam restores the exact baseline inputs.
    data["takes"][0].pop("webcam")
    write_json(project_path, data)
    assert cut_inputs(ProjectContext(root)) == baseline


def test_zoom_inputs_picks_cut_for_webcam_take_without_warning(tmp_path: Path) -> None:
    root = tmp_path / "project"
    (root / "takes").mkdir(parents=True)
    (root / "cut").mkdir(parents=True)

    # Source is larger than the 1080x1920 vertical canvas in both axes so a plain take uses native
    # resolution while a webcam take must switch to the fitted cut without warning.
    take_path = _make_clip(root / "takes/t1.mp4", "color=c=green:s=2160x2160:r=30",
                           frames=15, with_audio=False)
    cut_path = _make_clip(root / "cut/cut.mp4", "color=c=black:s=1080x1920:r=30",
                          frames=15, with_audio=False)
    write_json(root / "cut/spans.json", {
        "sources": {"t1": "../takes/t1.mp4"},
        "fps": "30/1",
        "segments": [{"source": "t1", "start": "0", "end": "0.5"}],
    })

    timeline = ResolvedTimeline(
        elements=(
            ResolvedElement(
                id="z1",
                kind="zoom",
                lane="camera",
                start_frame=0,
                end_frame=15,
                layer="camera",
                payload={"peak_scale": 1.1, "center": [0.5, 0.5]},
            ),
        ),
        findings=(),
        snapped_anchors=(),
        total_frames=15,
        end_hold_frames=0,
    )
    cut_source = assemble_picture._source(cut_path, [], [], owner="cut", convert_hdr=False)

    # Without webcam: larger-than-canvas take renders zoom from native take.
    write_json(root / "project.json", {
        "schema": "yap-studio/project@1",
        "name": "zoom-fit",
        "takes": [{"id": "t1", "path": "takes/t1.mp4", "crop_x": 0.5}],
    })
    plain_warnings: list[str] = []
    plain_zooms = assemble_picture._zoom_inputs(
        root, timeline, cut_source, [], [], plain_warnings,
    )
    assert len(plain_zooms) == 1
    assert plain_zooms[0][2] is not cut_source
    assert plain_zooms[0][2].path == take_path.resolve()
    assert plain_warnings == []

    # With webcam: zoom renders from the cut and emits no warning.
    write_json(root / "project.json", {
        "schema": "yap-studio/project@1",
        "name": "zoom-fit",
        "takes": [{
            "id": "t1",
            "path": "takes/t1.mp4",
            "crop_x": 0.5,
            "webcam": "takes/cam.mp4",
        }],
    })
    webcam_warnings: list[str] = []
    webcam_zooms = assemble_picture._zoom_inputs(
        root, timeline, cut_source, [], [], webcam_warnings,
    )
    assert len(webcam_zooms) == 1
    assert webcam_zooms[0][2] is cut_source
    assert webcam_warnings == []


def test_webcam_upscale_warning_uses_fit_scale_and_wording(tmp_path: Path) -> None:
    # 1920x1080 webcam screen in a 1080x1920 vertical project scales down to fit: no warning.
    hd_src = _make_clip(tmp_path / "hd.mp4", "color=c=blue:s=1920x1080:r=30", frames=30)
    vertical = make_project(tmp_path / "vertical", [hd_src], word_rows=[[("hi", 0.1, 0.4)]])
    write_edit(vertical, [time_segment("s1", "t1", 0.0, 0.5)], end_hold_s=0)
    v_project = vertical / "project.json"
    v_data = json.loads(v_project.read_text(encoding="utf-8"))
    v_data["takes"][0]["webcam"] = "takes/cam.mp4"
    write_json(v_project, v_data)

    vertical_plan = resolve_cut(vertical)
    assert not any("upscaled" in warning for warning in vertical_plan.warnings)

    # Without a webcam the same vertical project still warns about the cover crop upscale.
    v_data["takes"][0].pop("webcam")
    write_json(v_project, v_data)
    assert "Take t1 is upscaled for the 1080x1920 cover crop." in resolve_cut(vertical).warnings

    # 1280x720 webcam screen in a 1920x1080 horizontal project must upscale to fit: "fit" warning.
    small_src = _make_clip(tmp_path / "small.mp4", "color=c=blue:s=1280x720:r=30", frames=30)
    horizontal = make_project(tmp_path / "horizontal", [small_src], word_rows=[[("hi", 0.1, 0.4)]])
    write_edit(horizontal, [time_segment("s1", "t1", 0.0, 0.5)], end_hold_s=0)
    h_project = horizontal / "project.json"
    h_data = json.loads(h_project.read_text(encoding="utf-8"))
    h_data["shape"] = "horizontal"
    h_data["takes"][0]["webcam"] = "takes/cam.mp4"
    write_json(h_project, h_data)

    horizontal_plan = resolve_cut(horizontal)
    assert "Take t1 is upscaled for the 1920x1080 fit." in horizontal_plan.warnings

