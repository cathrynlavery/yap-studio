"""Picture-stage screen-blur rendering, zoom-from-cut, result metadata and snapshot inputs."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import synth
from test_assemble import (
    fake_layers as fake_layers,  # noqa: F401
)
from test_assemble import (
    project as assembled_project,  # noqa: F401
)
from test_assemble import (
    refuse_unexpected_matte_work as refuse_unexpected_matte_work,  # noqa: F401
)
from test_assemble_picture import (
    assert_colour,
    insert,
    lane,
    layers,
    overlay_image,
    picture_command,
    project,
    render,
)
from test_assemble_picture import (
    pictures as pictures,  # noqa: F401
)
from test_broll_split import measured
from test_cut import write_json

from yap_studio import receipt
from yap_studio.errors import ProcessingError, YapError
from yap_studio.faces import project as face_project
from yap_studio.faces.model import Box
from yap_studio.project.receipts import projection_sha256, read_receipt
from yap_studio.project.status import ProjectContext
from yap_studio.screen_blur import patterns, reader, regions
from yap_studio.screen_blur.reader import ImageText, TextLine
from yap_studio.screen_blur.regions import Region
from yap_studio.stages import assemble
from yap_studio.stages import assemble_picture as stage
from yap_studio.stages import broll_split as split
from yap_studio.stages.captions import captions
from yap_studio.stages.graphics import graphics
from yap_studio.stages.music import music
from yap_studio.stages.timeline import add_timeline


def _fake_secret(tag: str = "0") -> str:
    return "s" + "k-test-FAKE" + (tag * 24)[:24]


def test_delogo_clamping_and_enable_text() -> None:
    assert stage._delogo([], 100, 80) == ""
    assert stage._delogo([(1.5, 3.25, 10, 20, 40, 30)], 100, 80) == (
        "delogo=x=10:y=20:w=40:h=30:enable='between(t,1.500000,3.250000)'"
    )
    assert stage._delogo([(0.0, None, 10, 20, 40, 30)], 100, 80) == "delogo=x=10:y=20:w=40:h=30"
    assert stage._delogo([(0.0, None, 2, 2, 96, 76)], 100, 80) == "delogo=x=2:y=2:w=96:h=76"
    # Boxes touching any frame edge (x<=1, y<=1, x+w>=W-1, y+h>=H-1) pad by 2 px and shift +2,+2.
    assert stage._delogo([(0.0, None, 0, 0, 20, 15)], 100, 80) == (
        "pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear,delogo=x=2:y=2:w=20:h=15,crop=iw-4:ih-4:2:2"
    )
    assert stage._delogo([(0.0, None, 1, 10, 20, 15)], 100, 80) == (
        "pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear,delogo=x=3:y=12:w=20:h=15,crop=iw-4:ih-4:2:2"
    )
    assert stage._delogo([(0.0, None, 80, 60, 25, 25)], 100, 80) == (
        "pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear,delogo=x=82:y=62:w=20:h=20,crop=iw-4:ih-4:2:2"
    )
    assert stage._delogo([(0.0, None, 79, 20, 20, 15)], 100, 80) == (
        "pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear,delogo=x=81:y=22:w=20:h=15,crop=iw-4:ih-4:2:2"
    )
    assert stage._delogo([(0.0, None, 0, 0, 100, 80)], 100, 80) == (
        "pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear,delogo=x=2:y=2:w=100:h=80,crop=iw-4:ih-4:2:2"
    )
    assert stage._delogo([(0.0, None, -5, 10, 20, 15)], 100, 80) == (
        "pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear,delogo=x=2:y=12:w=15:h=15,crop=iw-4:ih-4:2:2"
    )
    # 4 px after clipping is kept; anything smaller is skipped without triggering padding.
    assert stage._delogo([(0.0, None, 0, 0, 4, 4)], 4, 4) == (
        "pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear,delogo=x=2:y=2:w=4:h=4,crop=iw-4:ih-4:2:2"
    )
    assert stage._delogo(
        [
            (0.0, None, 0, 10, 3, 20),
            (0.0, None, 97, 10, 4, 20),
            (0.0, None, 10, 10, 20, 3),
            (0.0, None, 200, 10, 20, 20),
        ],
        100,
        80,
    ) == ""
    assert stage._delogo(
        [(0.0, None, 200, 10, 20, 20), (0.0, None, 10, 20, 40, 30)], 100, 80
    ) == "delogo=x=10:y=20:w=40:h=30"
    assert stage._delogo(
        [
            (0.5, 1.5, 0, 10, 20, 10),
            (0.0, 1.0, 0, 0, 3, 10),
            (0.0, None, 50, 30, 30, 20),
        ],
        100,
        80,
    ) == (
        "pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear,"
        "delogo=x=2:y=12:w=20:h=10:enable='between(t,0.500000,1.500000)',"
        "delogo=x=52:y=32:w=30:h=20,"
        "crop=iw-4:ih-4:2:2"
    )


def test_prefix_includes_delogo_only_with_blur(pictures: dict[str, Path]) -> None:
    source = stage._source(pictures["insert"], [], [], owner="broll-one")
    plain = stage._prefix(source)
    assert plain.endswith("setpts=PTS-STARTPTS")
    assert "delogo=" not in plain

    timed = replace(source, blur=((0.5, 1.5, 0, 10, 60, 30),))
    assert stage._prefix(timed) == (
        f"{plain},pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear,"
        "delogo=x=2:y=12:w=60:h=30:enable='between(t,0.500000,1.500000)',"
        "crop=iw-4:ih-4:2:2"
    )

    still = replace(source, blur=((0.0, None, 20, 30, 40, 20),))
    assert stage._prefix(still) == f"{plain},delogo=x=20:y=30:w=40:h=20"

    # Clamped sub-4px boxes must not leave a trailing comma on the filter prefix.
    skipped = replace(source, blur=((0.0, 1.0, 0, 0, 3, 3),))
    assert stage._prefix(skipped) == plain


def test_insert_blur_changes_only_region_box_and_window_and_records_result(
    tmp_path: Path, pictures: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stage, "CRF", 0)
    monkeypatch.setattr(stage, "PRESET", "ultrafast")
    root = project(tmp_path / "project", pictures, frames=60, hold_frames=0)
    layers(root, pictures, monkeypatch, titles=[])
    monkeypatch.setattr(stage, "captions", lambda _: {"layer": None})

    # 540x960 (1:2 scale to 1080x1920 with no crop): blue background + yellow box in the middle.
    clip = synth.picture_source(
        tmp_path / "broll-secret.mov",
        "color=c=blue:s=540x960:r=30,drawbox=x=120:y=250:w=300:h=100:c=yellow:t=fill",
        90,
    )
    # Output frames 0..60 (0..2 s) play source 1.0..3.0 s via in_s=1.0.
    lane(root, [insert(root, clip, 0, 60, identifier="broll-one", in_s=1.0)], name="broll")

    secret = _fake_secret("1")
    digest = patterns.text_sha256(secret)
    # Source seconds [1.5, 2.5] -> output frames [15, 45]; box slightly wider than the yellow bar.
    region = Region(
        id="sb-1234abcd",
        source="broll-one",
        kind="key",
        text_sha256=digest,
        start_s=1.5,
        end_s=2.5,
        box=(110 / 540, 240 / 960, 320 / 540, 120 / 960),
    )

    monkeypatch.setattr(
        regions,
        "picture_regions",
        lambda *_args, **_kwargs: {
            "measured": True,
            "reason": None,
            "regions": [],
            "added": [],
            "dropped": [],
        },
    )
    plain_out = root / "plain/picture.mp4"
    stage.render_picture(root, plain_out, work_dir=plain_out.parent)

    monkeypatch.setattr(
        regions,
        "picture_regions",
        lambda *_args, **_kwargs: {
            "measured": True,
            "reason": None,
            "regions": [region],
            "added": [],
            "dropped": ["sb-deadbeef"],
        },
    )
    blurred_out, result = render(root)

    # Inside the region's window (output frame 30 -> source t = 2.0 s).
    plain_mid = synth.picture_pixels(plain_out, 30)
    blurred_mid = synth.picture_pixels(blurred_out, 30)
    assert_colour(plain_mid[520:680, 260:820], (255, 255, 0))
    assert_colour(blurred_mid[520:680, 260:820], (0, 0, 255))
    assert np.abs(blurred_mid[520:680, 260:820].astype(float)
                  - plain_mid[520:680, 260:820].astype(float)).mean() > 150
    # Pixels outside the box match exactly.
    np.testing.assert_array_equal(blurred_mid[:440], plain_mid[:440])
    np.testing.assert_array_equal(blurred_mid[760:], plain_mid[760:])

    # Frames outside the region's window (output frame 5 -> source 1.17 s; frame 55 -> 2.83 s).
    for frame in (5, 55):
        plain_px = synth.picture_pixels(plain_out, frame)
        blurred_px = synth.picture_pixels(blurred_out, frame)
        np.testing.assert_array_equal(blurred_px, plain_px)
        assert_colour(blurred_px[520:680, 260:820], (255, 255, 0))

    # PictureResult.to_dict records screen_blur without secret text or text_sha256.
    payload = result.to_dict()
    assert payload["screen_blur"] == {
        "measured": True,
        "reason": None,
        "regions": [
            {
                "id": "sb-1234abcd",
                "source": "broll-one",
                "kind": "key",
                "start_s": 1.5,
                "end_s": 2.5,
                "box": list(region.box),
            }
        ],
        "added": [],
        "dropped": ["sb-deadbeef"],
    }
    assert "text_sha256" not in payload["screen_blur"]["regions"][0]
    dumped = json.dumps(payload)
    assert secret not in dumped
    assert digest not in dumped


def test_still_insert_blur_applies_without_enable(
    tmp_path: Path, pictures: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stage, "CRF", 0)
    monkeypatch.setattr(stage, "PRESET", "ultrafast")
    root = project(tmp_path / "project", pictures, frames=30, hold_frames=0)
    layers(root, pictures, monkeypatch, titles=[])
    monkeypatch.setattr(stage, "captions", lambda _: {"layer": None})

    still = overlay_image(
        tmp_path / "shot.png",
        "color=c=blue:s=540x960,drawbox=x=120:y=250:w=300:h=100:c=yellow:t=fill",
    )
    lane(root, [{**insert(root, still, 0, 30, identifier="broll-still"), "motion": "still"}],
         name="broll")
    region = Region(
        id="sb-11112222",
        source="broll-still",
        kind="key",
        text_sha256=patterns.text_sha256(_fake_secret("s")),
        start_s=None,
        end_s=None,
        box=(110 / 540, 240 / 960, 320 / 540, 120 / 960),
    )
    monkeypatch.setattr(
        regions,
        "picture_regions",
        lambda *_args, **_kwargs: {
            "measured": True,
            "reason": None,
            "regions": [region],
            "added": [],
            "dropped": [],
        },
    )
    out, _ = render(root)
    graph = (root / "work/picture.ffgraph").read_text(encoding="utf-8")
    assert "delogo=x=110:y=240:w=320:h=120" in graph
    assert "between(t," not in graph
    for frame in (0, 15, 29):
        px = synth.picture_pixels(out, frame)
        assert_colour(px[520:680, 260:820], (0, 0, 255))


def test_screen_recording_cut_blur_and_zoom_from_cut(
    tmp_path: Path, pictures: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stage, "CRF", 0)
    monkeypatch.setattr(stage, "PRESET", "ultrafast")
    # Native take is larger than 1080x1920 and solid red; cut is blue with a centred yellow box.
    # Without from_cut=True the zoom would decode the red native take instead of the blurred cut.
    custom = {
        **pictures,
        "cut": synth.picture_source(
            tmp_path / "screen-cut.mov",
            "color=c=blue:s=1080x1920:r=30,drawbox=x=440:y=860:w=200:h=100:c=yellow:t=fill",
            90,
        ),
        "take": synth.picture_source(
            tmp_path / "screen-take.mov",
            "color=c=red:s=1440x2560:r=30",
            90,
        ),
    }
    root = project(tmp_path / "project", custom, frames=90, hold_frames=0)
    data = json.loads((root / "project.json").read_bytes())
    data["video_type"] = "screen_recording"
    write_json(root / "project.json", data)
    layers(root, pictures, monkeypatch, titles=[])
    monkeypatch.setattr(stage, "captions", lambda _: {"layer": None})
    lane(
        root,
        [{
            "id": "agent-zoom",
            "kind": "zoom",
            "start": {"time": 1.0},
            "end": {"time": 2.0},
            "peak_scale": 1.10,
            "center": [0.5, 0.5],
        }],
        name="agent",
    )

    secret = _fake_secret("z")
    line = TextLine(f"API_KEY={secret}", 0.99, (430 / 1080, 850 / 1920, 220 / 1080, 120 / 1920))
    empty = ImageText(1080, 1920, ())
    # Kept frames at 0.5..1.5 s hold through 2.0 s (frames 15..60), then clear at 2.0 s.
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(
        reader,
        "read_video",
        lambda *_args, **_kwargs: [
            (0.0, empty),
            (0.5, ImageText(1080, 1920, (line,))),
            (1.0, ImageText(1080, 1920, (line,))),
            (1.5, ImageText(1080, 1920, (line,))),
            (2.0, empty),
            (2.5, empty),
        ],
    )

    out, result = render(root)

    # Frame 5 (0.17 s, outside blur window): yellow box stays visible on base.
    assert_colour(synth.picture_pixels(out, 5)[880:940, 460:620], (255, 255, 0))
    # Frame 20 (0.67 s, inside blur window, before zoom): base box is smeared to blue.
    assert_colour(synth.picture_pixels(out, 20)[880:940, 460:620], (0, 0, 255))
    # Frame 45 (1.50 s, inside zoom [30, 60) and blur window): zoomed frame is blue (from blurred
    # cut, neither red native take nor unblurred yellow).
    zoom_frame = synth.picture_pixels(out, 45)
    assert_colour(zoom_frame[880:940, 460:620], (0, 0, 255))
    assert_colour(zoom_frame[100:200, 100:200], (0, 0, 255))
    # Frame 75 (2.50 s, after blur window and zoom): yellow box returns.
    assert_colour(synth.picture_pixels(out, 75)[880:940, 460:620], (255, 255, 0))

    encode = picture_command(result)
    assert not any(Path(arg).name == "t1.mov" for arg in encode)
    assert not any("not larger than the canvas" in warning for warning in result.warnings)

    sb = result.to_dict()["screen_blur"]
    assert sb["measured"] is True
    assert len(sb["regions"]) == 1
    assert sb["regions"][0]["source"] == "cut"
    assert "text_sha256" not in sb["regions"][0]
    assert secret not in json.dumps(result.to_dict())


def test_added_box_blurs_base_under_captions_even_when_unmeasured(
    tmp_path: Path, pictures: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stage, "CRF", 0)
    monkeypatch.setattr(stage, "PRESET", "ultrafast")
    custom = {
        **pictures,
        "cut": synth.picture_source(
            tmp_path / "base-cut.mov",
            "color=c=blue:s=1080x1920:r=30,drawbox=x=200:y=1400:w=400:h=200:c=yellow:t=fill",
            60,
        ),
        "captions": synth.picture_source(
            tmp_path / "captions-60.mov",
            "color=c=lime:s=100x80:r=30,format=rgba",
            60,
            alpha=True,
        ),
    }
    root = project(tmp_path / "project", custom, frames=60, hold_frames=0)
    shutil.copyfile(custom["captions"], root / "captions.mov")
    monkeypatch.setattr(stage, "graphics", lambda _: {"elements": []})
    # Caption layer sits strictly inside the added blur box (180, 1380, 440, 240).
    monkeypatch.setattr(stage, "captions", lambda _: {"layer": {
        "path": "captions.mov", "x": 350, "y": 1460, "width": 100, "height": 80,
        "start_frame": 0, "frames": 60,
    }})

    # Reader stays disabled (conftest default): added box still applies.
    regions.blur_add(str(root), 0.5, 1.5, 180, 1380, 440, 240)
    out, result = render(root)

    sb = result.to_dict()["screen_blur"]
    assert sb["measured"] is False
    assert sb["reason"] == "screen text is not read in tests"
    assert sb["regions"] == []
    assert sb["added"] == [{
        "id": "add-1", "start_s": 0.5, "end_s": 1.5, "box": [180, 1380, 440, 240],
    }]

    # Frame 30 (1.0 s, inside [0.5, 1.5]): base inside box is smeared blue, caption stays lime.
    mid = synth.picture_pixels(out, 30)
    assert_colour(mid[1440:1560, 220:320], (0, 0, 255))
    assert_colour(mid[1470:1530, 360:440], (0, 255, 0))

    # Frames 5 and 55 (outside [0.5, 1.5]): base stays yellow, caption stays lime.
    for frame in (5, 55):
        px = synth.picture_pixels(out, frame)
        assert_colour(px[1440:1560, 220:320], (255, 255, 0))
        assert_colour(px[1470:1530, 360:440], (0, 255, 0))


def test_assembly_snapshot_screen_blur_inputs_and_plan_retention(
    assembled_project: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    root = assembled_project

    # Talking head without B-roll and without a plan keeps inputs completely untouched.
    baseline = assemble.assembly_snapshot(ProjectContext(root))
    assert "picture:screen_blur" not in baseline.inputs
    assert regions.PLAN_FILE not in baseline.small_files

    data = json.loads((root / "project.json").read_bytes())
    data["video_type"] = "talking_head"
    write_json(root / "project.json", data)
    talking_head = assemble.assembly_snapshot(ProjectContext(root))
    assert talking_head.inputs == baseline.inputs
    assert "picture:screen_blur" not in talking_head.inputs

    # Plan file adds picture:screen_blur, retains plans/screen-blur.json, and tracks mutations.
    regions.blur_add(str(root), 0.5, 1.5, 100, 200, 300, 80)
    with_plan = assemble.assembly_snapshot(ProjectContext(root))
    assert with_plan.small_files[regions.PLAN_FILE] == (root / regions.PLAN_FILE).read_bytes()
    assert with_plan.inputs["picture:screen_blur"] == projection_sha256({
        "version": regions.VERSION,
        "plan": regions.load_plan(root),
        "measured": False,
    })
    retained = root / "retained-snapshot"
    assemble._retained(with_plan, retained)
    assert (retained / regions.PLAN_FILE).read_bytes() == with_plan.small_files[regions.PLAN_FILE]

    regions.blur_add(str(root), 1.5, 2.5, 120, 260, 200, 60)
    with_two = assemble.assembly_snapshot(ProjectContext(root))
    assert with_two.inputs["picture:screen_blur"] != with_plan.inputs["picture:screen_blur"]

    regions.blur_drop(str(root), "add-2")
    after_drop = assemble.assembly_snapshot(ProjectContext(root))
    assert after_drop.inputs["picture:screen_blur"] == with_plan.inputs["picture:screen_blur"]

    with monkeypatch.context() as patch:
        patch.setattr(reader, "unavailable_reason", lambda: None)
        measured_snap = assemble.assembly_snapshot(ProjectContext(root))
        assert measured_snap.inputs["picture:screen_blur"] == projection_sha256({
            "version": regions.VERSION,
            "plan": regions.load_plan(root),
            "measured": True,
        })
        assert (
            measured_snap.inputs["picture:screen_blur"] != with_plan.inputs["picture:screen_blur"]
        )

    (root / regions.PLAN_FILE).unlink()
    assert assemble.assembly_snapshot(ProjectContext(root)).inputs == baseline.inputs

    # screen_recording without a plan adds picture:screen_blur with plan=None.
    data["video_type"] = "screen_recording"
    write_json(root / "project.json", data)
    sr_snap = assemble.assembly_snapshot(ProjectContext(root))
    assert regions.PLAN_FILE not in sr_snap.small_files
    assert sr_snap.inputs["picture:screen_blur"] == projection_sha256({
        "version": regions.VERSION,
        "plan": None,
        "measured": False,
    })

    # Talking head with a B-roll insert (and no plan) also adds picture:screen_blur.
    data["video_type"] = "talking_head"
    write_json(root / "project.json", data)
    image = overlay_image(root / "broll-shot.png", "color=c=blue:s=540x960")
    fragment = root / "insert-fragment.json"
    write_json(fragment, {"schema": "yap-studio/timeline@1", "elements": [{
        "id": "broll-one",
        "kind": "insert",
        "start": {"time": 0.5},
        "end": {"time": 2.0},
        "media": {"path": image.name, "sha256": receipt.sha256_file(image)},
    }]})
    add_timeline(root, fragment, lane="broll").require_valid()
    captions(root)
    graphics(root)
    music(root)
    broll_snap = assemble.assembly_snapshot(ProjectContext(root))
    assert regions.PLAN_FILE not in broll_snap.small_files
    assert broll_snap.inputs["picture:screen_blur"] == projection_sha256({
        "version": regions.VERSION,
        "plan": None,
        "measured": False,
    })

    assembled = assemble.assemble(root)
    assert assembled["status"] == "verified"
    final_receipt = read_receipt(root / "final")
    assert final_receipt is not None
    assert final_receipt["screen_ranges"] == [[0.5, 2.0]]


def test_right_edge_blur_box_leaves_no_bright_streak_at_frame_edge(
    tmp_path: Path, pictures: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stage, "CRF", 0)
    monkeypatch.setattr(stage, "PRESET", "ultrafast")
    custom = {
        **pictures,
        "cut": synth.picture_source(
            tmp_path / "edge-cut.mov",
            (
                "color=c=blue:s=1080x1920:r=30,"
                "drawbox=x=860:y=600:w=218:h=120:c=yellow:t=fill,"
                "drawbox=x=0:y=100:w=1080:h=240:c=white:t=fill,"
                "drawbox=x=12:y=160:w=300:h=80:c=black:t=fill"
            ),
            60,
        ),
    }
    root = project(tmp_path / "project", custom, frames=60, hold_frames=0)
    layers(root, pictures, monkeypatch, titles=[])
    monkeypatch.setattr(stage, "captions", lambda _: {"layer": None})

    # Right box reaches x = W = 1080 over the yellow bar; left box touches x = 0 on the white band.
    regions.blur_add(str(root), 0.5, 1.5, 840, 580, 240, 160)
    regions.blur_add(str(root), 0.5, 1.5, 0, 140, 400, 120)
    out, _ = render(root)

    graph = (root / "work/picture.ffgraph").read_text(encoding="utf-8")
    assert "pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear," in graph
    assert "crop=iw-4:ih-4:2:2" in graph

    # Inside the box window (frame 30): rightmost column x = W - 1 has no yellow streak,
    # and the left-edge blur box on the white band stays close to white (no dark pad gradient).
    inside = synth.picture_pixels(out, 30)
    edge_col = inside[610:710, -1]
    assert int(edge_col[:, 0].max()) < 30
    assert int(edge_col[:, 1].max()) < 30
    assert int(inside[610:710, 870:, 0].max()) < 30
    assert float(inside[150:250, :4].mean()) >= 200
    assert float(inside[170:230, 30:290].mean()) >= 200

    # Outside the box window (frame 5): yellow bar and dark bar stay intact.
    outside = synth.picture_pixels(out, 5)
    assert_colour(outside[610:710, -10:-4], (255, 255, 0))
    assert_colour(outside[170:230, 30:290], (0, 0, 0))


def test_split_broll_over_screen_recording_cut_blurs_bottom_half_in_window(
    tmp_path: Path, pictures: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stage, "CRF", 0)
    monkeypatch.setattr(stage, "PRESET", "ultrafast")
    custom = {
        **pictures,
        "cut": synth.picture_source(
            tmp_path / "split-screen-cut.mov",
            "color=c=blue:s=1080x1920:r=30,drawbox=x=400:y=600:w=280:h=120:c=yellow:t=fill",
            90,
        ),
    }
    root = project(tmp_path / "project", custom, frames=90, hold_frames=0)
    data = json.loads((root / "project.json").read_bytes())
    data["video_type"] = "screen_recording"
    write_json(root / "project.json", data)
    layers(root, pictures, monkeypatch, titles=[])
    monkeypatch.setattr(stage, "captions", lambda _: {"layer": None})
    # Split insert spans frames 15..75 (0.5..2.5 s) over the cut.
    lane(root, [insert(root, pictures["insert"], 15, 75, fit="split")], name="broll")
    face = Box(440, 650, 200, 280)
    faces = measured(((face,),) * 90)
    monkeypatch.setattr(face_project, "cut_faces", lambda *_args: faces)

    # Cut secret window [1.0, 2.0] s (frames 30..60) sits strictly inside the split [15, 75).
    cut_region = Region(
        id="sb-55667788",
        source="cut",
        kind="key",
        text_sha256=patterns.text_sha256(_fake_secret("b")),
        start_s=1.0,
        end_s=2.0,
        box=(380 / 1080, 580 / 1920, 320 / 1080, 160 / 1920),
    )
    monkeypatch.setattr(
        regions,
        "picture_regions",
        lambda *_args, **_kwargs: {
            "measured": True,
            "reason": None,
            "regions": [cut_region],
            "added": [],
            "dropped": [],
        },
    )

    out, _ = render(root)
    layout = split.calculate_layout("broll-one", [face])
    mapped = layout.map_box(Box(460, 620, 160, 80))
    box = (round(mapped.x), round(mapped.y), round(mapped.w), round(mapped.h))

    # Inside split AND inside cut blur window (frame 45 = 1.5 s): top is red, bottom box is blue.
    assert_colour(synth.picture_pixels(out, 45, box=(500, 400, 40, 40)), (255, 0, 0))
    assert_colour(synth.picture_pixels(out, 45, box=box), (0, 0, 255))

    # Inside split AND outside cut blur window (frames 20, 70): bottom box stays yellow,
    # proving delogo ran on the cut clock before trim.
    for frame in (20, 70):
        assert_colour(synth.picture_pixels(out, frame, box=(500, 400, 40, 40)), (255, 0, 0))
        assert_colour(synth.picture_pixels(out, frame, box=box), (255, 255, 0))


def test_render_picture_fails_closed_when_screen_text_helper_fails(
    tmp_path: Path, pictures: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = (
        "Couldn't read the screen text to check for secrets; "
        "run it again when the Mac is less busy."
    )
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    root = project(tmp_path / "project", pictures, frames=30, hold_frames=0)
    layers(root, pictures, monkeypatch, titles=[])
    monkeypatch.setattr(stage, "captions", lambda _: {"layer": None})
    still = overlay_image(tmp_path / "shot.png")
    lane(
        root,
        [{**insert(root, still, 0, 30, identifier="broll-one"), "motion": "still"}],
        name="broll",
    )

    helper = tmp_path / "failing-helper"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.write('Vision failed at image 0: CRImageReaderError error 1\\n')\n"
        "sys.exit(4)\n",
        encoding="utf-8",
    )
    helper.chmod(0o700)
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(reader, "helper_executable", lambda: helper)

    out = root / "work/picture.mp4"
    with pytest.raises(ProcessingError) as caught:
        stage.render_picture(root, out, work_dir=out.parent)
    assert isinstance(caught.value, YapError)
    assert caught.value.message == expected
    assert caught.value.returncode == 4
    assert caught.value.suggested_action is not None
    assert "again" in caught.value.suggested_action.lower()


def test_uncataloged_camera_named_insert_is_detected_and_blurred_in_render_picture(
    tmp_path: Path, pictures: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    monkeypatch.setattr(stage, "CRF", 0)
    monkeypatch.setattr(stage, "PRESET", "ultrafast")

    root = project(tmp_path / "project", pictures, frames=60, hold_frames=0)
    data = json.loads((root / "project.json").read_bytes())
    data["video_type"] = "talking_head"
    write_json(root / "project.json", data)
    layers(root, pictures, monkeypatch, titles=[])
    monkeypatch.setattr(stage, "captions", lambda _: {"layer": None})

    # Place an uncataloged video literally named "IMG_1234.mov" in the project.
    clip = synth.picture_source(
        root / "IMG_1234.mov",
        "color=c=blue:s=540x960:r=30,drawbox=x=120:y=250:w=300:h=100:c=yellow:t=fill",
        60,
    )
    lane(
        root,
        [
            {
                "id": "broll-camname",
                "kind": "insert",
                "start": {"time": 0.0},
                "end": {"time": 2.0},
                "media": {"path": clip.name, "sha256": receipt.sha256_file(clip)},
            }
        ],
        name="broll",
    )

    secret = _fake_secret("k")
    line = TextLine(f"API_KEY={secret}", 0.99, (110 / 540, 240 / 960, 320 / 540, 120 / 960))
    empty = ImageText(540, 960, ())
    seen: list[str] = []

    def fake_read_video(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5
    ) -> list[tuple[float, ImageText]]:
        del start_s, end_s, every
        name = Path(path).name
        seen.append(name)
        if name == "IMG_1234.mov":
            return [
                (0.0, empty),
                (0.5, ImageText(540, 960, (line,))),
                (1.0, ImageText(540, 960, (line,))),
                (1.5, empty),
            ]
        pytest.fail(f"unexpected source read for talking_head project: {name}")

    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(reader, "read_video", fake_read_video)

    out, result = render(root)

    assert seen == ["IMG_1234.mov"]
    sb = result.to_dict()["screen_blur"]
    assert sb["measured"] is True
    assert len(sb["regions"]) == 1
    assert sb["regions"][0]["source"] == "broll-camname"
    # Frame 30 (1.0 s, inside the secret window): yellow box is blurred to blue.
    assert_colour(synth.picture_pixels(out, 30)[520:680, 260:820], (0, 0, 255))
    # Frame 5 (0.17 s, outside the secret window): yellow box stays visible.
    assert_colour(synth.picture_pixels(out, 5)[520:680, 260:820], (255, 255, 0))


def test_catalog_clip_demo_mp4_is_detected_blurred_and_range_verified(
    tmp_path: Path, pictures: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_screen_blur_regions import _write_catalog

    from yap_studio.verify import verify

    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    config_dir = tmp_path / "config"
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(config_dir))
    monkeypatch.setattr(stage, "CRF", 0)
    monkeypatch.setattr(stage, "PRESET", "ultrafast")

    root = project(tmp_path / "project", pictures, frames=60, hold_frames=0)
    data = json.loads((root / "project.json").read_bytes())
    data["video_type"] = "talking_head"
    write_json(root / "project.json", data)
    layers(root, pictures, monkeypatch, titles=[])
    monkeypatch.setattr(stage, "captions", lambda _: {"layer": None})

    # Insert named demo.mp4 catalogued as media_type="clip" must still be scanned and blurred.
    clip = synth.picture_source(
        root / "demo.mp4",
        "color=c=blue:s=540x960:r=30,drawbox=x=120:y=250:w=300:h=100:c=yellow:t=fill",
        60,
    )
    clip_sha = receipt.sha256_file(clip)
    _write_catalog(config_dir, [(clip_sha, "clip", clip.stat().st_size)])

    lane(
        root,
        [
            {
                "id": "broll-demo",
                "kind": "insert",
                "start": {"time": 0.5},
                "end": {"time": 1.5},
                "media": {"path": clip.name, "sha256": clip_sha},
            }
        ],
        name="broll",
    )

    secret = _fake_secret("d")
    line = TextLine(f"API_KEY={secret}", 0.99, (110 / 540, 240 / 960, 320 / 540, 120 / 960))
    empty = ImageText(540, 960, ())
    seen: list[str] = []

    def fake_read_render(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5
    ) -> list[tuple[float, ImageText]]:
        del start_s, end_s, every
        name = Path(path).name
        seen.append(name)
        if name == "demo.mp4":
            return [
                (0.0, empty),
                (0.3, ImageText(540, 960, (line,))),
                (0.7, empty),
            ]
        pytest.fail(f"unexpected source read for talking_head project: {name}")

    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(reader, "read_video", fake_read_render)

    out, result = render(root)

    assert seen == ["demo.mp4"]
    sb = result.to_dict()["screen_blur"]
    assert sb["measured"] is True
    assert len(sb["regions"]) == 1
    assert sb["regions"][0]["source"] == "broll-demo"
    # Output frame 30 (1.0 s -> source 0.5 s, inside [0.3, 0.7)): yellow box is blurred to blue.
    assert_colour(synth.picture_pixels(out, 30)[520:680, 260:820], (0, 0, 255))
    # Output frame 18 (0.6 s -> source 0.1 s, before 0.3 s): yellow box stays visible.
    assert_colour(synth.picture_pixels(out, 18)[520:680, 260:820], (255, 255, 0))

    # screen_ranges includes demo.mp4's output range [0.5, 1.5], and verify reads that range.
    timeline = ProjectContext(root).resolved_timeline()
    ranges = regions.screen_ranges(root, timeline)
    assert ranges == [(0.5, 1.5)]

    final_video = root / "final" / f"{data['name']}.mp4"
    final_video.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out, final_video)
    write_json(
        root / "final/receipt.json",
        {
            "schema": "yap-studio/stage-receipt@1",
            "stage": "final",
            "status": "verified",
            "outputs": [
                {
                    "path": final_video.relative_to(root).as_posix(),
                    "sha256": receipt.sha256_file(final_video),
                    "bytes": final_video.stat().st_size,
                }
            ],
            "screen_ranges": [[a, b] for a, b in ranges],
        },
    )

    verify_calls: list[tuple[Path, float, float | None]] = []

    def fake_read_verify(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5
    ) -> list[tuple[float, ImageText]]:
        del every
        verify_calls.append((Path(path), start_s, end_s))
        return [(0.5, ImageText(1080, 1920, ()))]

    monkeypatch.setattr(reader, "read_video", fake_read_verify)
    report = verify(str(final_video), asr="none", loudness="note")
    assert verify_calls == [(final_video.resolve(), 0.5, 1.5)]
    assert report["checks"]["privacy.secret"] == {
        "ran": True,
        "status": "pass",
        "reason": None,
    }


def test_screen_recording_cropped_take_secret_delogo_on_cut_base(
    tmp_path: Path, pictures: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(stage, "CRF", 0)
    monkeypatch.setattr(stage, "PRESET", "ultrafast")

    # 1920x1080 landscape screen take cropped to 1080x1920 vertical cut.
    # A line at x=120..1020, y=300..344 in 1920x1080 maps (with 13.2px pad) to x=0..670, y=510..635
    # in the 1080x1920 cut. Put a dark bar on a white frame inside that mapped region.
    custom = {
        **pictures,
        "cut": synth.picture_source(
            tmp_path / "cropped-screen-cut.mov",
            "color=c=white:s=1080x1920:r=30,drawbox=x=8:y=540:w=592:h=60:c=black:t=fill",
            90,
        ),
        "take": synth.picture_source(
            tmp_path / "landscape-screen-take.mov",
            "color=c=black:s=1920x1080:r=30",
            90,
        ),
    }
    root = project(tmp_path / "project", custom, frames=90, hold_frames=0)
    data = json.loads((root / "project.json").read_bytes())
    data["video_type"] = "screen_recording"
    write_json(root / "project.json", data)
    layers(root, pictures, monkeypatch, titles=[])
    monkeypatch.setattr(stage, "captions", lambda _: {"layer": None})

    secret = "s" + "k-test-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    line = TextLine(f"API_KEY={secret}", 0.99, (120 / 1920, 300 / 1080, 900 / 1920, 44 / 1080))
    empty = ImageText(1920, 1080, ())
    seen: list[tuple[str, tuple[int, int] | None]] = []

    def fake_read_video(
        path: Path | str,
        *,
        start_s: float = 0.0,
        end_s: float | None = None,
        every: float = 0.5,
        frames: tuple[int, int] | None = None,
    ) -> list[tuple[float, ImageText]]:
        del end_s, every
        name = Path(path).name
        seen.append((name, frames))
        if name == "t1.mov":
            return [
                (0.0, empty),
                (0.5, empty),
                (1.0, ImageText(1920, 1080, (line,))),
                (1.5, ImageText(1920, 1080, (line,))),
                (2.0, empty),
                (2.5, empty),
            ]
        assert name == "cut.mp4"
        return [(start_s, ImageText(1080, 1920, ()))]

    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(reader, "read_video", fake_read_video)

    out, result = render(root)

    assert seen == [("t1.mov", (0, 90)), ("t1.mov", (29, 61)), ("cut.mp4", None)]
    graph = (root / "work/picture.ffgraph").read_text(encoding="utf-8")
    assert (
        "pad=iw+4:ih+4:2:2,fillborders=left=2:right=2:top=2:bottom=2:mode=smear,delogo=x=2:y="
        in graph
    )
    assert "crop=iw-4:ih-4:2:2" in graph

    sb = result.to_dict()["screen_blur"]
    assert sb["measured"] is True
    assert len(sb["regions"]) == 1
    assert sb["regions"][0]["source"] == "cut"
    assert sb["regions"][0]["box"][0] == 0.0

    # Frame 45 (1.5 s, inside [1.0, 2.0] window): mapped left-edge box smears the dark bar to white
    # and keeps the left edge columns close to white without a dark pad gradient.
    inside = synth.picture_pixels(out, 45)
    assert float(inside[545:595, :4].mean()) >= 200
    assert_colour(inside[545:595, 20:560], (255, 255, 255))
    # Frame 10 (0.33 s, outside blur window): dark bar stays visible.
    outside = synth.picture_pixels(out, 10)
    assert_colour(outside[545:595, 20:560], (0, 0, 0))
