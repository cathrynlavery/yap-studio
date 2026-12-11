"""End-to-end real-media test: horizontal parent -> shorts make -> full run/verify."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import synth
from test_assemble import refuse_unexpected_matte_work  # noqa: F401
from test_cli_captions import fake_layers  # noqa: F401
from test_cut import make_project, time_segment, write_edit, write_json

from yap_studio import ffmpeg, shorts
from yap_studio.project.receipts import StageRun, read_receipt
from yap_studio.project.status import ProjectContext, ingest_inputs
from yap_studio.stages.cut import cut
from yap_studio.stages.run import run


def test_horizontal_parent_make_short_and_run_verified_vertical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))

    source = synth.loudness_master(
        tmp_path / "source.mov", frames=120, picture_filter="scale=320:180",
    )
    word_rows = [[
        ("Opening", 0.2, 0.55),
        ("sentence", 0.6, 0.95),
        ("starts.", 1.0, 1.3),
        ("Middle", 1.5, 1.8),
        ("point", 1.85, 2.15),
        ("lands", 2.2, 2.5),
        ("well!", 2.55, 2.85),
        ("Final", 3.0, 3.3),
        ("thought", 3.35, 3.65),
        ("ends.", 3.7, 3.9),
    ]]
    parent = make_project(
        tmp_path / "parent", [source], word_rows=word_rows, ingest_manifest=True,
    )
    data = json.loads((parent / "project.json").read_bytes())
    data.update(
        shape="horizontal",
        asr={"engine": "none"},
        music={"mode": "none"},
        audio={"mode": "preserve"},
        platform="none",
        style="style.json",
    )
    write_json(
        parent / "style.json",
        {
            "schema_version": 1,
            "name": "Horizontal Fixture",
            "music": {"sound_effects": "none", "sound_effects_fallback": "none"},
            "broll": {"color_match": "off"},
            "captions": {"size_px": 64},
        },
    )
    write_json(parent / "project.json", data)
    previous = read_receipt(parent / "ingest")
    assert previous is not None
    with StageRun(parent, "ingest") as stage_run:
        for name, digest in ingest_inputs(ProjectContext(parent)).items():
            stage_run.record_inputs(name, digest)
        stage_run.outputs.update({item["path"]: item for item in previous["outputs"]})
        stage_run.finish()

    write_edit(parent, [time_segment("s1", "t1", 0, 4)], end_hold_s=0.3)
    cut_result = cut(parent)
    assert cut_result["status"] == "verified", cut_result

    monkeypatch.setattr(shorts, "MIN_S", 1.5)
    monkeypatch.setattr(shorts, "MAX_S", 3.0)

    proposed = shorts.propose(parent)
    proposals_path = Path(proposed["proposals"])
    proposals_doc = json.loads(proposals_path.read_text(encoding="utf-8"))
    proposals_doc["moments"] = [{
        "id": "middle-payoff",
        "from": "s2",
        "to": "s3",
        "hook": "Middle point lands well",
        "reason": "Starts on a clean thought and lands the payoff.",
        "accepted": True,
    }]
    proposals_path.write_text(json.dumps(proposals_doc, indent=2) + "\n", encoding="utf-8")

    made = shorts.make(parent)
    assert len(made["children"]) == 1
    assert made["children"][0]["state"] == "created"
    assert made["children"][0]["warnings"] == [shorts.UNMEASURED_FACES_WARNING]
    child = Path(made["children"][0]["dir"])

    result = run(child)
    assert result["status"] == "finished", result["stopped"]
    final_receipt = read_receipt(child / "final")
    assert final_receipt is not None
    assert final_receipt["status"] == "verified"

    final_media = child / result["final"]
    assert final_media.is_file()
    info = ffmpeg.probe(final_media)
    assert (info.width, info.height) == (1080, 1920)
