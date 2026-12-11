"""End-to-end real-media test: horizontal parent -> shorts make -> full run/verify."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import synth
from test_assemble import refuse_unexpected_matte_work  # noqa: F401
from test_cli_captions import fake_layers  # noqa: F401
from test_cut import make_project, time_segment, write_edit, write_json
from voice_helpers import linked

from yap_studio import ffmpeg, shorts, voice
from yap_studio.project.receipts import StageRun, read_receipt
from yap_studio.project.status import ProjectContext, ingest_inputs
from yap_studio.stages.cut import cut
from yap_studio.stages.run import run
from yap_studio.voice.store import approved_fixes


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


def test_make_short_carries_approved_voice_fix(
    tmp_path: Path, fake_voice: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    words = [
        "Bright", "morning", "starts.",
        "The", "coal", "flunge", "works!",
        "Quiet", "garden", "home.",
    ]
    source = synth.voiced_source(
        tmp_path / "source.mov",
        [(i + 0.2, i + 0.8) for i in range(len(words))],
        seconds=len(words),
    )
    parent = make_project(
        tmp_path / "parent",
        [source],
        word_rows=[[(word, i + 0.2, i + 0.8) for i, word in enumerate(words)]],
    )
    data = json.loads((parent / "project.json").read_text(encoding="utf-8"))
    data["takes"][0]["voiceover"] = True
    write_json(parent / "project.json", data)
    write_edit(parent, [time_segment("s1", "t1", 0, len(words))])

    linked(parent, monkeypatch)
    voice.propose(parent, "t1:4", "t1:5", "cold plunge")
    voice.make(parent, ["f1"], yes=True, max_credits=20)
    approved = voice.decide(parent, "f1", "approve", via="review")

    parent_cut = cut(parent)
    assert parent_cut["status"] == "verified", parent_cut

    monkeypatch.setattr(shorts, "MIN_S", 2.0)
    monkeypatch.setattr(shorts, "MAX_S", 5.0)
    proposed = shorts.propose(parent)
    proposals_path = Path(proposed["proposals"])
    proposals_doc = json.loads(proposals_path.read_text(encoding="utf-8"))
    proposals_doc["moments"] = [{
        "id": "cold-plunge",
        "from": "s2",
        "to": "s2",
        "hook": "The cold plunge works",
        "reason": "Lands the corrected phrase cleanly in one punchy sentence.",
        "accepted": True,
    }]
    proposals_path.write_text(json.dumps(proposals_doc, indent=2) + "\n", encoding="utf-8")

    made = shorts.make(parent)
    assert len(made["children"]) == 1
    child = Path(made["children"][0]["dir"])

    child_fixes_path = child / "voice/fixes.json"
    assert child_fixes_path.is_file()
    assert (child / "voice/consent.json").is_file()
    child_fixes_doc = json.loads(child_fixes_path.read_text(encoding="utf-8"))
    assert child_fixes_doc["fixes"] == [approved]
    assert [fix["id"] for fix in approved_fixes(child)] == ["f1"]
    for row in (approved["patch"], approved["clips"]["before"], approved["clips"]["after"]):
        assert (child / row["path"]).read_bytes() == (parent / row["path"]).read_bytes()

    child_cut = cut(child)
    assert child_cut["status"] == "verified", child_cut
    record = json.loads((child / "cut/receipt.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in record["voice_fixes"]] == ["f1"]
    cut_words = json.loads((child / "cut/cut-words.json").read_text(encoding="utf-8"))["words"]
    assert [row["text"] for row in cut_words if row["id"] in ("t1:4", "t1:5")] == [
        "cold", "plunge",
    ]
