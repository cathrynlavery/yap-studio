"""Tests for vertical shorts window proposals, child creation, and CLI."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from yap_studio import cli, elevenlabs, shorts
from yap_studio.errors import OutputPathError, ValidationError, YapError
from yap_studio.faces.model import Box, FaceBox, FacesData, VideoIdentity
from yap_studio.grade import GradeSpec
from yap_studio.project.model import CutWord, CutWords, load_project, parse_document
from yap_studio.project.receipts import StageRun, read_receipt
from yap_studio.project.status import (
    STAGES,
    ProjectContext,
    _stage_state,
    cut_inputs,
    ingest_inputs,
)
from yap_studio.taste import add_proposals, approve
from yap_studio.voice import model as voice_model
from yap_studio.voice import store as voice_store


def _make_words(
    sentence_specs: list[tuple[list[str], float, float, list[float | None] | None]],
    *,
    take: str = "t1",
) -> list[dict]:
    """Build cut-word dicts from (tokens, start_s, end_s, confs) tuples."""
    words: list[dict] = []
    word_index = 0
    for tokens, start_s, end_s, confs in sentence_specs:
        step = (end_s - start_s) / len(tokens)
        for i, token in enumerate(tokens):
            w_start = round(start_s + i * step, 6)
            w_end = round(end_s if i == len(tokens) - 1 else start_s + (i + 1) * step, 6)
            conf = 0.9 if confs is None else confs[i]
            words.append({
                "id": f"{take}:{word_index}",
                "segment": "seg1",
                "text": token,
                "start": w_start,
                "end": w_end,
                "conf": conf,
            })
            word_index += 1
    return words


def _write_project(
    root: Path,
    *,
    words: list[dict],
    shape: str | None = "horizontal",
    write_cut: bool = True,
    write_ingest: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    project: dict = {
        "schema": "yap-studio/project@1",
        "name": "story",
        "takes": [{"id": "t1", "path": "take.mov"}],
    }
    if shape is not None:
        project["shape"] = shape
    (root / "project.json").write_text(json.dumps(project), encoding="utf-8")

    ingest_bytes = json.dumps({"take": "t1", "words": []}).encode("utf-8")
    if write_ingest:
        ingest_file = root / "ingest/t1/words.json"
        ingest_file.parent.mkdir(parents=True, exist_ok=True)
        ingest_file.write_bytes(ingest_bytes)

    if write_cut:
        cut_file = root / "cut/cut-words.json"
        cut_file.parent.mkdir(parents=True, exist_ok=True)
        cut_doc = {
            "schema": "yap-studio/cut-words@1",
            "time_base": "output",
            "words_sha256": {"t1": hashlib.sha256(ingest_bytes).hexdigest()},
            "words": words,
        }
        cut_file.write_text(json.dumps(cut_doc), encoding="utf-8")
    return root


def _long_sentence_specs() -> list[tuple[list[str], float, float, list[float | None] | None]]:
    """Build 8 sentences spanning 0.12 s to 74.5 s (~9 s each)."""
    specs: list[tuple[list[str], float, float, list[float | None] | None]] = [
        (["First", "line", "opens", "here."], 0.12, 9.12, [0.9, 0.95, None, 0.94]),
        (["Second", "line", "keeps", "going!"], 9.52, 18.52, [None, None, None, None]),
        (["Third", "line", "asks", "why?"], 18.82, 27.82, [0.8, 0.9, 0.85, 0.85]),
        (["Fourth", "line", "crosses", "thirty."], 28.02, 37.02, None),
        (["Fifth", "line", "builds", "tension."], 37.22, 46.22, None),
        (["Sixth", "line", "hits", "peak."], 46.42, 55.42, None),
        (["Seventh", "line", "wraps", "nicely."], 55.62, 64.62, None),
        (["Eighth", "line", "without", "period"], 64.82, 74.5, None),
    ]
    return specs


def test_sentences_and_windows_bounds() -> None:
    raw_words = _make_words(_long_sentence_specs())
    cut_words = CutWords(
        time_base="output",
        words_sha256={"t1": "0" * 64},
        words=tuple(CutWord(**w) for w in raw_words),
    )

    items = shorts.sentences(cut_words)
    assert [item["id"] for item in items] == [f"s{i}" for i in range(1, 9)]

    # Verify per-sentence facts and rounding.
    s1, s2 = items[0], items[1]
    assert s1["start_s"] == 0.12
    assert s1["end_s"] == 9.12
    assert s1["text"] == "First line opens here."
    assert s1["words"] == 4
    assert s1["words_per_s"] == 0.44
    assert s1["pause_before_s"] == 0.0
    assert s1["conf"] == 0.93
    assert s1["first_word"] == "t1:0"
    assert s1["last_word"] == "t1:3"

    assert s2["pause_before_s"] == 0.4
    assert s2["conf"] is None
    assert s2["first_word"] == "t1:4"
    assert s2["last_word"] == "t1:7"

    # Windows never start mid-sentence: every sentence begins at index 0 or right after a terminal.
    word_index = {w.id: idx for idx, w in enumerate(cut_words.words)}
    for item in items:
        first_idx = word_index[item["first_word"]]
        if first_idx > 0:
            prev_text = cut_words.words[first_idx - 1].text
            assert prev_text.endswith((".", "!", "?"))

    # Every listed window is within MIN_S..MAX_S and every `ends` id is a valid sentence end >= i.
    by_id = {item["id"]: (idx, item) for idx, item in enumerate(items)}
    total_windows = 0
    for i, item in enumerate(items):
        expected_ends = [
            items[j]["id"]
            for j in range(i, len(items))
            if shorts.MIN_S <= round(items[j]["end_s"] - item["start_s"], 6) <= shorts.MAX_S
        ]
        assert item["ends"] == expected_ends
        for end_id in item["ends"]:
            j, end_item = by_id[end_id]
            assert j >= i
            duration = round(end_item["end_s"] - item["start_s"], 6)
            assert shorts.MIN_S <= duration <= shorts.MAX_S
            total_windows += 1
    assert total_windows > 0


def test_closing_quotes_and_brackets_end_sentences() -> None:
    specs = [
        (["She", "said", 'done."'], 0.0, 3.0, None),
        (["Wait", "(really?)"], 3.2, 6.0, None),
        (["He", "yelled", "stop!'"], 6.1, 9.0, None),
        (["Final", "note", "yes.\u201d"], 9.2, 12.0, None),
        (["Trailing", "words"], 12.5, 15.0, None),
    ]
    cut_words = CutWords(
        time_base="output",
        words_sha256={"t1": "0" * 64},
        words=tuple(CutWord(**w) for w in _make_words(specs)),
    )

    items = shorts.sentences(cut_words)
    assert [item["text"] for item in items] == [
        'She said done."',
        "Wait (really?)",
        "He yelled stop!'",
        "Final note yes.\u201d",
        "Trailing words",
    ]
    assert items[0]["last_word"] == "t1:2"
    assert items[1]["first_word"] == "t1:3"
    assert items[1]["last_word"] == "t1:4"
    assert items[2]["first_word"] == "t1:5"


def test_negative_pause_clamped_to_zero() -> None:
    cut_words = CutWords(
        time_base="output",
        words_sha256={"t1": "0" * 64},
        words=(
            CutWord("t1:0", "seg1", "One.", 0.0, 5.0, 0.9),
            CutWord("t1:1", "seg1", "Two.", 4.8, 35.0, 0.9),
        ),
    )
    items = shorts.sentences(cut_words)
    assert items[0]["pause_before_s"] == 0.0
    assert items[1]["pause_before_s"] == 0.0
    assert items[1]["ends"] == ["s2"]


def test_cli_json_and_text_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _write_project(tmp_path / "proj", words=_make_words(_long_sentence_specs()))
    cut_sha = hashlib.sha256((root / "cut/cut-words.json").read_bytes()).hexdigest()

    assert cli.main(["shorts", str(root), "--count", "4", "--json"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    summary = json.loads(captured.out)
    proposals_path = root.resolve() / shorts.PROPOSALS
    assert summary["proposals"] == str(proposals_path)
    assert summary["count"] == 4
    assert summary["sentences"] == 8
    assert summary["windows"] > 0
    assert "--make" in summary["next"] and "\n" not in summary["next"]

    document = json.loads(proposals_path.read_text(encoding="utf-8"))
    assert document["schema"] == shorts.SCHEMA
    assert document["parent"] == {
        "name": "story",
        "shape": "horizontal",
        "cut_words_sha256": cut_sha,
    }
    assert document["count"] == 4
    assert document["limits"] == {"min_s": shorts.MIN_S, "max_s": shorts.MAX_S}
    assert document["moments"] == []
    assert "4 moments" in document["instructions"]
    assert "--make" in document["instructions"]
    assert len(document["sentences"]) == 8
    assert sum(len(s["ends"]) for s in document["sentences"]) == summary["windows"]

    # Text output mode on a second project.
    root2 = _write_project(
        tmp_path / "proj2", words=_make_words(_long_sentence_specs()), shape=None,
    )
    assert cli.main(["shorts", str(root2)]) == 0
    text_out = capsys.readouterr()
    assert text_out.err == ""
    assert str(root2.resolve() / shorts.PROPOSALS) in text_out.out
    assert "sentences: 8" in text_out.out
    assert "windows:" in text_out.out
    assert "--make" in text_out.out
    doc2 = json.loads((root2 / shorts.PROPOSALS).read_text(encoding="utf-8"))
    assert doc2["parent"]["shape"] == "vertical"


def test_refusals_cut_needed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert cli.main(["shorts", str(empty_dir), "--json"]) == 2
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "cut_needed"
    assert err["suggested_action"]

    no_cut = _write_project(tmp_path / "no_cut", words=[], write_cut=False)
    assert cli.main(["shorts", str(no_cut), "--json"]) == 2
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "cut_needed"

    assert cli.main(["shorts", str(no_cut)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err and "fix:" in captured.err


def test_refusal_stale_cut(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _write_project(tmp_path / "stale", words=_make_words(_long_sentence_specs()))
    (root / "ingest/t1/words.json").write_text('{"changed": true}', encoding="utf-8")

    assert cli.main(["shorts", str(root), "--json"]) == 2
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "stale_cut"
    assert not (root / "shorts").exists()

    (root / "ingest/t1/words.json").unlink()
    with pytest.raises(YapError) as exc_info:
        shorts.propose(root)
    assert exc_info.value.code == "stale_cut"


@pytest.mark.parametrize("bad_count", [0, 11])
def test_refusal_count_out_of_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_count: int,
) -> None:
    root = _write_project(
        tmp_path / f"count_{bad_count}", words=_make_words(_long_sentence_specs()),
    )
    assert cli.main(["shorts", str(root), "--count", str(bad_count), "--json"]) == 2
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "invalid_parameter"
    assert not (root / shorts.PROPOSALS).exists()


def test_refusal_bool_count(tmp_path: Path) -> None:
    root = _write_project(tmp_path / "bool_count", words=_make_words(_long_sentence_specs()))
    with pytest.raises(ValidationError):
        shorts.propose(root, count=True)


def test_refusal_no_short_moments_for_20s_video(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    short_specs = [
        (["Short", "opener", "here."], 0.0, 6.0, None),
        (["Middle", "line", "here."], 6.2, 13.0, None),
        (["Ending", "at", "twenty."], 13.2, 20.0, None),
    ]
    root = _write_project(tmp_path / "short_video", words=_make_words(short_specs))

    assert cli.main(["shorts", str(root), "--json"]) == 2
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "no_short_moments"
    assert not (root / shorts.PROPOSALS).exists()


def test_existing_proposals_refusal_and_force_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    root = _write_project(tmp_path / "existing", words=_make_words(_long_sentence_specs()))
    assert cli.main(["shorts", str(root), "--count", "2", "--json"]) == 0
    capsys.readouterr()

    target = root / shorts.PROPOSALS
    before = target.read_bytes()

    # Without --force: exit 3, code shorts_proposals_exist, file unchanged.
    assert cli.main(["shorts", str(root), "--count", "5", "--json"]) == 3
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "shorts_proposals_exist"
    assert "--force" in err["suggested_action"]
    assert "--make" in err["suggested_action"]
    assert target.read_bytes() == before

    # Text mode also exits 3 with error/fix lines.
    assert cli.main(["shorts", str(root)]) == 3
    captured = capsys.readouterr()
    assert "error:" in captured.err and "fix:" in captured.err

    # Direct API raises OutputPathError with expected code.
    with pytest.raises(OutputPathError) as exc_info:
        shorts.propose(root)
    assert exc_info.value.code == "shorts_proposals_exist"

    # With --force: exit 0 and overwrites with new count.
    assert cli.main(["shorts", str(root), "--count", "5", "--force", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["count"] == 5
    updated = json.loads(target.read_text(encoding="utf-8"))
    assert updated["count"] == 5


def test_monkeypatch_min_max_changes_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    short_specs = [
        (["One", "two", "three."], 0.0, 5.0, None),
        (["Four", "five", "six."], 5.2, 11.0, None),
        (["Seven", "eight", "nine."], 11.2, 17.0, None),
        (["Ten", "eleven", "twelve."], 17.2, 20.0, None),
    ]
    root = _write_project(tmp_path / "patched", words=_make_words(short_specs))

    # Default 30..60 s has no windows.
    with pytest.raises(YapError) as exc_info:
        shorts.propose(root)
    assert exc_info.value.code == "no_short_moments"

    # Monkeypatch MIN_S/MAX_S to 6..12 s and verify windows change accordingly.
    monkeypatch.setattr(shorts, "MIN_S", 6.0)
    monkeypatch.setattr(shorts, "MAX_S", 12.0)

    result = shorts.propose(root)
    doc = json.loads(Path(result["proposals"]).read_text(encoding="utf-8"))
    assert doc["limits"] == {"min_s": 6.0, "max_s": 12.0}
    by_id = {s["id"]: s for s in doc["sentences"]}
    # s1 (0..5) -> s2 (end 11, dur 11) fits; s3 (end 17, dur 17) does not.
    assert by_id["s1"]["ends"] == ["s2"]
    # s2 (5.2..11) -> s3 (end 17, dur 11.8) fits; s4 (end 20, dur 14.8) does not.
    assert by_id["s2"]["ends"] == ["s3"]
    # s3 (11.2..17) -> s4 (end 20, dur 8.8) fits.
    assert by_id["s3"]["ends"] == ["s4"]
    # s4 (17.2..20, dur 2.8) -> none.
    assert by_id["s4"]["ends"] == []
    assert result["windows"] == 3


def _build_full_parent(
    root: Path,
    *,
    name: str = "story",
    shape: str = "horizontal",
    takes: list[tuple[str, str, float]] | None = None,
    cut_words: list[dict[str, Any]] | None = None,
    source_words: dict[str, list[dict[str, Any]]] | None = None,
    segments: list[dict[str, Any]] | None = None,
    project_extra: dict[str, Any] | None = None,
    style_doc: dict[str, Any] | None = None,
    style_name: str = "My Brand Style.json",
    include_manifest: bool = True,
    manifest_extra: dict[str, Any] | None = None,
    include_previous: bool = False,
    removals: list[dict[str, Any]] | None = None,
    end_hold_s: float | None = 0.5,
) -> Path:
    """Build a complete pure-data parent project with StageRun ingest and cut receipts."""
    root.mkdir(parents=True, exist_ok=True)
    if takes is None:
        takes = [("t1", "takes/t1.bin", 0.5)]
    if cut_words is None:
        cut_words = _make_words(_long_sentence_specs())

    take_entries: list[dict[str, Any]] = []
    take_paths: dict[str, Path] = {}
    for take_id, rel_path, crop_x in takes:
        media_file = root / rel_path
        media_file.parent.mkdir(parents=True, exist_ok=True)
        media_file.write_bytes(f"fake-media-{take_id}".encode())
        take_paths[take_id] = media_file
        take_entries.append({"id": take_id, "path": rel_path, "crop_x": crop_x})

    style_rel: str | None = None
    if style_doc is not None:
        style_rel = f"styles/{style_name}"
        style_file = root / style_rel
        style_file.parent.mkdir(parents=True, exist_ok=True)
        style_file.write_text(json.dumps(style_doc, indent=2) + "\n", encoding="utf-8")

    project_doc: dict[str, Any] = {
        "schema": "yap-studio/project@1",
        "name": name,
        "shape": shape,
        "takes": take_entries,
        **({"style": style_rel} if style_rel is not None else {}),
        **(project_extra or {}),
    }
    (root / "project.json").write_text(json.dumps(project_doc, indent=2) + "\n", encoding="utf-8")

    if source_words is None:
        source_words = {}
        for take_id, _, _ in takes:
            source_words[take_id] = [
                {
                    "id": w["id"],
                    "text": w["text"],
                    "start": w["start"],
                    "end": w["end"],
                    "conf": w["conf"],
                }
                for w in cut_words
                if w["id"].split(":", 1)[0] == take_id
            ]

    inputs = ingest_inputs(ProjectContext(root))
    words_hashes: dict[str, str] = {}
    with StageRun(root, "ingest") as stage_run:
        for key, digest in inputs.items():
            stage_run.record_inputs(key, digest)
        manifest_takes: list[dict[str, Any]] = []
        for take_id, rel_path, _ in takes:
            transcript_doc = {
                "take": take_id,
                "text": " ".join(w["text"] for w in source_words[take_id]),
            }
            staged_transcript = root / f".staged-{take_id}-transcript.json"
            staged_transcript.write_text(json.dumps(transcript_doc) + "\n", encoding="utf-8")
            transcript_sha = hashlib.sha256(staged_transcript.read_bytes()).hexdigest()
            stage_run.replace_output(root / f"ingest/{take_id}/transcript.json", staged_transcript)

            words_doc = {
                "schema": "yap-studio/words@1",
                "take": take_id,
                "take_sha256": inputs[f"take:{take_id}"],
                "time_base": "source",
                "audio_offset_s": 0.0,
                "engine": "none",
                "model": None,
                "transcript_sha256": transcript_sha,
                "words": source_words[take_id],
            }
            staged_words = root / f".staged-{take_id}-words.json"
            staged_words.write_text(json.dumps(words_doc, indent=2) + "\n", encoding="utf-8")
            words_hashes[take_id] = hashlib.sha256(staged_words.read_bytes()).hexdigest()
            stage_run.replace_output(root / f"ingest/{take_id}/words.json", staged_words)

            if include_previous:
                staged_prev = root / f".staged-{take_id}-prev.json"
                staged_prev.write_text('{"old": true}\n', encoding="utf-8")
                stage_run.replace_output(
                    root / f"ingest/{take_id}/previous/{'a' * 64}.json", staged_prev
                )

            manifest_takes.append({
                "id": take_id,
                "path": rel_path,
                "copy": f"ingest/takes/{take_id}.bin",
                "sha256": inputs[f"take:{take_id}"],
                "words_sha256": words_hashes[take_id],
                "requested_audio_stream": None,
                "audio_stream": 0,
                "speech_check": {"windows": [], "words_added": 0, "untranscribed": []},
                "warnings": [f"note for {take_id}"],
            })
            # Write the recorded copy only when testing parent copy resolution explicitly.
            manifest_takes[-1].pop("copy")

        if include_manifest:
            manifest_doc: dict[str, Any] = {
                "schema": "yap-studio/ingest@1",
                "engine": "none",
                "model": None,
                "requested_asr": {"engine": "none", "model": None},
                "language": project_doc.get("language", "en"),
                "takes": manifest_takes,
                "warnings": [f"{t['id']}: note for {t['id']}" for t in manifest_takes],
                "orphans": [{"id": "old-seg"}],
                "next": "yap-studio edit rebase DIR",
                **(manifest_extra or {}),
            }
            staged_manifest = root / ".staged-ingest.json"
            staged_manifest.write_text(json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8")
            stage_run.replace_output(root / "ingest/ingest.json", staged_manifest)
        stage_run.finish()

    if segments is None:
        segments = [
            {
                "id": "seg1",
                "take": takes[0][0],
                "from": {"time": 0.0},
                "to": {"time": 80.0},
            }
        ]
    edit_doc: dict[str, Any] = {
        "schema": "yap-studio/edit@1",
        "words_sha256": words_hashes,
        "segments": segments,
        **({"end_hold_s": end_hold_s} if end_hold_s is not None else {}),
    }
    (root / "edit.json").write_text(json.dumps(edit_doc, indent=2) + "\n", encoding="utf-8")

    if removals is not None:
        (root / "removals.json").write_text(
            json.dumps({"schema": "yap-studio/removals@1", "removals": removals}, indent=2) + "\n",
            encoding="utf-8",
        )

    cut_doc = {
        "schema": "yap-studio/cut-words@1",
        "time_base": "output",
        "words_sha256": words_hashes,
        "words": cut_words,
    }
    cut_input_hashes = cut_inputs(ProjectContext(root))
    with StageRun(root, "cut") as stage_run:
        for key, digest in cut_input_hashes.items():
            stage_run.record_inputs(key, digest)
        staged_cut_words = root / ".staged-cut-words.json"
        staged_cut_words.write_text(json.dumps(cut_doc, indent=2) + "\n", encoding="utf-8")
        stage_run.replace_output(root / "cut/cut-words.json", staged_cut_words)
        stage_run.finish()
    return root


def _set_moments(root: Path, moments: Any) -> Path:
    proposals_path = root / shorts.PROPOSALS
    doc = json.loads(proposals_path.read_text(encoding="utf-8"))
    doc["moments"] = moments
    proposals_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return proposals_path


def _valid_moment(
    *,
    mid: str = "opening-hook",
    from_id: str = "s1",
    to_id: str = "s4",
    hook: str = "First line opens here",
    reason: str = "Clear opening hook with payoff.",
    accepted: bool = True,
) -> dict[str, Any]:
    return {
        "id": mid,
        "from": from_id,
        "to": to_id,
        "hook": hook,
        "reason": reason,
        "accepted": accepted,
    }


def test_make_refusal_proposals_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    root = _build_full_parent(tmp_path / "missing_proposals")
    assert cli.main(["shorts", str(root), "--make", "--json"]) == 2
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "shorts_proposals_missing"
    assert err["suggested_action"]
    assert not (root / "shorts").exists()


def test_make_refusal_parent_changed(tmp_path: Path) -> None:
    root = _build_full_parent(tmp_path / "changed_cut")
    shorts.propose(root)
    _set_moments(root, [_valid_moment()])

    # Mutate cut-words.json so sha differs from proposals.parent.cut_words_sha256.
    cut_path = root / "cut/cut-words.json"
    cut_path.write_text(cut_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(YapError) as exc_info:
        shorts.make(root)
    assert exc_info.value.code == "shorts_parent_changed"
    assert "--force" in (exc_info.value.suggested_action or "")

    # Re-propose fresh, then mutate ingest words so cut-words take hash mismatches ingest.
    shorts.propose(root, force=True)
    _set_moments(root, [_valid_moment()])
    (root / "ingest/t1/words.json").write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(YapError) as exc_info2:
        shorts.make(root)
    assert exc_info2.value.code == "shorts_parent_changed"
    assert "--force" in (exc_info2.value.suggested_action or "")


def test_make_refuses_stale_cut_after_edit_change(tmp_path: Path) -> None:
    root = _build_full_parent(tmp_path / "stale_edit")
    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="opening-hook")])

    edit_path = root / "edit.json"
    edit_doc = json.loads(edit_path.read_text(encoding="utf-8"))
    edit_doc["segments"][0]["to"] = {"time": 75.0}
    edit_path.write_text(json.dumps(edit_doc, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(YapError) as exc_info:
        shorts.make(root)
    assert exc_info.value.code == "shorts_parent_changed"
    assert "edit.json" in exc_info.value.message
    assert "yap-studio cut" in (exc_info.value.suggested_action or "")
    assert "--force" in (exc_info.value.suggested_action or "")
    assert not (root / "shorts/opening-hook").exists()


@pytest.mark.parametrize(
    "moments",
    [
        [],
        [_valid_moment(accepted=False)],
    ],
)
def test_make_refusal_no_accepted_moments(tmp_path: Path, moments: list[dict[str, Any]]) -> None:
    root = _build_full_parent(tmp_path / "no_accepted")
    shorts.propose(root)
    _set_moments(root, moments)
    with pytest.raises(YapError) as exc_info:
        shorts.make(root)
    assert exc_info.value.code == "shorts_no_moments"
    assert exc_info.value.suggested_action


@pytest.mark.parametrize(
    "case,moments,expected_id",
    [
        ("not_list", {"bad": True}, None),
        ("item_not_dict", ["bad"], None),
        ("bad_id_upper", [_valid_moment(mid="BadId")], "BadId"),
        ("bad_id_underscore", [_valid_moment(mid="bad_id")], "bad_id"),
        ("bad_id_long", [_valid_moment(mid="a" * 41)], "a" * 41),
        ("bad_id_dash_start", [_valid_moment(mid="-leading")], "-leading"),
        ("bad_id_traversal", [_valid_moment(mid="../escape")], "../escape"),
        (
            "duplicate_id",
            [
                _valid_moment(mid="dup", from_id="s1", to_id="s4"),
                _valid_moment(
                    mid="dup", from_id="s5", to_id="s8", hook="Fifth line builds tension",
                ),
            ],
            "dup",
        ),
        ("accepted_not_bool", [{**_valid_moment(mid="bool-bad"), "accepted": "yes"}], "bool-bad"),
        ("unknown_from", [_valid_moment(mid="unk-from", from_id="s99", to_id="s4")], "unk-from"),
        ("unknown_to", [_valid_moment(mid="unk-to", from_id="s1", to_id="s99")], "unk-to"),
        ("to_before_from", [_valid_moment(mid="rev", from_id="s4", to_id="s1")], "rev"),
        ("too_short", [_valid_moment(mid="short-one", from_id="s1", to_id="s2")], "short-one"),
        ("too_long", [_valid_moment(mid="long-one", from_id="s1", to_id="s8")], "long-one"),
        ("empty_reason", [_valid_moment(mid="no-reason", reason="   ")], "no-reason"),
        (
            "hook_not_spoken",
            [_valid_moment(mid="invented", hook="Totally invented headline")],
            "invented",
        ),
        (
            "hook_non_contiguous",
            [_valid_moment(mid="non-contig", hook="First line keeps going")],
            "non-contig",
        ),
        ("hook_empty_norm", [_valid_moment(mid="punct-hook", hook="!!!")], "punct-hook"),
        (
            "accepted_overlap",
            [
                _valid_moment(mid="clip-a", from_id="s1", to_id="s4"),
                _valid_moment(
                    mid="clip-b", from_id="s4", to_id="s7", hook="Fourth line crosses thirty"
                ),
            ],
            "clip-b",
        ),
    ],
)
def test_make_refusal_bad_moment(
    tmp_path: Path, case: str, moments: Any, expected_id: str | None,
) -> None:
    root = _build_full_parent(tmp_path / f"bad_{case}")
    shorts.propose(root)
    _set_moments(root, moments)
    with pytest.raises(YapError) as exc_info:
        shorts.make(root)
    assert exc_info.value.code == "shorts_bad_moment"
    assert exc_info.value.suggested_action
    if expected_id is not None:
        assert expected_id in exc_info.value.message
    # Nothing created on validation failure.
    assert [p.name for p in (root / "shorts").iterdir()] == ["proposals.json"]


def test_make_hook_fit_error_propagates_and_validates_all_before_creating(tmp_path: Path) -> None:
    root = _build_full_parent(tmp_path / "hook_fit")
    shorts.propose(root)
    too_long_spoken = (
        "First line opens here second line keeps going third line asks why "
        "fourth line crosses thirty"
    )
    _set_moments(
        root,
        [
            _valid_moment(
                mid="good-first", from_id="s5", to_id="s8", hook="Fifth line builds tension",
            ),
            _valid_moment(mid="bad-second", from_id="s1", to_id="s4", hook=too_long_spoken),
        ],
    )
    with pytest.raises(ValidationError, match="shorter text|two balanced lines"):
        shorts.make(root)
    # First child must NOT have been created because validation runs for every moment first.
    assert not (root / "shorts/good-first").exists()
    assert not (root / "shorts/bad-second").exists()


def test_make_unaccepted_overlap_is_allowed(tmp_path: Path) -> None:
    root = _build_full_parent(tmp_path / "unaccepted_overlap", shape="vertical")
    shorts.propose(root)
    _set_moments(
        root,
        [
            _valid_moment(mid="kept", from_id="s1", to_id="s4", accepted=True),
            _valid_moment(
                mid="skipped",
                from_id="s2",
                to_id="s5",
                hook="Second line keeps going",
                accepted=False,
            ),
        ],
    )
    result = shorts.make(root)
    assert [child["id"] for child in result["children"]] == ["kept"]
    child = root / "shorts/kept"
    assert (child / "project.json").is_file()
    assert load_project(child / "project.json").style == "styles/clean_minimal.json"
    assert not (root / "shorts/skipped").exists()


def test_make_recomputes_window_and_handles_missing_manifest_or_untranscribed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Parent without ingest/ingest.json -> speech_covered True, bogus start_s/end_s ignored.
    root_no_manifest = _build_full_parent(
        tmp_path / "no_manifest", shape="horizontal", include_manifest=False,
    )
    shorts.propose(root_no_manifest)
    _set_moments(
        root_no_manifest,
        [{
            **_valid_moment(mid="recomputed", from_id="s1", to_id="s4"),
            "start_s": 999.0,
            "end_s": 1000.0,
        }],
    )
    assert cli.main(["shorts", str(root_no_manifest), "--make"]) == 0
    text_out = capsys.readouterr().out
    assert "created:" in text_out
    assert "0.120s-37.020s" in text_out
    assert f"warning (recomputed): {shorts.UNMEASURED_FACES_WARNING}" in text_out
    assert "next: yap-studio run " in text_out
    child_no_manifest = root_no_manifest / "shorts/recomputed"
    assert not (child_no_manifest / "ingest/ingest.json").exists()
    rec_no_manifest = read_receipt(child_no_manifest / "ingest")
    assert rec_no_manifest is not None
    assert {a["id"]: a["pass"] for a in rec_no_manifest["asserts"]}["speech_covered"] is True

    # 2. Parent with untranscribed speech in manifest AND recorded copy -> speech_covered False,
    #    child take path resolves to parent's verified copy, child manifest omits copy field.
    root_copy = _build_full_parent(tmp_path / "with_copy", shape="vertical", include_manifest=True)
    copied_take = root_copy / "ingest/takes/t1.bin"
    copied_take.parent.mkdir(parents=True, exist_ok=True)
    copied_take.write_bytes((root_copy / "takes/t1.bin").read_bytes())
    manifest_path = root_copy / "ingest/ingest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["takes"][0]["copy"] = "ingest/takes/t1.bin"
    manifest["takes"][0]["speech_check"]["untranscribed"] = [
        {"start": 1.0, "end": 2.5, "seconds": 1.5}
    ]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    shorts.propose(root_copy)
    _set_moments(root_copy, [_valid_moment(mid="from-copy", from_id="s1", to_id="s4")])
    res = shorts.make(root_copy)
    child_copy = Path(res["children"][0]["dir"])
    assert load_project(child_copy / "project.json").takes[0].path == str(copied_take.resolve())
    assert not (child_copy / "ingest/takes").exists()
    child_manifest = json.loads((child_copy / "ingest/ingest.json").read_text(encoding="utf-8"))
    assert "copy" not in child_manifest["takes"][0]
    assert child_manifest["takes"][0]["path"] == str(copied_take.resolve())
    rec_copy = read_receipt(child_copy / "ingest")
    assert rec_copy is not None
    assert {a["id"]: a["pass"] for a in rec_copy["asserts"]}["speech_covered"] is False
    assert rec_copy["untranscribed"] == [{"take": "t1", "start": 1.0, "end": 2.5, "seconds": 1.5}]
    ingest_spec = next(spec for spec in STAGES if spec.name == "ingest")
    assert _stage_state(ProjectContext(child_copy), ingest_spec, {})["state"] == "done"


def test_make_inheritance_taste_brand_media_and_ingest_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    taste_rule_id = add_proposals({
        "scope": "captions",
        "condition": None,
        "sentence": "Use custom caption text color.",
        "machine": {"kind": "style_field", "field": "captions.text_color", "value": "#123456"},
        "sources": [{
            "type": "comment", "media_sha256": "a" * 64, "comment_id": "c1", "label": "fix",
            "start_frame": 0, "end_frame": 2, "quote": "Use blue text.",
        }],
        "context": "Preference test.",
    })[0].id
    approve(taste_rule_id)

    brand_style = {
        "schema_version": 1,
        "name": "Brand Look",
        "brand": {
            "captions_font": "Gelasio",
            "titles_font": "Gelasio",
            "cards_font": "Inter",
            "accent_color": "#D8FF2F",
            "logo": "logo.png",
        },
        "hook": {"style": "quiet_serif", "answered": False},
        "captions": {"size_px": 70},
    }
    long_parent_name = "a" * 72
    parent_extra = {
        "platform": "youtube",
        "creator": "creator-profile.json",
        "music": {"mode": "file", "file": "audio/bed.mp3", "loop": True},
        "grade": {
            "look": "eyedropper",
            "sample": {"time_s": 1.0, "x": 0.5, "y": 0.5},
            "strength": 0.6,
        },
        "rules": {"max_pause_s": 0.25, "zoom_max_per_video": 4},
        "word_fixes": {"yap": "Yap"},
        "word_text_fixes": {"t1:0": "First!"},
        "audio": {"mode": "preserve", "match_takes": False},
        "asr": {"engine": "none", "model": None},
        "language": "en",
        "caption_backing": {"caption:t1:0-t1:1": "box"},
        "video_type": "talking_head",
        "broll_sources": ["folder"],
    }
    root = _build_full_parent(
        tmp_path / "parent",
        name=long_parent_name,
        shape="horizontal",
        project_extra=parent_extra,
        style_doc=brand_style,
        style_name="My Brand Style.json",
        include_manifest=True,
        include_previous=True,
    )
    monkeypatch.setattr(
        shorts,
        "resolve_grade",
        lambda style_data, project_grade, *, cut=None: GradeSpec(
            "eyedropper", 0.6, "project", "#1E6BD6",
        ),
    )

    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="short-clip", from_id="s1", to_id="s4")])
    result = shorts.make(root)

    assert len(result["children"]) == 1
    entry = result["children"][0]
    assert entry["id"] == "short-clip"
    assert entry["state"] == "created"
    assert entry["warnings"] == [shorts.UNMEASURED_FACES_WARNING]
    assert entry["crop_x"] == {"t1": 0.5}

    child = Path(entry["dir"])
    assert child == (root / "shorts/short-clip").resolve()
    assert result["next"] == [f"yap-studio run {child}"]

    # Verify child project.json inheritance.
    raw_child_proj = json.loads((child / "project.json").read_text(encoding="utf-8"))
    child_proj = load_project(child / "project.json")
    assert child_proj.name == f"{long_parent_name}-short-clip"[:80]
    assert len(child_proj.name) == 80
    assert raw_child_proj["shape"] == "vertical"
    assert child_proj.shape == "vertical"
    assert child_proj.platform == "none"
    assert child_proj.rules["max_pause_s"] == 0.25
    assert child_proj.rules["zoom_max_per_video"] == 4
    assert child_proj.word_fixes == {"yap": "Yap"}
    assert child_proj.word_text_fixes == {"t1:0": "First!"}
    assert child_proj.audio == {"mode": "preserve", "match_takes": False}
    assert child_proj.asr == {"engine": "none", "model": None}
    assert child_proj.language == "en"
    assert child_proj.caption_backing == {"caption:t1:0-t1:1": "box"}
    assert child_proj.video_type == "talking_head"
    assert child_proj.broll_sources == ("folder",)
    assert child_proj.creator == str((root / "creator-profile.json").resolve())
    assert child_proj.music["file"] == str((root / "audio/bed.mp3").resolve())
    assert child_proj.grade == {"look": "eyedropper", "color": "#1E6BD6", "strength": 0.6}
    assert child_proj.style == "styles/my-brand-style.json"

    # Style carries brand, sets text_hook answered, and applies approved taste.
    child_style_raw = json.loads((child / child_proj.style).read_text(encoding="utf-8"))
    assert child_style_raw["brand"] == brand_style["brand"]
    assert child_style_raw["hook"]["style"] == "text_hook"
    assert child_style_raw["hook"]["answered"] is True
    child_ctx = ProjectContext(child)
    assert child_ctx.render_style().data["brand"] == brand_style["brand"]
    applied_ids = {item["id"] for item in child_ctx.taste_application().applied}
    assert taste_rule_id in applied_ids

    # Media is referenced by absolute parent path, never copied.
    assert len(child_proj.takes) == 1
    assert child_proj.takes[0].id == "t1"
    assert child_proj.takes[0].path == str((root / "takes/t1.bin").resolve())
    for item in child.rglob("*"):
        if item.is_file():
            assert item.stat().st_size <= 1024 * 1024
            assert item.suffix.lower() not in {".mov", ".mp4"}

    # Ingest bytes match parent, previous/ excluded, manifest rewritten, stage state == done.
    assert (child / "ingest/t1/words.json").read_bytes() == (
        root / "ingest/t1/words.json"
    ).read_bytes()
    assert (child / "ingest/t1/transcript.json").read_bytes() == (
        root / "ingest/t1/transcript.json"
    ).read_bytes()
    assert not (child / "ingest/t1/previous").exists()
    child_manifest = json.loads((child / "ingest/ingest.json").read_text(encoding="utf-8"))
    assert child_manifest["orphans"] == []
    assert "next" not in child_manifest
    assert [t["id"] for t in child_manifest["takes"]] == ["t1"]
    assert child_manifest["takes"][0]["path"] == str((root / "takes/t1.bin").resolve())
    assert "copy" not in child_manifest["takes"][0]
    ingest_receipt = read_receipt(child / "ingest")
    assert ingest_receipt is not None and ingest_receipt["status"] == "verified"
    assert {a["id"]: a["pass"] for a in ingest_receipt["asserts"]} == {
        "take_hashes": True,
        "source_clock": True,
        "speech_covered": True,
    }
    ingest_spec = next(spec for spec in STAGES if spec.name == "ingest")
    assert _stage_state(ProjectContext(child), ingest_spec, {})["state"] == "done"

    # plans/text-hook.json and short.json contracts.
    hook_plan = parse_document(
        "text-hook", json.loads((child / "plans/text-hook.json").read_text(encoding="utf-8"))
    )
    assert hook_plan.chosen == "First line opens here"
    assert hook_plan.ideas == ()
    short_meta = json.loads((child / "short.json").read_text(encoding="utf-8"))
    assert short_meta["schema"] == shorts.SHORT_SCHEMA
    assert short_meta["parent"] == "../.."
    assert short_meta["parent_name"] == long_parent_name
    assert short_meta["moment"]["id"] == "short-clip"
    assert short_meta["parent_cut_words_sha256"] == hashlib.sha256(
        (root / "cut/cut-words.json").read_bytes()
    ).hexdigest()


def test_make_segments_anchors_and_removals_filtering(tmp_path: Path) -> None:
    # Build a 3-segment, 2-take parent (+ an unused take t3).
    # seg1 (t1): s1 (0..10), s2 (10.5..20.5)
    # seg2 (t2): s3 (21..31), s4 (31.5..41.5)
    # seg3 (t1): s5 (42..52), s6 (52.5..62.5)
    def _cw(wid: str, seg: str, text: str, s: float, e: float) -> dict[str, Any]:
        return {"id": wid, "segment": seg, "text": text, "start": s, "end": e, "conf": 0.9}

    seg1_words = [
        _cw("t1:0", "seg1", "Intro", 0.0, 4.0),
        _cw("t1:1", "seg1", "sentence.", 5.0, 10.0),
        _cw("t1:2", "seg1", "Start", 10.5, 15.0),
        _cw("t1:3", "seg1", "here.", 15.5, 20.5),
    ]
    seg2_words = [
        _cw("t2:0", "seg2", "Middle", 21.0, 26.0),
        _cw("t2:1", "seg2", "part.", 26.5, 31.0),
        _cw("t2:2", "seg2", "More", 31.5, 36.0),
        _cw("t2:3", "seg2", "middle.", 36.5, 41.5),
    ]
    seg3_words = [
        _cw("t1:4", "seg3", "Finish", 42.0, 47.0),
        _cw("t1:5", "seg3", "strong.", 47.5, 52.0),
        _cw("t1:6", "seg3", "Outro", 52.5, 57.0),
        _cw("t1:7", "seg3", "words.", 57.5, 62.5),
    ]
    cut_words = [*seg1_words, *seg2_words, *seg3_words]
    source_words = {
        "t1": [
            {k: w[k] for k in ("id", "text", "start", "end", "conf")}
            for w in [*seg1_words, *seg3_words]
        ],
        "t2": [
            {
                "id": w["id"],
                "text": w["text"],
                "start": w["start"] - 20.0,
                "end": w["end"] - 20.0,
                "conf": 0.9,
            }
            for w in seg2_words
        ],
        "t3": [
            {"id": "t3:0", "text": "Unused.", "start": 0.0, "end": 1.0, "conf": 0.9},
        ],
    }
    parent_segments = [
        {
            "id": "seg1",
            "take": "t1",
            "from": {"time": 0.0},
            "to": {"word": "t1:3", "offset_s": 0.05},
        },
        {"id": "seg2", "take": "t2", "from": {"time": 0.5}, "to": {"time": 22.0}},
        {
            "id": "seg3",
            "take": "t1",
            "from": {"word": "t1:4", "offset_s": -0.05},
            "to": {"time": 63.0},
        },
    ]
    removals = [
        # Inside seg1 child range (t1:2..t1:3 -> source 10.5..20.5), applied -> KEEP
        {
            "id": "r1", "take": "t1", "start": 15.0, "end": 15.4,
            "kind": "filler", "status": "applied",
        },
        # Inside seg1 child range, proposed -> DROP
        {
            "id": "r2", "take": "t1", "start": 15.1, "end": 15.3,
            "kind": "filler", "status": "proposed",
        },
        # Outside seg1 child range (before t1:2 at 10.5) -> DROP
        {
            "id": "r3", "take": "t1", "start": 4.1, "end": 4.8,
            "kind": "silence", "status": "applied",
        },
        # Inside seg2 child range (t2:0..t2:3 -> source 1.0..21.5), applied -> KEEP
        {
            "id": "r4", "take": "t2", "start": 6.0, "end": 6.4,
            "kind": "stutter", "status": "applied",
        },
        # Unused take t3 -> DROP
        {
            "id": "r5", "take": "t3", "start": 0.2, "end": 0.5,
            "kind": "filler", "status": "applied",
        },
    ]
    root = _build_full_parent(
        tmp_path / "multi",
        shape="vertical",
        takes=[
            ("t1", "takes/t1.bin", 0.25),
            ("t2", "takes/t2.bin", 0.75),
            ("t3", "takes/t3.bin", 0.5),
        ],
        cut_words=cut_words,
        source_words=source_words,
        segments=parent_segments,
        removals=removals,
        end_hold_s=0.4,
    )
    shorts.propose(root)
    # Moment spans s2..s5: trims seg1 start & seg3 end, keeps parent anchors on other edges.
    _set_moments(
        root,
        [_valid_moment(mid="middle-arc", from_id="s2", to_id="s5", hook="Middle part more middle")],
    )
    result = shorts.make(root)
    child = Path(result["children"][0]["dir"])
    # Vertical parent keeps parent crop_x per used take (t1 and t2 only, not t3).
    assert result["children"][0]["crop_x"] == {"t1": 0.25, "t2": 0.75}
    assert result["children"][0]["warnings"] == []

    child_edit = json.loads((child / "edit.json").read_text(encoding="utf-8"))
    assert "end_hold_s" not in child_edit
    assert set(child_edit["words_sha256"]) == {"t1", "t2"}
    assert child_edit["segments"] == [
        {
            "id": "seg1",
            "take": "t1",
            "from": {"word": "t1:2"},
            "to": {"word": "t1:3", "offset_s": 0.05},
        },
        {"id": "seg2", "take": "t2", "from": {"time": 0.5}, "to": {"time": 22.0}},
        {
            "id": "seg3",
            "take": "t1",
            "from": {"word": "t1:4", "offset_s": -0.05},
            "to": {"word": "t1:5"},
        },
    ]

    child_removals = json.loads((child / "removals.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in child_removals["removals"]] == ["r1", "r4"]

    # Unused take t3 is absent from child takes, ingest, and manifest warnings.
    child_proj = load_project(child / "project.json")
    assert [t.id for t in child_proj.takes] == ["t1", "t2"]
    assert not (child / "ingest/t3").exists()
    child_manifest = json.loads((child / "ingest/ingest.json").read_text(encoding="utf-8"))
    assert [t["id"] for t in child_manifest["takes"]] == ["t1", "t2"]
    assert child_manifest["warnings"] == ["t1: note for t1", "t2: note for t2"]


def test_make_omits_removals_when_none_kept(tmp_path: Path) -> None:
    root = _build_full_parent(
        tmp_path / "no_removals_kept",
        shape="vertical",
        removals=[
            {
                "id": "r1", "take": "t1", "start": 60.0, "end": 61.0,
                "kind": "filler", "status": "applied",
            },
        ],
    )
    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="early", from_id="s1", to_id="s4")])
    result = shorts.make(root)
    child = Path(result["children"][0]["dir"])
    assert not (child / "removals.json").exists()


def test_make_keeps_removed_false_start_before_first_kept_word(tmp_path: Path) -> None:
    kept_specs = [
        (["First", "line", "opens", "here."], 2.0, 11.0, None),
        (["Second", "line", "keeps", "going!"], 11.5, 20.5, None),
        (["Third", "line", "asks", "why?"], 21.0, 30.0, None),
        (["Fourth", "line", "crosses", "thirty."], 30.5, 39.5, None),
        (["Fifth", "line", "wraps", "up."], 40.0, 49.0, None),
    ]
    cut_words = [
        {**word, "id": f"t1:{idx}"}
        for idx, word in enumerate(_make_words(kept_specs), start=1)
    ]
    false_start = {"id": "t1:0", "text": "Um", "start": 0.4, "end": 0.9, "conf": 0.9}
    source_words = {
        "t1": [
            false_start,
            *({k: w[k] for k in ("id", "text", "start", "end", "conf")} for w in cut_words),
        ],
    }
    false_start_removal = {
        "id": "r-false-start",
        "take": "t1",
        "start": 0.35,
        "end": 0.95,
        "kind": "restart",
        "words": ["t1:0"],
        "status": "applied",
    }
    root = _build_full_parent(
        tmp_path / "false_start",
        shape="vertical",
        cut_words=cut_words,
        source_words=source_words,
        segments=[
            {"id": "seg1", "take": "t1", "from": {"time": 0.0}, "to": {"time": 50.0}},
        ],
        removals=[false_start_removal],
    )
    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="from-start", from_id="s1", to_id="s4")])
    result = shorts.make(root)
    child = Path(result["children"][0]["dir"])

    child_edit = json.loads((child / "edit.json").read_text(encoding="utf-8"))
    assert child_edit["segments"][0]["from"] == {"time": 0.0}

    child_removals = json.loads((child / "removals.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in child_removals["removals"]] == ["r-false-start"]
    assert child_removals["removals"][0] == false_start_removal


def _synthetic_faces(
    frame_boxes: list[tuple[Box, ...]], *, width: int = 1920, height: int = 1080, fps: int = 1,
) -> FacesData:
    frames = tuple(
        tuple(FaceBox(box, 0.95, "detected") for box in boxes) for boxes in frame_boxes
    )
    gaps: list[tuple[int, int]] = []
    start: int | None = None
    for idx, frame in enumerate(frames):
        if not frame and start is None:
            start = idx
        elif frame and start is not None:
            gaps.append((start, idx))
            start = None
    if start is not None:
        gaps.append((start, len(frames)))
    return FacesData(
        status="measured",
        reason=None,
        video=VideoIdentity("cut.mp4", "0" * 64, len(frames), Fraction(fps), width, height),
        detector={"name": "fake"},
        sampling={"every": 2},
        frames=frames,
        gaps=tuple(gaps),
    )


def test_crop_x_from_faces_pure_mapping() -> None:
    # 1. Face at left third of 1920x1080 horizontal cut of a 16:9 source -> crop_x < 0.5.
    left_face = _synthetic_faces([(Box(540, 200, 200, 240),)] * 5)
    crop_left, warn_left = shorts.crop_x_from_faces(
        left_face,
        intervals=[(0.0, 5.0)],
        parent_shape="horizontal",
        parent_crop_x=0.5,
        source_size=(1920, 1080),
    )
    assert warn_left is None
    assert 0.0 < crop_left < 0.5
    assert crop_left == pytest.approx(0.2562, abs=1e-4)

    # 2. Centred face -> exactly 0.5.
    centre_face = _synthetic_faces([(Box(860, 200, 200, 240),)] * 5)
    crop_mid, warn_mid = shorts.crop_x_from_faces(
        centre_face,
        intervals=[(0.0, 5.0)],
        parent_shape="horizontal",
        parent_crop_x=0.5,
        source_size=(1920, 1080),
    )
    assert warn_mid is None
    assert crop_mid == 0.5

    # 3. Union wider than 1080 child px -> falls back to median of face centres.
    # 4 frames at left third (centre x=640) + 1 outlier at far right (x=1700).
    wide_frames = [(Box(540, 200, 200, 240),)] * 4 + [(Box(1600, 200, 200, 240),)]
    wide_faces = _synthetic_faces(wide_frames)
    crop_wide, warn_wide = shorts.crop_x_from_faces(
        wide_faces,
        intervals=[(0.0, 5.0)],
        parent_shape="horizontal",
        parent_crop_x=0.5,
        source_size=(1920, 1080),
    )
    assert warn_wide is None
    # Median ignores the single right-side outlier and stays at the left third (~0.2562).
    assert crop_wide == crop_left

    # 4. Unmeasured faces -> 0.5 + warning.
    unmeasured = FacesData(
        status="unmeasured",
        reason="unavailable",
        video=VideoIdentity("cut.mp4", "0" * 64, 5, Fraction(1), 1920, 1080),
        detector={},
        sampling={},
        frames=(),
        gaps=(),
    )
    crop_unm, warn_unm = shorts.crop_x_from_faces(
        unmeasured,
        intervals=[(0.0, 5.0)],
        parent_shape="horizontal",
        parent_crop_x=0.5,
        source_size=(1920, 1080),
    )
    assert crop_unm == 0.5
    assert warn_unm == shorts.UNMEASURED_FACES_WARNING

    # 5. Measured faces with no faces in window -> 0.5 + same warning.
    empty_window = _synthetic_faces([(), (), (Box(540, 200, 200, 240),)])
    crop_none, warn_none = shorts.crop_x_from_faces(
        empty_window,
        intervals=[(0.0, 2.0)],
        parent_shape="horizontal",
        parent_crop_x=0.5,
        source_size=(1920, 1080),
    )
    assert crop_none == 0.5
    assert warn_none == shorts.UNMEASURED_FACES_WARNING

    # 6. Vertical source (CW <= 1080) -> 0.5, no warning.
    crop_narrow, warn_narrow = shorts.crop_x_from_faces(
        left_face,
        intervals=[(0.0, 5.0)],
        parent_shape="horizontal",
        parent_crop_x=0.5,
        source_size=(1080, 1920),
    )
    assert crop_narrow == 0.5
    assert warn_narrow is None

    # 7. Largest face per frame wins over a smaller background face.
    two_faces = _synthetic_faces([
        (Box(1600, 200, 60, 60), Box(540, 200, 200, 240)),
    ] * 5)
    crop_largest, warn_largest = shorts.crop_x_from_faces(
        two_faces,
        intervals=[(0.0, 5.0)],
        parent_shape="horizontal",
        parent_crop_x=0.5,
        source_size=(1920, 1080),
    )
    assert warn_largest is None
    assert crop_largest == crop_left

    # 8. Ultrawide source (2520x1080) with parent_crop_x=0.2 maps through parent offset.
    crop_ultra, warn_ultra = shorts.crop_x_from_faces(
        centre_face,
        intervals=[(0.0, 5.0)],
        parent_shape="horizontal",
        parent_crop_x=0.2,
        source_size=(2520, 1080),
    )
    assert warn_ultra is None
    # SW=2520, off=600*0.2=120, cut centre=960 -> frac=1080/2520; CW=4480 -> centre=1920
    # crop_x = (1920 - 540) / (4480 - 1080) = 1380 / 3400 = 0.4059
    assert crop_ultra == pytest.approx(0.4059, abs=1e-4)


def test_make_passes_detector_and_applies_measured_crop_x(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _build_full_parent(tmp_path / "measured_crop", shape="horizontal")
    (root / "cut/cut.mp4").write_bytes(b"fake-cut")
    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="left-speaker", from_id="s1", to_id="s4")])

    seen_detectors: list[Any] = []
    fake_detector = object()
    faces = _synthetic_faces([(Box(540, 200, 200, 240),)] * 40, fps=1)

    def fake_cut_faces(project_dir: Path, cut: Path, *, detector: Any = None) -> FacesData:
        seen_detectors.append(detector)
        return faces

    class _Info:
        width = 1920
        height = 1080

    monkeypatch.setattr(shorts, "cut_faces", fake_cut_faces)
    monkeypatch.setattr(shorts.ffmpeg, "probe", lambda path: _Info())

    result = shorts.make(root, detector=fake_detector)
    assert seen_detectors == [fake_detector]
    child_entry = result["children"][0]
    assert child_entry["warnings"] == []
    assert child_entry["crop_x"]["t1"] < 0.5
    child_proj = load_project(Path(child_entry["dir"]) / "project.json")
    assert child_proj.takes[0].crop_x == child_entry["crop_x"]["t1"]


def test_make_rerun_reports_exists_and_changes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    root = _build_full_parent(tmp_path / "idempotent", shape="vertical")
    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="first-short", from_id="s1", to_id="s4")])

    assert cli.main(["shorts", str(root), "--make"]) == 0
    out1 = capsys.readouterr().out
    assert "created:" in out1
    assert "yap-studio run" in out1

    child = root / "shorts/first-short"
    before = {
        str(p.relative_to(child)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in child.rglob("*")
        if p.is_file()
    }

    assert cli.main(["shorts", str(root), "--make", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["children"][0]["state"] == "exists"
    assert payload["children"][0]["warnings"] == []

    after = {
        str(p.relative_to(child)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in child.rglob("*")
        if p.is_file()
    }
    assert after == before


def test_make_cli_flag_conflicts_and_cleanup_on_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _build_full_parent(tmp_path / "cli_flags", shape="vertical")
    shorts.propose(root)
    _set_moments(
        root,
        [
            _valid_moment(mid="existing-one", from_id="s1", to_id="s4"),
            _valid_moment(
                mid="failing-two", from_id="s5", to_id="s8", hook="Fifth line builds tension",
            ),
        ],
    )

    # --make is mutually exclusive with --count and --force.
    assert cli.main(["shorts", str(root), "--make", "--count", "2", "--json"]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "invalid_parameter"
    assert cli.main(["shorts", str(root), "--make", "--force"]) == 2
    assert "error:" in capsys.readouterr().err

    # Pre-create existing-one, then inject failure while building failing-two.
    existing = root / "shorts/existing-one"
    existing.mkdir(parents=True)
    marker = existing / "keep.txt"
    marker.write_text("untouched", encoding="utf-8")

    real_write_text = shorts.paths.atomic_write_text

    def fail_on_short_json(path: Path, text: str, *args: Any, **kwargs: Any) -> Path:
        if Path(path).name == "short.json":
            raise OSError("disk full")
        return real_write_text(path, text, *args, **kwargs)

    monkeypatch.setattr(shorts.paths, "atomic_write_text", fail_on_short_json)
    with pytest.raises(OSError, match="disk full"):
        shorts.make(root)
    # Only the folder created during this call was removed; pre-existing stays intact.
    assert marker.read_text(encoding="utf-8") == "untouched"
    assert not (root / "shorts/failing-two").exists()

    # Existing regular file at shorts/<id> -> OutputPathError -> exit 3.
    monkeypatch.setattr(shorts.paths, "atomic_write_text", real_write_text)
    blocker = root / "shorts/failing-two"
    blocker.write_text("not a dir", encoding="utf-8")
    assert cli.main(["shorts", str(root), "--make", "--json"]) == 3
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "unsafe_path"
    assert blocker.read_text(encoding="utf-8") == "not a dir"


def test_make_overlapping_run_keeps_other_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _build_full_parent(tmp_path / "overlapping", shape="vertical")
    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="racing-short", from_id="s1", to_id="s4")])

    other_child = root / "shorts/racing-short"
    marker = other_child / "project.json"
    marker_text = '{"schema": "yap-studio/project@1", "name": "other-run"}\n'
    real_build_segments = shorts._build_child_segments
    created = False

    def create_other_child(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal created
        if not created:
            created = True
            other_child.mkdir(parents=True)
            marker.write_text(marker_text, encoding="utf-8")
        return real_build_segments(*args, **kwargs)

    monkeypatch.setattr(shorts, "_build_child_segments", create_other_child)

    with pytest.raises(YapError) as exc_info:
        shorts.make(root)
    assert exc_info.value.code == "shorts_child_exists"
    assert "shorts/racing-short" in exc_info.value.message
    assert "--make" in (exc_info.value.suggested_action or "")
    assert other_child.is_dir()
    assert marker.read_text(encoding="utf-8") == marker_text


def _add_voice_fixes(
    root: Path,
    fixes: list[dict[str, Any]],
    *,
    with_consent: bool = True,
) -> list[dict[str, Any]]:
    """Write validated voice records, audio files, and refresh the parent cut receipt."""
    built: list[dict[str, Any]] = []
    for spec in fixes:
        fix_id = spec["id"]
        folder = f"voice/fixes/{fix_id}"
        file_rows: dict[str, dict[str, Any]] = {}
        for name in ("patch", "before", "after"):
            rel = f"{folder}/{name}.wav"
            payload = f"fake-{fix_id}-{name}".encode()
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            file_rows[name] = {
                "path": rel,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        fix: dict[str, Any] = {
            "id": fix_id,
            "take": spec["take"],
            "words": spec["words"],
            "said": spec["said"],
            "say": spec["say"],
            "why": "",
            "status": "approved",
            "source": {"start_s": spec["start_s"], "end_s": spec["end_s"]},
            "picture": {"kind": "voiceover"},
            "estimate": {
                "characters": len(spec["say"]),
                "credits": 0 if spec.get("own") else len(spec["say"]),
                "model": "own" if spec.get("own") else "eleven_multilingual_v2",
                "multiplier": 0 if spec.get("own") else 1,
            },
            "patch": {
                **file_rows["patch"],
                "start_sample": 0,
                "samples": 4800,
                "channels": 1,
                "fade_in_samples": 120,
                "fade_out_samples": 120,
                "stretch": 1.0,
                "gain_db": 0.0,
            },
            "clips": {"before": file_rows["before"], "after": file_rows["after"]},
            "checks": {
                "status": "pass",
                "items": [
                    {"id": "splice.click", "status": "pass", "edges": []},
                    {
                        "id": "splice.level",
                        "status": "pass",
                        "reference_lufs": -18.0,
                        "reference_rms_db": -20.0,
                    },
                    {"id": "splice.room_tone", "status": "pass", "source_floor_db": -55.0},
                    {"id": "splice.pace", "status": "pass", "gap_s": 0.0, "stretch": 1.0},
                    {"id": "splice.heard", "status": "skipped"},
                ],
            },
            "generation": {
                "request_sha256": "c" * 64,
                "output_sha256": "d" * 64,
                "seed": 1,
                "model": "own" if spec.get("own") else "eleven_multilingual_v2",
                "at": "2026-01-01T00:00:00Z",
                "cost": {
                    "credits": 0 if spec.get("own") else len(spec["say"]),
                    "source": "own" if spec.get("own") else "estimate",
                },
            },
            "decision": {"action": "approve", "via": "review", "at": "2026-01-01T00:00:00Z"},
        }
        if spec.get("own"):
            donor_take = spec.get("donor_take", spec["take"])
            fix["from"] = {
                "kind": "own",
                "take": donor_take,
                "words": [f"{donor_take}:0"],
                "start_s": 0.0,
                "end_s": 1.0,
                "text": spec["say"],
                "take_sha256": "b" * 64,
            }
        built.append(fix)

    if with_consent:
        voice_model.write(
            root,
            "consent",
            {
                "schema": "yap-studio/voice-consent@1",
                "status": "given",
                "statement": voice_model.STATEMENT,
                "given_by": "Creator",
                "given_at": "2026-01-01T00:00:00Z",
                "voice": {
                    "name": "My voice",
                    "id_sha256": "a" * 64,
                    "made": "linked",
                    "at": "2026-01-01T00:00:00Z",
                },
                "samples": [],
                "withdrawn_at": None,
            },
        )
    voice_model.write(root, "fixes", {"schema": "yap-studio/voice-fixes@1", "fixes": built})

    previous = read_receipt(root / "cut")
    assert previous is not None
    with StageRun(root, "cut") as stage_run:
        for key, digest in cut_inputs(ProjectContext(root)).items():
            stage_run.record_inputs(key, digest)
        stage_run.outputs.update({item["path"]: item for item in previous["outputs"]})
        stage_run.finish()
    return built


def test_make_omits_voice_folder_when_fix_outside_moment(tmp_path: Path) -> None:
    root = _build_full_parent(tmp_path / "outside_fix", shape="vertical")
    _add_voice_fixes(
        root,
        [{
            "id": "f1",
            "take": "t1",
            "words": ["t1:16", "t1:17"],
            "said": "Fifth line",
            "say": "Next line",
            "start_s": 37.22,
            "end_s": 41.72,
        }],
        with_consent=True,
    )
    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="early-only", from_id="s1", to_id="s4")])

    result = shorts.make(root)
    child = Path(result["children"][0]["dir"])
    assert not (child / "voice").exists()
    assert voice_store.approved_fixes(child) == []


def test_make_carries_own_voice_fixes_without_consent_in_parent_order(tmp_path: Path) -> None:
    root = _build_full_parent(tmp_path / "own_fixes", shape="vertical")
    built = _add_voice_fixes(
        root,
        [
            {
                "id": "f1",
                "take": "t1",
                "words": ["t1:0", "t1:1"],
                "said": "First line",
                "say": "Opening line",
                "start_s": 0.12,
                "end_s": 4.62,
                "own": True,
                "donor_take": "t2",
            },
            {
                "id": "f2",
                "take": "t1",
                "words": ["t1:16", "t1:17"],
                "said": "Fifth line",
                "say": "Later line",
                "start_s": 37.22,
                "end_s": 41.72,
                "own": True,
            },
            {
                "id": "f3",
                "take": "t1",
                "words": ["t1:12", "t1:13"],
                "said": "Fourth line",
                "say": "Final line",
                "start_s": 28.02,
                "end_s": 32.52,
                "own": True,
            },
        ],
        with_consent=False,
    )
    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="opening", from_id="s1", to_id="s4")])

    result = shorts.make(root)
    child = Path(result["children"][0]["dir"])
    assert not (child / "voice/consent.json").exists()
    child_doc = json.loads((child / "voice/fixes.json").read_text(encoding="utf-8"))
    assert child_doc["fixes"] == [built[0], built[2]]
    assert [fix["id"] for fix in voice_store.approved_fixes(child)] == ["f1", "f3"]
    for fix in (built[0], built[2]):
        for row in (fix["patch"], fix["clips"]["before"], fix["clips"]["after"]):
            assert (child / row["path"]).read_bytes() == (root / row["path"]).read_bytes()
    assert not (child / "voice/fixes/f2").exists()


def test_make_voice_fix_verify_refusal_cleans_up_and_skips_load_when_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _build_full_parent(tmp_path / "verify_fail", shape="vertical")
    _add_voice_fixes(
        root,
        [{
            "id": "f1",
            "take": "t1",
            "words": ["t1:0", "t1:1"],
            "said": "First line",
            "say": "Opening line",
            "start_s": 0.12,
            "end_s": 4.62,
        }],
        with_consent=True,
    )
    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="with-fix", from_id="s1", to_id="s4")])

    real_approved = voice_store.approved_fixes

    def drop_child_fixes(project_dir: Path) -> list[dict[str, Any]]:
        if Path(project_dir).resolve() != root.resolve():
            return []
        return real_approved(project_dir)

    monkeypatch.setattr(voice_store, "approved_fixes", drop_child_fixes)
    with pytest.raises(YapError) as exc_info:
        shorts.make(root)
    assert exc_info.value.code == "shorts_voice_fix"
    assert "f1" in exc_info.value.message
    assert exc_info.value.suggested_action
    assert not (root / "shorts/with-fix").exists()

    # After creating normally, a re-run with no pending moments skips approved_fixes.
    monkeypatch.setattr(voice_store, "approved_fixes", real_approved)
    shorts.make(root)
    assert (root / "shorts/with-fix/voice/fixes.json").is_file()

    called = False

    def fail_if_called(project_dir: Path) -> list[dict[str, Any]]:
        nonlocal called
        called = True
        return real_approved(project_dir)

    monkeypatch.setattr(shorts.voice_store, "approved_fixes", fail_if_called)
    # _stage_state calls voice_store.projection -> approved_fixes; verify make's own call only
    # runs when pending_moments is non-empty by pre-checking state before the second call.
    called = False
    monkeypatch.setattr(shorts, "_stage_state", lambda *args, **kwargs: {"state": "done"})
    res = shorts.make(root)
    assert res["children"][0]["state"] == "exists"
    assert not called


def _forbid_elevenlabs(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ElevenLabs must not be called")

    monkeypatch.setattr(elevenlabs, "generate_music", _fail)
    monkeypatch.setattr(elevenlabs, "compose_plan", _fail)


def test_make_reuses_parent_generated_music(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_elevenlabs(monkeypatch)
    root = _build_full_parent(
        tmp_path / "gen_music",
        shape="vertical",
        project_extra={
            "music": {
                "mode": "elevenlabs",
                "description": "Warm ambient bed",
                "loop": True,
            },
        },
    )
    request_sha = hashlib.sha256(b"music-request").hexdigest()
    track_bytes = b"synthetic-mp3-bytes"
    output_sha = hashlib.sha256(track_bytes).hexdigest()
    cached_track = root / ".yap/cache/music" / f"{request_sha}.mp3"
    cached_track.parent.mkdir(parents=True, exist_ok=True)
    cached_track.write_bytes(track_bytes)

    with StageRun(root, "music") as run:
        run.finish(
            extra={
                "mode": "elevenlabs",
                "elevenlabs": {
                    "account": "paid",
                    "model": elevenlabs.MUSIC_MODEL,
                    "request_sha256": request_sha,
                    "output_sha256": output_sha,
                    "reused": False,
                },
            },
            asserts=[
                {"id": "music.samples", "pass": True},
                {"id": "music.silent_hold", "pass": True},
            ],
        )

    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="opening-hook")])
    result = shorts.make(root)

    child = Path(result["children"][0]["dir"])
    child_doc = json.loads((child / "project.json").read_text(encoding="utf-8"))
    assert child_doc["music"] == {
        "mode": "file",
        "file": str(cached_track.resolve()),
        "description": "Warm ambient bed",
        "loop": True,
    }


def test_make_refuses_unfinished_generated_music(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_elevenlabs(monkeypatch)
    root = _build_full_parent(
        tmp_path / "unfinished_music",
        shape="vertical",
        project_extra={"music": {"mode": "elevenlabs", "description": "Warm ambient bed"}},
    )
    shorts.propose(root)
    _set_moments(root, [_valid_moment(mid="opening-hook")])

    with pytest.raises(YapError) as exc_info:
        shorts.make(root)
    assert exc_info.value.code == "shorts_music_choice"
    assert "yap-studio music" in (exc_info.value.suggested_action or "")
    assert "--make" in (exc_info.value.suggested_action or "")
    assert not (root / "shorts/opening-hook").exists()

    # A verified receipt whose cached track has a mismatched hash must still refuse.
    request_sha = hashlib.sha256(b"music-request").hexdigest()
    cached_track = root / ".yap/cache/music" / f"{request_sha}.mp3"
    cached_track.parent.mkdir(parents=True, exist_ok=True)
    cached_track.write_bytes(b"corrupted-mp3-bytes")
    with StageRun(root, "music") as run:
        run.finish(
            extra={
                "mode": "elevenlabs",
                "elevenlabs": {
                    "account": "paid",
                    "model": elevenlabs.MUSIC_MODEL,
                    "request_sha256": request_sha,
                    "output_sha256": "0" * 64,
                    "reused": False,
                },
            },
        )
    with pytest.raises(YapError) as exc_info2:
        shorts.make(root)
    assert exc_info2.value.code == "shorts_music_choice"
    assert not (root / "shorts/opening-hook").exists()
