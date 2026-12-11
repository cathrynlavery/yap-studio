"""Tests for vertical shorts window proposals and CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from yap_studio import cli, shorts
from yap_studio.errors import OutputPathError, ValidationError, YapError
from yap_studio.project.model import CutWord, CutWords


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
