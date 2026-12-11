"""Agent asks: model, store, clip storage, export, batch, server, and CLI."""

from __future__ import annotations

import json
import socket
import threading
from datetime import UTC, date, datetime
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_feedback_batch import _export
from test_review_rounds import round_project as round_project
from test_review_server import _in_process_request
from test_review_server import request as http_request

from yap_studio import ffmpeg, receipt
from yap_studio.cli import main
from yap_studio.errors import InputError, ValidationError
from yap_studio.feedback.batch import build_batch, load_batch
from yap_studio.feedback.clarify import automatic_clarification
from yap_studio.feedback.versions import load_versions
from yap_studio.review import model as review_model
from yap_studio.review import server as server_module
from yap_studio.review.export import (
    comment_from_dict,
    comment_to_dict,
    format_text,
    to_export_json,
)
from yap_studio.review.launch import version_video
from yap_studio.review.media import ReviewMedia
from yap_studio.review.model import (
    Comment,
    MediaFacts,
    awaiting_answer,
    normalize_answer,
    normalize_ask_options,
    validate_stored_ask,
)
from yap_studio.review.server import ReviewServer
from yap_studio.review.store import (
    AnswerConflictError,
    CommentSentError,
    ReviewStore,
    RoundConflictError,
    UnknownCommentError,
)

SHA = "a" * 64
NOW = datetime(2026, 12, 10, 20, 0, 0, tzinfo=UTC)


def _facts(sha: str = SHA, *, name: str = "cut.mp4", cfr: bool = True) -> MediaFacts:
    return MediaFacts(name, sha, 30.0, Fraction(30) if cfr else None, cfr)


def _make_video(path: Path, *, frames: int = 60) -> Path:
    ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            "color=c=blue:size=64x36:rate=30", "-frames:v", str(frames),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        timeout_s=30,
    )
    return path


def _make_cover(path: Path) -> Path:
    ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            "color=c=gray:s=108x192", "-frames:v", "1", str(path),
        ],
        timeout_s=30,
    )
    return path


def _start_server(monkeypatch: pytest.MonkeyPatch, *args, **kwargs):
    try:
        server = ReviewServer(*args, **kwargs)
    except PermissionError:
        server = None
    else:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with socket.create_connection(("127.0.0.1", server.port), timeout=2):
                pass
            return server, http_request, thread
        except PermissionError:
            _stop_server(server, thread)
            server = None
    monkeypatch.setattr(
        server_module,
        "_QuietThreadingHTTPServer",
        lambda *_a: SimpleNamespace(server_port=0, server_close=lambda: None),
    )
    return ReviewServer(*args, **kwargs), _in_process_request, None


def _stop_server(server: ReviewServer, thread: threading.Thread | None) -> None:
    if thread is not None:
        server.shutdown()
        thread.join(timeout=5)
    server.server_close()


def test_ask_model_validation_and_awaiting_rule() -> None:
    assert normalize_ask_options([" Keep ", "Drop"]) == ["Keep", "Drop"]
    assert normalize_ask_options(("A", "B", "C", "D")) == ["A", "B", "C", "D"]
    for bad_options in (
        "Yes,No",
        [],
        ["Only one"],
        ["1", "2", "3", "4", "5"],
        ["Keep", " Keep "],
        ["", "No"],
        ["   ", "No"],
        ["x" * 41, "No"],
        ["Line 1\nLine 2", "No"],
        ["Tab\there", "No"],
        [1, "No"],
    ):
        with pytest.raises(ValidationError):
            normalize_ask_options(bad_options)

    options = ["Keep", "Use the other take"]
    answer = normalize_answer(
        {"choice": "Keep", "by": " Cat "}, options, at="2026-12-10T20:00:00Z"
    )
    assert answer == {"choice": "Keep", "by": "Cat", "at": "2026-12-10T20:00:00Z"}
    assert normalize_answer(None, options, at="2026-12-10T20:00:00Z") is None
    for bad_answer, at in (
        ({"choice": "Other", "by": "Cat"}, "2026-12-10T20:00:00Z"),
        ({"choice": "Keep", "by": ""}, "2026-12-10T20:00:00Z"),
        ({"choice": "Keep", "by": "x" * 101}, "2026-12-10T20:00:00Z"),
        ({"choice": "Keep", "by": "Cat\nL"}, "2026-12-10T20:00:00Z"),
        ({"choice": "Keep"}, "2026-12-10T20:00:00Z"),
        ({"choice": "Keep", "by": "Cat", "extra": 1}, "2026-12-10T20:00:00Z"),
        ("Keep", "2026-12-10T20:00:00Z"),
        ({"choice": "Keep", "by": "Cat"}, "2026-12-10T20:00:00"),
        ({"choice": "Keep", "by": "Cat"}, "2026-12-10T20:00:00+02:00"),
        ({"choice": "Keep", "by": "Cat"}, "2026-12-10"),
        ({"choice": "Keep", "by": "Cat"}, "not-a-time"),
    ):
        with pytest.raises(ValidationError):
            normalize_answer(bad_answer, options, at=at)

    stored = {
        "options": options,
        "before": {"name": "take1.mp4", "sha256": "b" * 64},
        "after": None,
        "answer": answer,
        "rev": 0,
        "request_id": None,
    }
    assert validate_stored_ask(stored) == stored
    assert validate_stored_ask({**stored, "rev": 5, "request_id": "req-00001"}) == {
        **stored, "rev": 5, "request_id": "req-00001",
    }
    for bad_stored in (
        None,
        {},
        {key: value for key, value in stored.items() if key != "rev"},
        {key: value for key, value in stored.items() if key != "request_id"},
        {**{key: value for key, value in stored.items() if key != "rev"}, "seq": 1},
        {**stored, "extra": 1},
        {**stored, "options": ("Keep", "Use the other take")},
        {**stored, "before": {"name": "../take1.mp4", "sha256": "b" * 64}},
        {**stored, "before": {"name": "take1.avi", "sha256": "b" * 64}},
        {**stored, "before": {"name": "take1.mp4", "sha256": "B" * 64}},
        {**stored, "after": {"name": "take2.mp4"}},
        {**stored, "answer": {"choice": "Nope", "by": "Cat", "at": "2026-12-10T20:00:00Z"}},
        {**stored, "answer": {"choice": "Keep", "by": "Cat"}},
        {**stored, "rev": None},
        {**stored, "rev": -1},
        {**stored, "rev": True},
        {**stored, "rev": False},
        {**stored, "rev": 1.5},
        {**stored, "rev": "0"},
        {**stored, "request_id": ""},
        {**stored, "request_id": "x"},
        {**stored, "request_id": "a" * 65},
        {**stored, "request_id": "../a"},
        {**stored, "request_id": 5},
        {**stored, "request_id": True},
    ):
        with pytest.raises(ValidationError):
            validate_stored_ask(bad_stored)

    base = Comment("c1", "fix", None, "Keep this?", 30, None, 1.0, None,
                   "2026-12-10T20:00:00Z", "2026-12-10T20:00:00Z")
    awaiting = Comment(**{**base.__dict__, "ask": {**stored, "answer": None}})
    answered = Comment(**{**base.__dict__, "ask": stored})
    done_awaiting = Comment(**{
        **awaiting.__dict__,
        "done": {"at": "2026-12-10T20:05:00Z", "by": "agent", "note": None},
    })
    assert awaiting_answer(base) is False
    assert awaiting_answer(awaiting) is True
    assert awaiting_answer(answered) is False
    assert awaiting_answer(done_awaiting) is False


def test_ask_store_export_round_trip_and_edit_refusal(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path / "data", now=lambda: NOW)
    facts = _facts()
    before_clip = tmp_path / "take1.mp4"
    before_clip.write_bytes(b"before-clip-bytes")

    plain_fix = store.add_comment(SHA, facts, {"text": "Trim breath", "start_frame": 15})
    ask_one = store.add_ask(
        SHA,
        facts,
        {
            "text": "Keep this pause?",
            "start_frame": 369,
            "pin": {"x": 0.4, "y": 0.3, "frame": 369},
        },
        options=["Keep", "Use the other take"],
        before=before_clip,
    )
    ask_two = store.add_ask(
        SHA,
        facts,
        {"text": "Drop music here?", "start_frame": 600},
        options=["Yes", "No"],
    )

    # Disk JSON keeps ask after pin (and absent on plain comments).
    raw_review = json.loads((store.root / "reviews" / f"{SHA}.json").read_text(encoding="utf-8"))
    assert "ask" not in raw_review["comments"][0]
    assert list(raw_review["comments"][1])[-2:] == ["pin", "ask"]
    assert raw_review["comments"][1]["ask"] == {
        "options": ["Keep", "Use the other take"],
        "before": {"name": "take1.mp4", "sha256": receipt.sha256_file(before_clip)},
        "after": None,
        "answer": None,
        "rev": 0,
        "request_id": None,
    }

    # Reload from disk and verify comment_to_dict / comment_from_dict deepcopy isolation.
    reloaded = ReviewStore(store.root).comments(SHA)
    assert reloaded == [plain_fix, ask_one, ask_two]
    dumped = comment_to_dict(ask_one)
    assert comment_from_dict(dumped) == ask_one
    dumped["ask"]["options"].append("Mutated")
    assert ask_one.ask["options"] == ["Keep", "Use the other take"]

    # Plain edit to an ask is refused; answering a non-ask is refused.
    with pytest.raises(ValidationError) as edit_err:
        store.update_comment(SHA, facts, ask_one.id, {"text": "Reworded"})
    assert edit_err.value.parameter == "ask"
    assert edit_err.value.detail == "answer the question instead of editing it"

    with pytest.raises(ValidationError) as non_ask_err:
        store.answer_ask(SHA, plain_fix.id, {"choice": "Yes", "by": "Cat"})
    assert non_ask_err.value.parameter == "answer"
    assert non_ask_err.value.detail == "only a question from the agent takes an answer"

    with pytest.raises(ValidationError, match="answer.choice"):
        store.answer_ask(SHA, ask_one.id, {"choice": "Neither", "by": "Cat"})

    # Text export while both asks are awaiting.
    text_awaiting = format_text(facts, reloaded, "Cat", date(2026, 12, 10))
    assert "3 comments: 1 fix, 2 asks\n" in text_awaiting
    assert (
        "0:12.3 [Ask] (options: Keep, Use the other take) "
        "(pinned 40% across, 30% down) Keep this pause?"
    ) in text_awaiting
    assert "0:20.0 [Ask] (options: Yes, No) Drop music here?" in text_awaiting

    # Answer ask_one: updated_at advances monotonically by +1 s; JSON & text exports reflect it.
    answered = store.answer_ask(SHA, ask_one.id, {"choice": "Keep", "by": "Cat"})
    assert answered.updated_at == "2026-12-10T20:00:01Z"
    assert answered.ask["answer"] == {
        "choice": "Keep",
        "by": "Cat",
        "at": "2026-12-10T20:00:00Z",
    }
    exported_json = to_export_json(facts, store.comments(SHA), "Cat", NOW)
    assert exported_json["comments"][1]["ask"] == answered.ask

    text_answered = format_text(facts, store.comments(SHA), "Cat", date(2026, 12, 10))
    assert "3 comments: 1 fix, 2 asks\n" in text_answered
    assert (
        "0:12.3 [Ask] (answer: Keep, by Cat) "
        "(pinned 40% across, 30% down) Keep this pause?"
    ) in text_answered

    # Marking an ask done preserves ask, appends ask after done, and hides it from format_text.
    done_ask = store.set_comment_done(SHA, ask_one.id, {"by": "agent", "note": "kept"})
    assert done_ask.ask == answered.ask
    assert list(comment_to_dict(done_ask))[-3:] == ["pin", "done", "ask"]
    text_done = format_text(facts, store.comments(SHA), "Cat", date(2026, 12, 10))
    assert "2 comments: 1 fix, 1 ask (1 done, not listed)\n" in text_done
    assert "Keep this pause?" not in text_done

    # Clearing an answer sets it back to None and advances updated_at again.
    cleared = store.answer_ask(SHA, ask_one.id, None)
    assert cleared.ask["answer"] is None
    assert cleared.updated_at == "2026-12-10T20:00:02Z"

    # Cover format_text with ask and pin omits timestamps.
    cover_facts = MediaFacts("thumb.png", "c" * 64, 0.04, Fraction(25), True)
    cover_ask = Comment(
        "c1", "fix", None, "Brighter face?", 0, None, 0.0, None,
        "2026-12-10T20:00:00Z", "2026-12-10T20:00:00Z",
        pin={"x": 0.4, "y": 0.3, "frame": 0, "time_s": 0.0},
        ask={
            "options": ["Yes", "No"],
            "before": None,
            "after": None,
            "answer": None,
            "rev": 0,
            "request_id": None,
        },
    )
    cover_text = format_text(cover_facts, [cover_ask], None, date(2026, 12, 10))
    assert "1 comment: 1 ask\n" in cover_text
    assert "[Ask] (options: Yes, No) (40%, 30%) Brighter face?" in cover_text

    # Corrupt stored ask is refused without touching the file.
    review_file = store.root / "reviews" / f"{SHA}.json"
    corrupt = json.loads(review_file.read_text(encoding="utf-8"))
    corrupt["comments"][1]["ask"]["options"] = ["Only one"]
    review_file.write_text(json.dumps(corrupt), encoding="utf-8")
    before_bytes = review_file.read_bytes()
    with pytest.raises(InputError, match="not a valid review file"):
        ReviewStore(store.root).comments(SHA)
    assert review_file.read_bytes() == before_bytes


def test_ask_clip_storage_reuses_files_and_enforces_limits(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path / "data", now=lambda: NOW)
    facts = _facts()

    clip_a = tmp_path / "TAKE_A.MP4"
    clip_a.write_bytes(b"clip-one-payload")
    clip_b = tmp_path / "take_b.webm"
    clip_b.write_bytes(b"clip-two-payload")
    clip_dup = tmp_path / "same_as_a.mp4"
    clip_dup.write_bytes(b"clip-one-payload")

    first = store.add_ask(
        SHA, facts, {"text": "Which cut?", "start_frame": 10},
        options=["Before", "After"], before=clip_a, after=clip_b,
    )
    stored_before = store.ask_clip(SHA, first.id, "before")
    stored_after = store.ask_clip(SHA, first.id, "after")
    assert stored_before == store.root / "ask-clips" / f"{receipt.sha256_file(clip_a)}.mp4"
    assert stored_after == store.root / "ask-clips" / f"{receipt.sha256_file(clip_b)}.webm"
    assert stored_before.read_bytes() == b"clip-one-payload"
    assert stored_after.read_bytes() == b"clip-two-payload"
    assert first.ask["before"]["name"] == "TAKE_A.MP4"
    before_stat = stored_before.stat()

    # Identical content reuses existing file without replacing its inode.
    second = store.add_ask(
        SHA, facts, {"text": "Again?", "start_frame": 20},
        options=["Yes", "No"], before=clip_dup,
    )
    assert store.ask_clip(SHA, second.id, "before") == stored_before
    assert stored_before.stat().st_ino == before_stat.st_ino

    # Disallowed suffix and >200 MB file are refused with ValidationError.
    bad_ext = tmp_path / "wrong.avi"
    bad_ext.write_bytes(b"not allowed")
    with pytest.raises(ValidationError, match="before"):
        store.add_ask(SHA, facts, {"text": "Bad ext?", "start_frame": 30},
                      options=["Yes", "No"], before=bad_ext)

    huge = tmp_path / "huge.mov"
    with huge.open("wb") as stream:
        stream.truncate(200 * 1024 * 1024 + 1)
    with pytest.raises(ValidationError, match="after"):
        store.add_ask(SHA, facts, {"text": "Too big?", "start_frame": 30},
                      options=["Yes", "No"], after=huge)

    # ask_clip error cases.
    with pytest.raises(ValidationError, match="side"):
        store.ask_clip(SHA, first.id, "middle")
    with pytest.raises(UnknownCommentError):
        store.ask_clip(SHA, "c99", "before")
    with pytest.raises(FileNotFoundError):
        store.ask_clip(SHA, second.id, "after")


def test_ask_rejects_unreadable_clip_names_without_corrupting_review(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path / "data", now=lambda: NOW)
    facts = _facts()
    plain = store.add_comment(SHA, facts, {"text": "Existing note", "start_frame": 15})
    good_clip = tmp_path / "good.mp4"
    good_clip.write_bytes(b"good-clip-bytes")

    for bad_name in ("take\\one.mp4", "take\none.mp4"):
        bad_clip = tmp_path / bad_name
        bad_clip.write_bytes(b"bad-clip-bytes")
        with pytest.raises(ValidationError):
            store.add_ask(
                SHA, facts, {"text": "Keep this?", "start_frame": 30},
                options=["Keep", "Drop"], before=bad_clip,
            )
        assert store.comments(SHA) == [plain]
        assert not (store.root / "ask-clips").exists()

    # Validating both clips before copying either leaves no orphan file if after is invalid.
    bad_after = tmp_path / "after\\bad.mp4"
    bad_after.write_bytes(b"bad-after-bytes")
    with pytest.raises(ValidationError):
        store.add_ask(
            SHA, facts, {"text": "Compare?", "start_frame": 45},
            options=["Before", "After"], before=good_clip, after=bad_after,
        )
    assert store.comments(SHA) == [plain]
    assert not (store.root / "ask-clips").exists()


def test_awaiting_and_answered_asks_in_file_decisions_and_sends(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path / "data", now=lambda: NOW)
    facts = _facts()

    ask = store.add_ask(SHA, facts, {"text": "Keep pause?", "start_frame": 30},
                        options=["Keep", "Trim"])
    assert store.decision(SHA)["unsent_fixes"] == 0
    with pytest.raises(RoundConflictError):
        store.send_media_notes(SHA)

    # Regular fix sends without including the awaiting ask.
    fix = store.add_comment(SHA, facts, {"text": "Lift volume", "start_frame": 60})
    assert store.decision(SHA)["unsent_fixes"] == 1
    sent = store.send_media_notes(SHA)
    assert sent["unsent_fixes"] == 0
    assert sent["notes_sent"]["comments"] == [
        {"id": fix.id, "revision": fix.updated_at, "kind": "fix"},
    ]

    # Answering the ask makes it sendable; sending includes it.
    answered = store.answer_ask(SHA, ask.id, {"choice": "Keep", "by": "Cat"})
    assert store.decision(SHA)["unsent_fixes"] == 1
    sent_again = store.send_media_notes(SHA)
    assert sent_again["unsent_fixes"] == 0
    assert [item["id"] for item in sent_again["notes_sent"]["comments"]] == [ask.id, fix.id]
    assert sent_again["notes_sent"]["comments"][0]["revision"] == answered.updated_at

    # Changing the answer within the same clock second advances updated_at so it is unsent again.
    changed = store.answer_ask(SHA, ask.id, {"choice": "Trim", "by": "Cat"})
    assert changed.updated_at > answered.updated_at
    assert store.decision(SHA)["unsent_fixes"] == 1

    # Marking the ask done removes it from unsent_fixes.
    store.set_comment_done(SHA, ask.id, {"by": "agent"})
    assert store.decision(SHA)["unsent_fixes"] == 0


def test_cli_review_ask_for_video_and_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    data = tmp_path / "data"
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(data))

    video = _make_video(tmp_path / "clip.mp4")
    before = tmp_path / "before.mp4"
    before.write_bytes(b"before-bytes")
    after = tmp_path / "after.m4v"
    after.write_bytes(b"after-bytes")

    # Video ask with range, options, clips, pin, and --json.
    assert main([
        "review", "ask", str(video),
        "--question", "Keep the slower take?",
        "--at", "1.0", "--to", "1.5",
        "--options", "Keep,Use faster take",
        "--before", str(before), "--after", str(after),
        "--pin", "0.4,0.3",
        "--json",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == "c1"
    assert payload["kind"] == "fix" and payload["target"] is None
    assert payload["start_frame"] == 30 and payload["end_frame"] == 45
    assert payload["pin"] == {"x": 0.4, "y": 0.3, "frame": 30, "time_s": 1.0}
    assert payload["ask"] == {
        "options": ["Keep", "Use faster take"],
        "before": {"name": "before.mp4", "sha256": receipt.sha256_file(before)},
        "after": {"name": "after.m4v", "sha256": receipt.sha256_file(after)},
        "answer": None,
        "rev": 0,
        "request_id": None,
    }

    # Plain text output and default options ("Yes,No").
    assert main([
        "review", "ask", str(video), "--question", "Keep intro?", "--at", "0.5",
    ]) == 0
    assert capsys.readouterr().out == "Asked c2 at 0:00.5.\n"
    store = ReviewStore(data)
    video_sha = store.hash_media(video).sha256
    assert store.comments(video_sha)[0].ask["options"] == ["Yes", "No"]

    # Missing --at on a video is refused via _review_error.
    assert main(["review", "ask", str(video), "--question", "Where?", "--json"]) == 2
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "invalid_parameter" and "at" in err["message"]

    # Cover image: --at defaults to 0, --pin pins at frame 0, --to is refused.
    cover = _make_cover(tmp_path / "cover.png")
    assert main([
        "review", "ask", str(cover),
        "--question", "Tighter crop on the title?",
        "--pin", "0.25,0.75",
        "--json",
    ]) == 0
    cover_payload = json.loads(capsys.readouterr().out)
    assert cover_payload["start_frame"] == 0 and cover_payload["start_s"] == 0.0
    assert cover_payload["pin"] == {"x": 0.25, "y": 0.75, "frame": 0, "time_s": 0.0}
    assert cover_payload["ask"]["options"] == ["Yes", "No"]

    assert main(["review", "ask", str(cover), "--question", "Range?", "--to", "1.0"]) == 2
    assert "cover" in capsys.readouterr().err


def test_cli_review_ask_accepts_project_folder_newest_version(
    round_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = tmp_path / "data"
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(data))

    versions = load_versions(round_project)
    newest_sha = versions[-1].media["sha256"]
    older_sha = versions[0].media["sha256"]

    assert main([
        "review", "ask", str(round_project),
        "--question", "Keep the new intro?",
        "--at", "0.5",
        "--options", "Keep,Revert",
        "--json",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == "c1"
    assert payload["ask"]["options"] == ["Keep", "Revert"]

    store = ReviewStore(data)
    assert [comment.id for comment in store.comments(newest_sha)] == ["c1"]
    assert store.comments(older_sha) == []

    # A project folder with no saved versions fails with the versions save hint.
    empty_project = tmp_path / "empty-project"
    empty_project.mkdir()
    (empty_project / "project.json").write_text(
        json.dumps({
            "schema": "yap-studio/project@1",
            "name": "empty",
            "takes": [{"id": "t1", "path": "takes/t1.mp4"}],
        }),
        encoding="utf-8",
    )
    assert main(["review", "ask", str(empty_project), "--question", "Q?", "--at", "0.5"]) == 2
    err = capsys.readouterr().err
    assert "no saved project versions" in err
    assert "Run yap-studio versions save first." in err


def test_server_patch_answer_and_ask_clip_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "render.mp4"
    video.write_bytes(b"main-video-bytes")
    store = ReviewStore(tmp_path / "data", now=lambda: NOW)
    sha = store.hash_media(video).sha256
    media = ReviewMedia(video, video.name, 10.0, Fraction(30), True, "h264", 64, 36)

    clip = tmp_path / "take1.mp4"
    clip_bytes = b"0123456789abcdefghij"
    clip.write_bytes(clip_bytes)

    ask = store.add_ask(
        sha, media.facts(sha), {"text": "Keep this?", "start_frame": 30},
        options=["Keep", "Drop"], before=clip,
    )
    plain = store.add_comment(sha, media.facts(sha), {"text": "Plain fix", "start_frame": 60})

    server, call, thread = _start_server(
        monkeypatch, media, sha, None, store, token="test-token"
    )
    try:
        # PATCH answer stamps at and updates comment.
        status, _, body = call(
            server, "PATCH", f"/api/comments/{ask.id}",
            {"answer": {"choice": "Keep", "by": "Cat"}},
        )
        assert status == 200
        answered = json.loads(body)
        assert answered["ask"]["answer"] == {
            "choice": "Keep", "by": "Cat", "at": "2026-12-10T20:00:00Z",
        }

        # PATCH answer with null clears it.
        status, _, body = call(server, "PATCH", f"/api/comments/{ask.id}", {"answer": None})
        assert status == 200
        assert json.loads(body)["ask"]["answer"] is None

        # Extra field with answer, plain edit of ask, and answering a non-ask are 400.
        status, _, _ = call(
            server, "PATCH", f"/api/comments/{ask.id}",
            {"answer": {"choice": "Keep", "by": "Cat"}, "text": "Nope"},
        )
        assert status == 400

        status, _, body = call(server, "PATCH", f"/api/comments/{ask.id}", {"text": "Edited"})
        assert status == 400
        assert "answer the question instead of editing it" in json.loads(body)["error"]["message"]

        status, _, body = call(
            server, "PATCH", f"/api/comments/{plain.id}",
            {"answer": {"choice": "Keep", "by": "Cat"}},
        )
        assert status == 400
        assert "only a question from the agent" in json.loads(body)["error"]["message"]

        # GET and HEAD /api/ask-clip with full body, Range 206, and query token.
        status, headers, body = call(server, "GET", f"/api/ask-clip?comment={ask.id}&side=before")
        assert status == 200
        assert headers["Content-Type"] == "video/mp4"
        assert headers["Accept-Ranges"] == "bytes"
        assert body == clip_bytes

        status, headers, body = call(
            server, "HEAD", f"/api/ask-clip?comment={ask.id}&side=before"
        )
        assert status == 200 and body == b"" and int(headers["Content-Length"]) == len(clip_bytes)

        status, headers, body = call(
            server, "GET", f"/api/ask-clip?comment={ask.id}&side=before",
            headers={"Range": "bytes=4-9"},
        )
        assert status == 206
        assert headers["Content-Range"] == f"bytes 4-9/{len(clip_bytes)}"
        assert body == clip_bytes[4:10]

        status, _, body = call(
            server, "GET", f"/api/ask-clip?comment={ask.id}&side=before&t=test-token",
            token=None,
        )
        assert status == 200 and body == clip_bytes

        # Auth, 404 not_found, 400 bad side, and 409 media_changed.
        assert call(
            server, "GET", f"/api/ask-clip?comment={ask.id}&side=before", token=None
        )[0] == 403

        for missing_route in (
            f"/api/ask-clip?comment={ask.id}&side=after",
            f"/api/ask-clip?comment={plain.id}&side=before",
            "/api/ask-clip?comment=c99&side=before",
        ):
            status, _, body = call(server, "GET", missing_route)
            assert status == 404 and json.loads(body)["error"]["code"] == "not_found"

        assert call(server, "GET", f"/api/ask-clip?comment={ask.id}&side=other")[0] == 400

        video.write_bytes(b"changed-video-bytes")
        status, _, body = call(server, "GET", f"/api/ask-clip?comment={ask.id}&side=before")
        assert status == 409 and json.loads(body)["error"]["code"] == "media_changed"
    finally:
        _stop_server(server, thread)


def test_series_round_skips_awaiting_asks_and_carries_answered_ask_into_batch(
    round_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ReviewStore(tmp_path / "data", now=lambda: NOW)
    video = version_video([str(round_project)], store, lambda _: [])
    series = video.series
    v1, v2 = series.versions[0], series.versions[1]

    clip_v1 = tmp_path / "v1_before.mp4"
    clip_v1.write_bytes(b"v1-clip-data")
    clip_v2 = tmp_path / "v2_before.webm"
    clip_v2.write_bytes(b"v2-clip-data")

    v1_ask = store.add_ask(
        v1.sha256, v1.media.facts(v1.sha256), {"text": "V1 question?", "start_frame": 3},
        options=["Keep", "Drop"], before=clip_v1,
    )
    v2_ask = store.add_ask(
        v2.sha256, v2.media.facts(v2.sha256), {"text": "Use alternate take?", "start_frame": 15},
        options=["Keep", "Use the other take"], before=clip_v2,
    )
    assert automatic_clarification(v2_ask, "v2", None) is None

    server, call, thread = _start_server(
        monkeypatch, video.media, video.sha256, None, store,
        token="test-token", series=series, send_runner=lambda work: work(),
    )
    try:
        # Selected version lookup on /api/ask-clip serves v1 vs v2 clips.
        status, headers, body = call(
            server, "GET", f"/api/ask-clip?version=1&comment={v1_ask.id}&side=before"
        )
        assert status == 200 and headers["Content-Type"] == "video/mp4" and body == b"v1-clip-data"
        status, headers, body = call(
            server, "GET", f"/api/ask-clip?version=2&comment={v2_ask.id}&side=before"
        )
        assert status == 200 and headers["Content-Type"] == "video/webm" and body == b"v2-clip-data"

        # With only an awaiting ask on v2, sending notes is refused (no drafts).
        assert call(server, "POST", "/api/rounds?version=2", {})[0] == 400

        # A plain fix sends in round n1 while awaiting asks on v1 and v2 stay unsent.
        status, _, body = call(
            server, "POST", "/api/comments?version=2",
            {"text": "Move caption up", "target": "caption", "start_frame": 10},
        )
        assert status == 201
        plain_id = json.loads(body)["id"]

        assert call(server, "POST", "/api/rounds?version=2", {})[0] == 202
        batch_one = load_batch(round_project, "b1")
        assert [item["comment"]["id"] for item in batch_one["items"]] == [plain_id]

        # Answering v2_ask makes it sendable in round n2; batch b2 carries ask + answer.
        status, _, body = call(
            server, "PATCH", f"/api/comments/{v2_ask.id}?version=2",
            {"answer": {"choice": "Use the other take", "by": "Cat"}},
        )
        assert status == 200
        expected_ask = json.loads(body)["ask"]

        assert call(server, "POST", "/api/rounds?version=2", {})[0] == 202
        rounds = store.rounds(series.id)
        assert rounds[-1].status == "sent" and rounds[-1].batch == "b2"

        batch_two = load_batch(round_project, "b2")
        ask_item = next(item for item in batch_two["items"] if item["comment"]["id"] == v2_ask.id)
        assert ask_item["disposition"] == "open"
        assert ask_item["clarification"] is None
        assert ask_item["comment"]["ask"] == expected_ask

        # Once sent in a round, changing the answer is refused (409 / CommentSentError).
        status, _, body = call(
            server, "PATCH", f"/api/comments/{v2_ask.id}?version=2",
            {"answer": {"choice": "Keep", "by": "Cat"}},
        )
        assert status == 409 and json.loads(body)["error"]["code"] == "comment_sent"
        with pytest.raises(CommentSentError):
            store.answer_ask(v2.sha256, v2_ask.id, {"choice": "Keep", "by": "Cat"})
    finally:
        _stop_server(server, thread)


def test_build_batch_skips_unanswered_asks_in_current_export(round_project: Path) -> None:
    unanswered = Comment(
        "c1", "fix", None, "Keep this pause?", 30, None, 1.0, None,
        "2026-12-10T20:00:00Z", "2026-12-10T20:00:00Z",
        ask={"options": ["Keep", "Drop"], "before": None, "after": None, "answer": None,
             "rev": 0, "request_id": None},
    )
    plain_fix = Comment(
        "c2", "fix", "caption", "Move caption up", 60, None, 2.0, None,
        "2026-12-10T20:00:00Z", "2026-12-10T20:00:00Z",
    )
    answered = Comment(
        "c3", "fix", None, "Use alternate take?", 90, None, 3.0, None,
        "2026-12-10T20:00:00Z", "2026-12-10T20:00:01Z",
        ask={
            "options": ["Keep", "Use alternate take"],
            "before": None,
            "after": None,
            "answer": {"choice": "Use alternate take", "by": "Cat", "at": "2026-12-10T20:00:00Z"},
            "rev": 2,
            "request_id": "req-00001",
        },
    )
    export = _export(round_project, [unanswered, plain_fix, answered])

    batch = build_batch(round_project, export)

    assert [item["comment"]["id"] for item in batch["items"]] == [plain_fix.id, answered.id]


def test_ask_answer_rev_conflict_and_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not hasattr(review_model, "normalize_ask_seq")
    store = ReviewStore(tmp_path / "data", now=lambda: NOW)
    facts = _facts()
    ask = store.add_ask(
        SHA,
        facts,
        {"text": "Keep this pause?", "start_frame": 30},
        options=["Keep", "Use the other take"],
    )
    assert ask.ask["rev"] == 0
    assert ask.ask["request_id"] is None
    assert "seq" not in ask.ask

    # Matching base=0 applies, bumps rev to 1, stores request_id, and survives disk + dict reload.
    kept = store.answer_ask(
        SHA, ask.id, {"choice": "Keep", "by": "Cat"}, base=0, request_id="req-00001"
    )
    assert kept.ask["answer"]["choice"] == "Keep"
    assert kept.ask["rev"] == 1
    assert kept.ask["request_id"] == "req-00001"
    assert "seq" not in kept.ask
    reloaded = ReviewStore(store.root).comments(SHA)[0]
    assert reloaded == kept
    assert reloaded.ask["rev"] == 1
    assert reloaded.ask["request_id"] == "req-00001"
    assert "seq" not in reloaded.ask
    assert comment_from_dict(comment_to_dict(kept)) == kept

    # Retrying the same request_id returns the stored comment unchanged with no write or conflict.
    review_file = store.root / "reviews" / f"{SHA}.json"
    before_bytes = review_file.read_bytes()
    retried = store.answer_ask(
        SHA, ask.id, {"choice": "Keep", "by": "Cat"}, base=0, request_id="req-00001"
    )
    assert retried == kept
    assert review_file.read_bytes() == before_bytes

    # A different request_id (or none) with stale base still raises AnswerConflictError.
    for wrong_base, wrong_req in ((0, "req-00002"), (0, None), (2, "req-00002")):
        with pytest.raises(AnswerConflictError) as conflict_err:
            store.answer_ask(
                SHA,
                ask.id,
                {"choice": "Use the other take", "by": "Cat"},
                base=wrong_base,
                request_id=wrong_req,
            )
        assert conflict_err.value.code == "answer_conflict"
        assert conflict_err.value.comment == kept
        assert str(conflict_err.value) == "Answered on another device: Keep."
        assert review_file.read_bytes() == before_bytes
        assert ReviewStore(store.root).comments(SHA)[0] == kept

    # Clearing with matching base=1 and no request_id applies, bumps rev to 2, clears request_id.
    cleared = store.answer_ask(SHA, ask.id, None, base=1)
    assert cleared.ask["answer"] is None
    assert cleared.ask["rev"] == 2
    assert cleared.ask["request_id"] is None

    # Base mismatch against cleared ask carries the cleared conflict message and writes nothing.
    cleared_bytes = review_file.read_bytes()
    with pytest.raises(AnswerConflictError) as cleared_conflict:
        store.answer_ask(SHA, ask.id, {"choice": "Keep", "by": "Cat"}, base=1)
    assert cleared_conflict.value.code == "answer_conflict"
    assert cleared_conflict.value.comment == cleared
    assert str(cleared_conflict.value) == "The answer was cleared on another device."
    assert review_file.read_bytes() == cleared_bytes

    # A later answer with the right base=2 applies and bumps rev to 3.
    chosen = store.answer_ask(SHA, ask.id, {"choice": "Use the other take", "by": "Cat"}, base=2)
    assert chosen.ask["answer"]["choice"] == "Use the other take"
    assert chosen.ask["rev"] == 3

    # Negative ints, bools, and non-ints are refused for base; invalid request_id is refused.
    for bad_base in (-1, True, False, 1.5, "0"):
        with pytest.raises(ValidationError):
            store.answer_ask(SHA, ask.id, {"choice": "Keep", "by": "Cat"}, base=bad_base)
    for bad_req in ("", "x", "a" * 65, "../a", 5, True):
        with pytest.raises(ValidationError):
            store.answer_ask(SHA, ask.id, {"choice": "Keep", "by": "Cat"}, request_id=bad_req)

    # A request without base still applies and increments rev.
    unbased = store.answer_ask(SHA, ask.id, {"choice": "Keep", "by": "Cat"})
    assert unbased.ask["answer"]["choice"] == "Keep"
    assert unbased.ask["rev"] == 4
    assert unbased.updated_at > chosen.updated_at

    # Server PATCH checks base, returns 409 answer_conflict with current comment, and rejects bad.
    video = tmp_path / "render.mp4"
    video.write_bytes(b"main-video-bytes")
    server_store = ReviewStore(tmp_path / "server-data", now=lambda: NOW)
    sha = server_store.hash_media(video).sha256
    media = ReviewMedia(video, video.name, 10.0, Fraction(30), True, "h264", 64, 36)
    server_ask = server_store.add_ask(
        sha,
        media.facts(sha),
        {"text": "Keep this take?", "start_frame": 30},
        options=["Keep", "Use the other take"],
    )

    server, call, thread = _start_server(
        monkeypatch, media, sha, None, server_store, token="test-token"
    )
    try:
        status, _, body = call(
            server, "PATCH", f"/api/comments/{server_ask.id}",
            {"answer": {"choice": "Keep", "by": "Cat"}, "base": 0, "request_id": "req-00001"},
        )
        assert status == 200
        first = json.loads(body)
        assert first["ask"]["answer"]["choice"] == "Keep"
        assert first["ask"]["rev"] == 1
        assert first["ask"]["request_id"] == "req-00001"
        assert "seq" not in first["ask"]

        # Duplicate PATCH with same request_id and stale base returns 200 with current comment.
        status, _, body = call(
            server, "PATCH", f"/api/comments/{server_ask.id}",
            {"answer": {"choice": "Keep", "by": "Cat"}, "base": 0, "request_id": "req-00001"},
        )
        assert status == 200
        assert json.loads(body) == first
        assert server_store.comments(sha)[0].ask["rev"] == 1

        for wrong_base in (0, 2):
            status, _, body = call(
                server, "PATCH", f"/api/comments/{server_ask.id}",
                {
                    "answer": {"choice": "Use the other take", "by": "Cat"},
                    "base": wrong_base,
                    "request_id": "req-00002",
                },
            )
            assert status == 409
            conflict_body = json.loads(body)
            assert conflict_body["error"]["code"] == "answer_conflict"
            assert conflict_body["error"]["message"] == "Answered on another device: Keep."
            assert conflict_body["comment"] == first
            assert server_store.comments(sha)[0].ask["rev"] == 1
            assert server_store.comments(sha)[0].ask["answer"]["choice"] == "Keep"

        # Matching base=1 applies and moves rev to 2.
        status, _, body = call(
            server, "PATCH", f"/api/comments/{server_ask.id}",
            {"answer": {"choice": "Use the other take", "by": "Cat"}, "base": 1},
        )
        assert status == 200
        second = json.loads(body)
        assert second["ask"]["answer"]["choice"] == "Use the other take"
        assert second["ask"]["rev"] == 2

        # No-base PATCH applies and bumps rev to 3.
        status, _, body = call(
            server, "PATCH", f"/api/comments/{server_ask.id}",
            {"answer": None},
        )
        assert status == 200
        cleared_reply = json.loads(body)
        assert cleared_reply["ask"]["answer"] is None
        assert cleared_reply["ask"]["rev"] == 3

        # Stale base against cleared ask returns 409 with cleared message and current comment.
        status, _, body = call(
            server, "PATCH", f"/api/comments/{server_ask.id}",
            {"answer": {"choice": "Keep", "by": "Cat"}, "base": 2},
        )
        assert status == 409
        cleared_conflict_body = json.loads(body)
        assert cleared_conflict_body["error"]["code"] == "answer_conflict"
        assert cleared_conflict_body["error"]["message"] == (
            "The answer was cleared on another device."
        )
        assert cleared_conflict_body["comment"] == cleared_reply

        for bad_payload in (
            {"answer": {"choice": "Keep", "by": "Cat"}, "base": None},
            {"answer": {"choice": "Keep", "by": "Cat"}, "base": -1},
            {"answer": {"choice": "Keep", "by": "Cat"}, "base": True},
            {"answer": {"choice": "Keep", "by": "Cat"}, "base": False},
            {"answer": {"choice": "Keep", "by": "Cat"}, "base": "0"},
            {"answer": {"choice": "Keep", "by": "Cat"}, "request_id": None},
            {"answer": {"choice": "Keep", "by": "Cat"}, "request_id": "x"},
            {"answer": {"choice": "Keep", "by": "Cat"}, "request_id": 5},
            {"answer": {"choice": "Keep", "by": "Cat"}, "request_id": "../a"},
            {"answer": {"choice": "Keep", "by": "Cat"}, "seq": 5},
            {"answer": {"choice": "Keep", "by": "Cat"}, "base": 3, "extra": 1},
            {"base": 3},
            {"request_id": "req-00001"},
        ):
            status, _, _ = call(server, "PATCH", f"/api/comments/{server_ask.id}", bad_payload)
            assert status == 400
    finally:
        _stop_server(server, thread)


def test_ask_answer_retry_same_request_id_succeeds_after_send_lock(
    round_project: Path, tmp_path: Path,
) -> None:
    store = ReviewStore(tmp_path / "data", now=lambda: NOW)
    video = version_video([str(round_project)], store, lambda _: [])
    series = video.series
    v2 = series.versions[1]
    ask = store.add_ask(
        v2.sha256,
        v2.media.facts(v2.sha256),
        {"text": "Keep this take?", "start_frame": 15},
        options=["Keep", "Use the other take"],
    )
    answered = store.answer_ask(
        v2.sha256, ask.id, {"choice": "Keep", "by": "Cat"}, base=0, request_id="req-send-1"
    )
    sent_round = store.start_round(series.id, 2, [answered])

    # While sending, retrying the already-applied request_id returns the stored comment.
    assert store.answer_ask(
        v2.sha256, ask.id, {"choice": "Keep", "by": "Cat"}, base=0, request_id="req-send-1"
    ) == answered
    with pytest.raises(CommentSentError):
        store.answer_ask(
            v2.sha256,
            ask.id,
            {"choice": "Use the other take", "by": "Cat"},
            base=1,
            request_id="req-send-2",
        )

    # Once sent, the same request_id still succeeds while a new request_id is refused by the lock.
    store.update_round(series.id, sent_round.id, status="sent", batch="b1")
    assert store.answer_ask(
        v2.sha256, ask.id, {"choice": "Keep", "by": "Cat"}, base=0, request_id="req-send-1"
    ) == answered
    with pytest.raises(CommentSentError):
        store.answer_ask(
            v2.sha256,
            ask.id,
            {"choice": "Use the other take", "by": "Cat"},
            base=1,
            request_id="req-send-2",
        )
