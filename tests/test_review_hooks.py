from __future__ import annotations

import json
import os
import selectors
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from yap_studio.cli import main
from yap_studio.errors import ValidationError
from yap_studio.review import hooks
from yap_studio.review.store import ReviewStore

SHA = "a" * 64
APPROVED = "2026-12-09T19:20:01Z"
LATER = "2026-12-09T19:20:02Z"


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    temporary.replace(path)


def _decision(root: Path, *, approved: str | None = None, notes: bool = False,
              scrap: bool = False, sha: str = SHA) -> None:
    document = {
        "schema": "yap-studio/review-decision@1", "sha256": sha,
        "approved": {"approved_at": approved, "reviewer": "Lee"} if approved else None,
        "notes_sent": {
            "sent_at": LATER,
            "comments": [{"id": f"c{i}", "revision": APPROVED, "kind": kind}
                         for i, kind in enumerate(("fix", "keep", "fix"), 1)],
        } if notes else None,
    }
    if scrap:
        document["scrapped"] = {"scrapped_at": LATER, "reviewer": "Lee"}
    _write(root / "decisions" / f"{sha}.json", document)


def _config(root: Path, **targets) -> None:
    _write(root / "hooks.json", {"on_decision": targets})


def _state(root: Path) -> dict:
    return json.loads((root / "hooks-state.json").read_text(encoding="utf-8"))


def _calls(root: Path) -> list[dict]:
    log = root / "calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


@pytest.fixture
def command(tmp_path, monkeypatch):
    monkeypatch.setenv("HOOK_TEST_PARENT", "inherited")
    script = tmp_path / "receive.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "root = Path(__file__).parent\n"
        "keys = ('YAP_DECISION', 'YAP_SHA', 'YAP_TITLE', 'YAP_PATH',\n"
        "        'YAP_STUDIO_DATA_DIR', 'HOOK_TEST_PARENT')\n"
        "call = {'event': json.load(sys.stdin), 'env': {key: os.environ[key] for key in keys},\n"
        "        'args': sys.argv[1:]}\n"
        "with (root / 'calls.jsonl').open('a') as stream:\n"
        "    print(json.dumps(call), file=stream)\n"
        "code = int((root / 'exit-code').read_text())\n"
        "if code:\n"
        "    print('x' * 350 + '\\nreceiver failed', file=sys.stderr)\n"
        "sys.exit(code)\n",
        encoding="utf-8",
    )
    (tmp_path / "exit-code").write_text("0")
    argv = [sys.executable, str(script), "argument with spaces; $HOME"]
    _config(tmp_path, command=argv)
    return argv


def test_first_run_seeds_existing_decisions(tmp_path, command):
    _decision(tmp_path, approved=APPROVED, notes=True)
    assert hooks.watch(tmp_path, once=True) == 0
    assert _state(tmp_path)["seen"] == {SHA: {"approved": APPROVED, "notes": LATER}}
    assert _state(tmp_path)["pending"] == []
    assert _calls(tmp_path) == []


def test_cli_delivers_full_approval_once_and_shows_counts(tmp_path, command, capsys, monkeypatch):
    args = ["hooks", "watch", "--once", "--data-dir", str(tmp_path)]
    assert main(args) == 0
    newest = str(tmp_path / "Newest Cut é.mp4")
    _write(tmp_path / "media-index.json", {
        "schema": "yap-studio/media-index@1",
        "entries": {
            newest: {"sha256": SHA, "mtime_ns": 12},
            str(tmp_path / "Older.mp4"): {"sha256": SHA, "mtime_ns": 2},
        },
    })
    _decision(tmp_path, approved=APPROVED)
    assert main(args) == 0
    assert main(args) == 0
    assert _calls(tmp_path) == [{
        "event": {
            "schema": "yap-studio/decision-event@1", "id": f"{SHA}:approved:{APPROVED}",
            "sha": SHA, "title": "Newest Cut é", "decision": "approved", "path": newest,
            "at": APPROVED, "reviewer": "Lee", "fixes": None, "media": "video",
        },
        "env": {"YAP_DECISION": "approved", "YAP_SHA": SHA, "YAP_TITLE": "Newest Cut é",
                "YAP_PATH": newest, "YAP_STUDIO_DATA_DIR": str(tmp_path.resolve()),
                "HOOK_TEST_PARENT": "inherited"},
        "args": ["argument with spaces; $HOME"],
    }]
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(tmp_path))
    assert main(["hooks", "show"]) == 0
    output = capsys.readouterr()
    path, _, rest = output.out.partition("\n")
    config, _, counts = rest.partition("\nSeen shas: ")
    assert path == str(tmp_path / "hooks.json")
    assert json.loads(config) == {"on_decision": {"command": command}}
    assert counts == "1\nPending deliveries: 0\n"
    assert len(output.err.splitlines()) == 1
    assert f"DELIVERED command approved {SHA[:12]} Newest Cut é" in output.err


@pytest.mark.parametrize("suffix", [".png", ".JPG", ".jpeg", ".webp", ".mp4"])
def test_cover_decision_event_media(tmp_path, command, suffix):
    hooks.watch(tmp_path, once=True)
    name = str(tmp_path / f"option{suffix}")
    _write(tmp_path / "media-index.json", {
        "schema": "yap-studio/media-index@1",
        "entries": {name: {"sha256": SHA, "mtime_ns": 1}},
    })
    _decision(tmp_path, approved=APPROVED, notes=True)
    hooks.watch(tmp_path, once=True)
    calls = _calls(tmp_path)
    assert len(calls) == 2
    assert all(call["event"]["media"] == ("video" if suffix == ".mp4" else "cover")
               for call in calls)


def test_notes_count_fixes_and_use_fallback_title(tmp_path, command):
    hooks.watch(tmp_path, once=True)
    _decision(tmp_path, notes=True)
    hooks.watch(tmp_path, once=True)
    call, = _calls(tmp_path)
    assert call["event"] == {
        "schema": "yap-studio/decision-event@1", "id": f"{SHA}:notes:{LATER}",
        "sha": SHA, "title": SHA[:12], "decision": "notes", "path": None, "at": LATER,
        "reviewer": None, "fixes": 2, "media": "video",
    }
    assert call["env"]["YAP_PATH"] == ""


@pytest.mark.parametrize("approved_at", [LATER, "2026-12-09T19:20:03Z"], ids=["tied", "later"])
def test_new_decisions_deliver_in_time_order_across_files(
    tmp_path, command, approved_at, monkeypatch,
):
    args = ["hooks", "watch", "--once", "--data-dir", str(tmp_path)]
    assert main(args) == 0

    older_sha = "b" * 64
    _decision(tmp_path, approved=approved_at, notes=True)
    _decision(tmp_path, approved=APPROVED, sha=older_sha)
    iterdir = Path.iterdir

    def newer_file_first(directory):
        entries = iterdir(directory)
        return iter(sorted(entries)) if directory == tmp_path / "decisions" else entries

    monkeypatch.setattr(Path, "iterdir", newer_file_first)
    assert main(args) == 0

    assert [call["event"]["id"] for call in _calls(tmp_path)] == [
        f"{older_sha}:approved:{APPROVED}", f"{SHA}:notes:{LATER}", f"{SHA}:approved:{approved_at}",
    ]


def test_reapproval_clear_scrap_and_deleted_file(tmp_path, command):
    hooks.watch(tmp_path, once=True)
    for decision in ({"approved": APPROVED}, {}, {"scrap": True}, {"approved": LATER}):
        _decision(tmp_path, **decision)
        hooks.watch(tmp_path, once=True)
    (tmp_path / "decisions" / f"{SHA}.json").unlink()
    hooks.watch(tmp_path, once=True)
    assert _state(tmp_path)["seen"] == {}
    assert [call["event"]["id"] for call in _calls(tmp_path)] == [
        f"{SHA}:approved:{APPROVED}", f"{SHA}:approved:{LATER}",
    ]


def test_partial_files_are_retried_but_unchanged_valid_files_are_not_reread(
    tmp_path, command, monkeypatch,
):
    watcher = hooks._Watcher(tmp_path, {"command": command}, time.time)
    watcher.scan()
    invalid = tmp_path / "decisions" / f"{SHA}.json"
    invalid.parent.mkdir()
    invalid.write_text("{")
    (invalid.parent / f"{'F' * 64}.json").write_text("{")
    decisions_read = []
    read = watcher.store._decision

    def track(sha):
        decisions_read.append(sha)
        return read(sha)

    monkeypatch.setattr(watcher.store, "_decision", track)
    watcher.scan()
    watcher.scan()
    assert decisions_read == [SHA, SHA]
    assert watcher.seen == {}
    _decision(tmp_path, approved=APPROVED)
    watcher.scan()
    watcher.scan()
    assert decisions_read == [SHA, SHA, SHA]
    assert len(watcher.pending) == 1


def test_command_failure_persists_and_retries_after_backoff(tmp_path, command, capsys):
    hooks.watch(tmp_path, once=True)
    _decision(tmp_path, approved=APPROVED)
    (tmp_path / "exit-code").write_text("7")
    assert hooks.watch(tmp_path, once=True, clock=lambda: 1000) == 0
    pending, = _state(tmp_path)["pending"]
    assert (pending["target"], pending["attempts"], pending["first_at"], pending["next_at"]) == (
        "command", 1, 1000, 1015,
    )
    assert pending["last_error"].endswith("receiver failed")
    assert len(pending["last_error"]) < 320
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    assert "FAILED command approved" in lines[0] and "retry in 15s" in lines[0]
    assert main(["hooks", "show", "--data-dir", str(tmp_path)]) == 0
    assert "Pending deliveries: 1" in capsys.readouterr().out
    (tmp_path / "exit-code").write_text("0")
    hooks.watch(tmp_path, once=True, clock=lambda: 1014)
    assert len(_calls(tmp_path)) == 1
    hooks.watch(tmp_path, once=True, clock=lambda: 1015)
    hooks.watch(tmp_path, once=True, clock=lambda: 1030)
    assert _state(tmp_path)["pending"] == []
    assert [call["event"] for call in _calls(tmp_path)] == [pending["event"]] * 2
    assert "DELIVERED command approved" in capsys.readouterr().err


def test_backoff_caps_and_gives_up_after_a_day(tmp_path, command, capsys):
    hooks.watch(tmp_path, once=True)
    _decision(tmp_path, approved=APPROVED)
    (tmp_path / "exit-code").write_text("7")
    now = 1000
    for attempts, delay in enumerate((15, 30, 60, 120, 120), 1):
        hooks.watch(tmp_path, once=True, clock=lambda now=now: now)
        pending, = _state(tmp_path)["pending"]
        assert (pending["attempts"], pending["first_at"], pending["next_at"]) == (
            attempts, 1000, now + delay,
        )
        now += delay
    hooks.watch(tmp_path, once=True, clock=lambda: 1000 + 86400)
    assert len(_calls(tmp_path)) == 5
    assert _state(tmp_path)["pending"] == []
    assert "GAVE_UP command approved" in capsys.readouterr().err


def test_loopback_webhook_retries_independently(tmp_path, command, monkeypatch):
    received = []
    status = 302

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers["Content-Type"], json.loads(payload)))
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "/redirected")
            self.end_headers()

        def log_message(self, *args):
            pass

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    with HTTPServer(("127.0.0.1", 0), Receiver) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            _config(tmp_path, command=command, webhook=f"http://127.0.0.1:{server.server_port}/yap")
            hooks.watch(tmp_path, once=True)
            _decision(tmp_path, approved=APPROVED)
            hooks.watch(tmp_path, once=True, clock=lambda: 1000)
            pending, = _state(tmp_path)["pending"]
            assert pending["target"] == "webhook" and pending["next_at"] == 1015
            assert "302" in pending["last_error"]
            call, = _calls(tmp_path)
            assert received == [("/yap", "application/json", call["event"])]
            status = 204
            hooks.watch(tmp_path, once=True, clock=lambda: 1015)
            assert _state(tmp_path)["pending"] == []
            assert _calls(tmp_path) == [call]
            assert received == [("/yap", "application/json", call["event"])] * 2
        finally:
            server.shutdown()
            thread.join(timeout=1)
    assert not thread.is_alive()


@pytest.mark.parametrize(("config", "message"), [
    ({"webhook": "https://example.com/yap"}, "local webhook only"),
    ({"webhook": "http://127.0.0.1.example.com"}, "local webhook only"),
    ({"webhook": "file://localhost/yap"}, "local webhook only"),
    ({"webhook": "http://127.256.0.1"}, "local webhook only"),
    ({}, "requires a command or webhook"),
    ({"command": []}, "non-empty argv list"),
    ({"command": "echo hello"}, "non-empty argv list"),
    ({"command": ["echo", 1]}, "non-empty argv list"),
    ({"command": ["echo", "hi"], "timeout_s": 0}, "positive integer"),
    ({"command": ["echo", "hi"], "timeout_s": -1}, "positive integer"),
    ({"command": ["echo", "hi"], "timeout_s": True}, "positive integer"),
    ({"command": ["echo", "hi"], "timeout_s": "60"}, "positive integer"),
])
def test_invalid_config(tmp_path, config, message):
    _config(tmp_path, **config)
    with pytest.raises(ValidationError, match=message) as error:
        hooks.watch(tmp_path, once=True)
    assert str(tmp_path / "hooks.json") in str(error.value)
    assert not (tmp_path / "hooks-state.json").exists()


@pytest.mark.parametrize("url", ["http://localhost", "https://[::1]:8799/yap",
                                 "http://::1/yap", "http://127.25.2.3:1234/yap"])
def test_allowed_loopback_config(tmp_path, url):
    _config(tmp_path, webhook=url)
    assert hooks.watch(tmp_path, once=True) == 0


def test_command_timeout_s_used_and_reported(tmp_path, monkeypatch):
    _config(tmp_path, command=["echo", "hi"], timeout_s=600)
    hooks.watch(tmp_path, once=True)
    _decision(tmp_path, approved=APPROVED)
    seen = []

    def fake_run(argv, **kwargs):
        seen.append(kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(hooks.subprocess, "run", fake_run)
    assert hooks.watch(tmp_path, once=True, clock=lambda: 1000) == 0
    assert seen == [600]
    assert _state(tmp_path)["pending"] == []

    _decision(tmp_path, approved=LATER)

    def fake_timeout(argv, **kwargs):
        seen.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"], stderr=b"still uploading")

    monkeypatch.setattr(hooks.subprocess, "run", fake_timeout)
    assert hooks.watch(tmp_path, once=True, clock=lambda: 1001) == 0
    assert seen == [600, 600]
    pending, = _state(tmp_path)["pending"]
    assert pending["last_error"] == "timed out after 600s: still uploading"


def test_cli_missing_config_names_where_to_create_it(tmp_path, capsys):
    assert main(["hooks", "watch", "--once", "--data-dir", str(tmp_path)]) != 0
    error = capsys.readouterr().err
    assert "create this file" in error
    assert str(tmp_path / "hooks.json") in error


@pytest.mark.skipif(os.name == "nt", reason="flock is POSIX only")
def test_second_watcher_exits_73(tmp_path, command, capsys):
    import fcntl

    with (tmp_path / "hooks.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert main(["hooks", "watch", "--once", "--data-dir", str(tmp_path)]) == 73
    assert "another hooks watcher holds" in capsys.readouterr().err
    assert not (tmp_path / "hooks-state.json").exists()


def test_command_receives_watcher_data_dir_overriding_parent_env(tmp_path, command, monkeypatch):
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(tmp_path / "other-store"))
    args = ["hooks", "watch", "--once", "--data-dir", str(tmp_path)]
    assert main(args) == 0
    _decision(tmp_path, approved=APPROVED)
    assert main(args) == 0
    _decision(tmp_path, approved=LATER)
    assert hooks.watch(tmp_path, once=True) == 0
    calls = _calls(tmp_path)
    assert len(calls) == 2
    assert all(call["env"]["YAP_STUDIO_DATA_DIR"] == str(tmp_path.resolve()) for call in calls)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS kqueue integration")
def test_darwin_watch_wakes_on_decisions_and_stops_cleanly(tmp_path, command):
    hooks.watch(tmp_path, once=True)
    timestamps = (APPROVED, LATER, "2026-12-09T19:20:03Z", "2026-12-09T19:20:04Z")
    ReviewStore(tmp_path, now=lambda: datetime.fromisoformat(APPROVED)).approve_media(SHA)
    deadline = time.monotonic() + 5
    with subprocess.Popen(
        [sys.executable, "-m", "yap_studio", "hooks", "watch", "--data-dir", str(tmp_path)],
        stderr=subprocess.PIPE,
    ) as process, selectors.DefaultSelector() as ready:
        ready.register(process.stderr, selectors.EVENT_READ)
        try:
            for index, at in enumerate(timestamps, 1):
                if index == 3:
                    directory = tmp_path / "decisions"
                    directory.rename(tmp_path / "old-decisions")
                if index > 1:
                    store = ReviewStore(tmp_path, now=lambda at=at: datetime.fromisoformat(at))
                    store.approve_media(SHA)
                assert ready.select(max(0, deadline - time.monotonic())), "watcher did not wake"
                assert b"DELIVERED command approved" in process.stderr.readline()
                assert _calls(tmp_path)[index - 1]["event"]["at"] == at
            process.terminate()
            assert process.wait(timeout=max(0, deadline - time.monotonic())) == 0
        finally:
            if process.poll() is None:
                process.kill()


def test_approval_event_includes_cover_choice(tmp_path, command):
    assert hooks.watch(tmp_path, once=True) == 0
    choice = {"look": "a", "look_label": "Bold boxes", "words": None,
              "lines": ["Typed", "headline"], "png": str(tmp_path / "pick.png"),
              "square": str(tmp_path / "pick-square.png")}
    ReviewStore(tmp_path).approve_media(SHA, cover_choice=choice)
    assert hooks.watch(tmp_path, once=True) == 0
    assert _calls(tmp_path)[0]["event"]["cover_choice"] == choice
