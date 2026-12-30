"""Stable review tokens (--token-file / detached reuse) and --keep launchd persistence (#199)."""

from __future__ import annotations

import http.client
import json
import os
import plistlib
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from yap_studio import background
from yap_studio.cli import main

ROOT = Path(__file__).parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _make_video(path: Path, hue: int = 0) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is not installed")
    args = [
        ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "testsrc2=size=64x36:rate=30000/1001", "-t", "1",
    ]
    if hue:
        args.extend(["-vf", f"hue=h={hue}"])
    args.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(path)])
    subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, timeout=30, check=True)
    return path


@pytest.fixture
def review_env(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["YAP_STUDIO_DATA_DIR"] = str(tmp_path / "data")
    return env


def _run_review(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "yap_studio", "review", *args], cwd=ROOT, env=env,
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False,
    )


def _get_status(url: str) -> int:
    parsed = urlsplit(url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    try:
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        conn.request("GET", path)
        return conn.getresponse().status
    finally:
        conn.close()


def _cleanup(env: dict[str, str]) -> None:
    detached = Path(env["YAP_STUDIO_DATA_DIR"]) / "detached"
    if not detached.exists():
        return
    for path in detached.glob("review-*.json"):
        try:
            pid = json.loads(path.read_text()).get("pid")
            if isinstance(pid, int) and pid > 0:
                os.kill(pid, signal.SIGKILL)
        except (OSError, ValueError):
            pass


@pytest.mark.e2e
def test_token_file_preserves_list_and_video_urls_across_relaunch_and_addition(
    tmp_path: Path, review_env: dict[str, str],
) -> None:
    a = _make_video(tmp_path / "a.mp4", hue=0)
    b = _make_video(tmp_path / "b.mp4", hue=90)
    c = _make_video(tmp_path / "c.mp4", hue=180)
    token_file = tmp_path / "tokens.json"
    port = _free_port()
    try:
        first = _run_review(
            review_env, str(a), str(b), "--port", str(port),
            "--token-file", str(token_file), "--detach", "--no-open", "--json",
        )
        assert first.returncode == 0, first.stderr
        doc1 = json.loads(first.stdout)
        assert doc1["list"] is not None
        assert _get_status(doc1["list"]) == 200
        assert _get_status(doc1["videos"][0]["url"]) == 200
        assert token_file.stat().st_mode & 0o777 == 0o600

        # Simulate crash / reboot (SIGKILL leaves stale record behind).
        os.kill(doc1["detached"]["pid"], signal.SIGKILL)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(doc1["detached"]["pid"], 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)

        second = _run_review(
            review_env, str(a), str(b), "--port", str(port),
            "--token-file", str(token_file), "--detach", "--no-open", "--json",
        )
        assert second.returncode == 0, second.stderr
        doc2 = json.loads(second.stdout)
        assert doc2["list"] == doc1["list"]
        assert [v["url"] for v in doc2["videos"]] == [v["url"] for v in doc1["videos"]]
        assert _get_status(doc1["list"]) == 200
        assert _get_status(doc1["videos"][1]["url"]) == 200

        # Adding a 3rd video preserves existing list and video tokens.
        third = _run_review(
            review_env, str(a), str(b), str(c), "--port", str(port),
            "--token-file", str(token_file), "--detach", "--no-open", "--json",
        )
        assert third.returncode == 0, third.stderr
        doc3 = json.loads(third.stdout)
        assert doc3["list"] == doc1["list"]
        assert doc3["videos"][0]["url"] == doc1["videos"][0]["url"]
        assert doc3["videos"][1]["url"] == doc1["videos"][1]["url"]
        assert _get_status(doc3["videos"][2]["url"]) == 200
        assert _run_review(review_env, "--stop").returncode == 0
        # Explicit --token-file is preserved on --stop.
        assert token_file.is_file()
    finally:
        _cleanup(review_env)


@pytest.mark.e2e
@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM], ids=["crash", "clean-reboot"])
def test_detached_relaunch_on_same_port_and_media_reuses_tokens_automatically(
    tmp_path: Path, review_env: dict[str, str], sig: signal.Signals,
) -> None:
    a = _make_video(tmp_path / "a.mp4", hue=0)
    b = _make_video(tmp_path / "b.mp4", hue=120)
    port = _free_port()
    args = (str(a), str(b), "--port", str(port), "--detach", "--no-open", "--json")
    try:
        first = _run_review(review_env, *args)
        assert first.returncode == 0, first.stderr
        doc1 = json.loads(first.stdout)
        pid1 = doc1["detached"]["pid"]
        assert _get_status(doc1["list"]) == 200

        os.kill(pid1, sig)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                os.kill(pid1, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)

        second = _run_review(review_env, *args)
        assert second.returncode == 0, second.stderr
        doc2 = json.loads(second.stdout)
        assert doc2["list"] == doc1["list"]
        assert [v["url"] for v in doc2["videos"]] == [v["url"] for v in doc1["videos"]]
        assert _get_status(doc1["list"]) == 200
        # Tokens must never appear in saved command argv.
        list_tok = parse_qs(urlsplit(doc1["list"]).query)["t"][0]
        detached_dir = Path(review_env["YAP_STUDIO_DATA_DIR"]) / "detached"
        [record_path] = list(detached_dir.glob("review-*.json"))
        saved = json.loads(record_path.read_text())
        assert all(list_tok not in part for part in saved["command"])
        assert _run_review(review_env, "--stop").returncode == 0
    finally:
        _cleanup(review_env)


def test_token_file_rejects_symlink_directory_and_corrupt_content(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    clip = _make_video(tmp_path / "clip.mp4")

    real = tmp_path / "real.json"
    real.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    assert main(["review", str(clip), "--token-file", str(link), "--no-open", "--json"]) == 2
    assert "symlink" in capsys.readouterr().err.lower()

    folder = tmp_path / "dir"
    folder.mkdir()
    assert main(["review", str(clip), "--token-file", str(folder), "--no-open", "--json"]) == 2
    assert "error" in capsys.readouterr().err.lower()

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text(
        json.dumps({"schema": "yap-studio/review-tokens@1", "list": "short", "videos": {}})
    )
    assert main(["review", str(clip), "--token-file", str(corrupt), "--no-open", "--json"]) == 2
    assert "token" in capsys.readouterr().err.lower()


def test_keep_and_token_file_cli_validation(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from yap_studio.review import keep

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    assert main(["review", "--stop", "--keep", "--json"]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "invalid_parameter"

    assert main(["review", "--stop", "--token-file", str(tmp_path / "t.json"), "--json"]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "invalid_parameter"

    monkeypatch.setattr(keep, "supported", lambda: False)
    assert main(["review", str(tmp_path / "a.mp4"), "--keep", "--json"]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "keep_unsupported"


def test_keep_installs_launchd_plist_and_stop_unloads_and_cleans_up(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from yap_studio.review import keep

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    agents_dir = tmp_path / "LaunchAgents"
    agents_dir.mkdir()
    monkeypatch.setattr(keep, "supported", lambda: True)
    monkeypatch.setattr(keep, "launch_agents_dir", lambda: agents_dir)

    clip_a = _make_video(tmp_path / "a.mp4", hue=0)
    clip_b = _make_video(tmp_path / "b.mp4", hue=60)
    token_file = tmp_path / "my-tokens.json"

    launchctl_calls: list[list[str]] = []

    def fake_launchctl(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        launchctl_calls.append(argv)
        if argv[1] == "bootstrap":
            plist_file = Path(argv[-1])
            plist_data = plistlib.loads(plist_file.read_bytes())
            spec_file = Path(plist_data["ProgramArguments"][-1])
            spec = json.loads(spec_file.read_text())
            record_file = Path(spec["record"])
            doc = {
                "list": "http://127.0.0.1:52916/?t=" + "A" * 32,
                "videos": [
                    {
                        "name": "a.mp4",
                        "sha256": "1" * 64,
                        "url": "http://127.0.0.1:52916/v/1/?t=" + "B" * 32,
                    },
                    {
                        "name": "b.mp4",
                        "sha256": "2" * 64,
                        "url": "http://127.0.0.1:52916/v/2/?t=" + "C" * 32,
                    },
                ],
            }
            background.write_json(record_file, {
                "pid": 42424,
                "media": spec["media"],
                "versions": False,
                "command": spec["command"],
                "log": spec["log"],
                "started_at": "2099-01-01T00:00:00+00:00",
                "document": doc,
                "keep_label": spec["label"],
            })
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(keep, "_run_launchctl", fake_launchctl)
    monkeypatch.setattr(background, "command_matches", lambda _pid, _path: False)

    rc = main([
        "review", str(clip_a), str(clip_b), "--port", "52916",
        "--token-file", str(token_file), "--detach", "--keep", "--no-open", "--json",
    ])
    assert rc == 0, capsys.readouterr().err
    out = json.loads(capsys.readouterr().out)
    assert out["detached"]["kept"] is True
    label = out["detached"]["label"]
    plist_file = Path(out["detached"]["plist"])
    assert plist_file.parent == agents_dir
    assert plist_file.is_file()
    plist_data = plistlib.loads(plist_file.read_bytes())
    assert plist_data["Label"] == label
    assert plist_data["RunAtLoad"] is True
    assert plist_data["KeepAlive"] is True
    assert "--keep-supervise" in plist_data["ProgramArguments"]
    # Secrets must never appear in plist arguments.
    assert "A" * 32 not in json.dumps(plist_data)
    assert any(call[:2] == ["launchctl", "bootstrap"] for call in launchctl_calls)

    spec_file = keep.spec_path(label)
    assert spec_file.is_file()
    assert spec_file.stat().st_mode & 0o777 == 0o600

    # Stop unloads the LaunchAgent and removes plist + spec, preserving explicit token_file.
    token_file.write_text(json.dumps({
        "schema": "yap-studio/review-tokens@1", "list": "A" * 32, "videos": {},
    }))
    launchctl_calls.clear()

    def fake_launchctl_bootout_deletes_record(
        argv: list[str], **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        launchctl_calls.append(argv)
        if argv[1] == "bootout":
            for rec in (Path(review_env["YAP_STUDIO_DATA_DIR"]) / "detached").glob(
                "review-keep-*.json"
            ):
                rec.unlink(missing_ok=True)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(keep, "_run_launchctl", fake_launchctl_bootout_deletes_record)
    assert main(["review", "--stop", "--json"]) == 0
    stop_out = json.loads(capsys.readouterr().out)
    assert stop_out["stopped"] == [{
        "pid": 42424,
        "url": "http://127.0.0.1:52916/?t=" + "A" * 32,
        "label": label,
    }]
    assert any(call[:2] == ["launchctl", "bootout"] for call in launchctl_calls)
    assert not plist_file.exists()
    assert not spec_file.exists()
    assert token_file.is_file()


def test_keep_supervisor_restarts_wedged_child_with_same_tokens(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yap_studio.review import keep

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    spec_file = tmp_path / "spec.json"
    record_file = tmp_path / "review.json"
    log_file = tmp_path / "review.log"
    token_file = tmp_path / "tokens.json"

    launches: list[list[str]] = []
    terminated: list[int] = []
    probe_calls = {"count": 0}
    stop_event = threading.Event()

    class FakeChild:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.alive = True

        def poll(self) -> int | None:
            return None if self.alive else 0

    def fake_spawn(argv: list[str], **_kwargs: object) -> FakeChild:
        launches.append(argv)
        pid = 1000 + len(launches)
        child = FakeChild(pid)
        background.write_json(record_file, {
            "pid": pid,
            "media": [str(tmp_path / "a.mp4")],
            "versions": False,
            "command": argv,
            "log": str(log_file),
            "started_at": "2099-01-01T00:00:00+00:00",
            "document": {
                "list": "http://127.0.0.1:52916/?t=" + "Z" * 32,
                "videos": [{
                    "name": "a.mp4",
                    "sha256": "1" * 64,
                    "url": "http://127.0.0.1:52916/v/1/?t=" + "Y" * 32,
                }],
            },
        })
        return child

    def fake_terminate(child: FakeChild) -> None:
        terminated.append(child.pid)
        child.alive = False

    def fake_probe(_document: dict, *, timeout_s: float) -> bool:
        probe_calls["count"] += 1
        # First 2 probes fail (wedge) -> triggers restart; 3rd probe succeeds -> stop loop.
        if probe_calls["count"] <= 2:
            return False
        stop_event.set()
        return True

    background.write_json(spec_file, {
        "schema": "yap-studio/review-keep@1",
        "label": "app.yapstudio.review.0123456789abcdef",
        "command": [
            sys.executable, "-m", "yap_studio", "review",
            str(tmp_path / "a.mp4"), "--port", "52916", "--json", "--no-open",
        ],
        "media": [str(tmp_path / "a.mp4")],
        "versions": False,
        "port": 52916,
        "token_file": str(token_file),
        "record": str(record_file),
        "log": str(log_file),
        "health_interval_s": 0.01,
        "health_timeout_s": 0.1,
        "max_failures": 2,
    })

    monkeypatch.setattr(keep, "_spawn_child", fake_spawn)
    monkeypatch.setattr(background, "terminate", fake_terminate)
    monkeypatch.setattr(keep, "probe_healthy", fake_probe)

    rc = keep.supervise(spec_file, stop_event=stop_event)
    assert rc == 0
    assert len(launches) == 2
    assert terminated == [1001, 1002]
    assert "--token-file" in launches[0] and str(token_file) in launches[0]
    assert launches[0] == launches[1]


def test_keep_supervisor_persists_ephemeral_bound_port_and_restarts_on_crash(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yap_studio.review import keep

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    assert keep._backoff_seconds(5000) == 30.0
    spec_file = tmp_path / "spec.json"
    record_file = tmp_path / "review.json"
    log_file = tmp_path / "review.log"
    token_file = tmp_path / "tokens.json"

    launches: list[list[str]] = []
    stop_event = threading.Event()

    class CrashingChild:
        def __init__(self, crash_after_polls: int) -> None:
            self.polls = 0
            self.crash_after_polls = crash_after_polls
            self.alive = True

        def poll(self) -> int | None:
            if not self.alive:
                return 1
            self.polls += 1
            if self.polls >= self.crash_after_polls:
                self.alive = False
                return 1
            return None

    def fake_spawn(argv: list[str], **_kwargs: object) -> CrashingChild:
        launches.append(argv)
        child = CrashingChild(crash_after_polls=2 if len(launches) == 1 else 999)
        background.write_json(record_file, {
            "pid": 2000 + len(launches),
            "media": [str(tmp_path / "a.mp4")],
            "versions": False,
            "command": argv,
            "log": str(log_file),
            "started_at": "2099-01-01T00:00:00+00:00",
            "document": {
                "list": "http://127.0.0.1:54321/?t=" + "Z" * 32,
                "videos": [{
                    "name": "a.mp4",
                    "sha256": "1" * 64,
                    "url": "http://127.0.0.1:54321/v/1/?t=" + "Y" * 32,
                }],
            },
        })
        if len(launches) == 2:
            stop_event.set()
        return child

    background.write_json(spec_file, {
        "schema": "yap-studio/review-keep@1",
        "label": "app.yapstudio.review.abcdef0123456789",
        "command": [
            sys.executable, "-m", "yap_studio", "review",
            str(tmp_path / "a.mp4"), "--json", "--no-open",
        ],
        "media": [str(tmp_path / "a.mp4")],
        "versions": False,
        "port": None,
        "token_file": str(token_file),
        "record": str(record_file),
        "log": str(log_file),
        "health_interval_s": 0.02,
        "health_timeout_s": 0.1,
        "max_failures": 2,
    })

    monkeypatch.setattr(keep, "_spawn_child", fake_spawn)
    monkeypatch.setattr(background, "terminate", lambda child: setattr(child, "alive", False))
    monkeypatch.setattr(keep, "probe_healthy", lambda _doc, *, timeout_s: True)

    assert keep.supervise(spec_file, stop_event=stop_event) == 0
    assert len(launches) == 2
    assert "--port" not in launches[0]
    assert "--port" in launches[1] and "54321" in launches[1]
    assert json.loads(spec_file.read_text())["bound_port"] == 54321


def test_keep_install_aborts_fast_on_child_failure_and_cleans_files(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from yap_studio.review import keep

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    agents_dir = tmp_path / "LaunchAgents"
    agents_dir.mkdir()
    monkeypatch.setattr(keep, "launch_agents_dir", lambda: agents_dir)

    def fake_launchctl(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if argv[1] == "bootstrap":
            plist_data = plistlib.loads(Path(argv[-1]).read_bytes())
            spec = json.loads(Path(plist_data["ProgramArguments"][-1]).read_text())
            background.write_json(
                Path(spec["status_file"]), {"state": "failed", "detail": "port busy"},
            )
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(keep, "_run_launchctl", fake_launchctl)
    started = time.monotonic()
    result = keep.install(
        [sys.executable, "-m", "yap_studio", "review", str(tmp_path / "a.mp4")],
        media=[str(tmp_path / "a.mp4")],
        versions=False,
        covers=False,
        port=52916,
        token_file=tmp_path / "tokens.json",
        json_output=True,
    )
    assert result is None
    assert time.monotonic() - started < 5.0
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "review_start_failed"
    assert list(agents_dir.glob("*.plist")) == []


def test_probe_healthy_checks_live_server_status(tmp_path: Path) -> None:
    from yap_studio.review import keep
    from yap_studio.review.media import probe_media
    from yap_studio.review.server import ReviewServer
    from yap_studio.review.store import ReviewStore

    clip = _make_video(tmp_path / "live.mp4")
    store = ReviewStore(tmp_path / "store")
    hashed = store.hash_media(clip)
    media = probe_media(clip)
    server = ReviewServer(
        media, hashed.sha256, None, store,
        media_identity=hashed.identity, list_token="L" * 32,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        good_doc = {"list": None, "videos": [{"url": server.url}]}
        assert keep.probe_healthy(good_doc, timeout_s=2.0) is True
        bad_url = f"http://127.0.0.1:{server.port}/?t=" + "X" * 32
        bad_doc = {"list": None, "videos": [{"url": bad_url}]}
        assert keep.probe_healthy(bad_doc, timeout_s=2.0) is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert keep.probe_healthy(good_doc, timeout_s=1.0) is False


@pytest.mark.e2e
def test_versions_with_token_file_preserves_series_link_across_new_version(
    tmp_path: Path, review_env: dict[str, str],
) -> None:
    v1 = _make_video(tmp_path / "v1.mp4", hue=0)
    v2 = _make_video(tmp_path / "v2.mp4", hue=120)
    v3 = _make_video(tmp_path / "v3.mp4", hue=240)
    token_file = tmp_path / "series-tokens.json"
    port = _free_port()
    try:
        r1 = _run_review(
            review_env, str(v1), str(v2), "--versions", "--port", str(port),
            "--token-file", str(token_file), "--detach", "--no-open", "--json",
        )
        assert r1.returncode == 0, r1.stderr
        url1 = json.loads(r1.stdout)["videos"][0]["url"]

        r2 = _run_review(
            review_env, str(v1), str(v2), str(v3), "--versions", "--port", str(port),
            "--token-file", str(token_file), "--detach", "--no-open", "--json",
        )
        assert r2.returncode == 0, r2.stderr
        url2 = json.loads(r2.stdout)["videos"][0]["url"]
        assert url2 == url1
        assert _get_status(url1) == 200
        assert _run_review(review_env, "--stop").returncode == 0
    finally:
        _cleanup(review_env)


def test_token_file_rejects_fifo_unwritable_dir_and_invalid_list_token(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from yap_studio.errors import InputError
    from yap_studio.review import tokens
    from yap_studio.review.media import probe_media
    from yap_studio.review.server import ReviewServer
    from yap_studio.review.store import ReviewStore

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    fifo = tmp_path / "pipe.json"
    os.mkfifo(fifo)
    with pytest.raises(InputError, match="regular file"):
        tokens.load_tokens(fifo)

    with pytest.raises(InputError, match="regular file path"):
        tokens.validate_token_path(tmp_path / "..")

    readonly = tmp_path / "readonly"
    readonly.mkdir()
    readonly.chmod(0o500)
    try:
        with pytest.raises(InputError, match="could not save|could not lock"):
            tokens.resolve_tokens(readonly / "tokens.json", shas=["1" * 64], needs_list=True)
    finally:
        readonly.chmod(0o700)

    clip = _make_video(tmp_path / "val.mp4")
    store = ReviewStore(tmp_path / "store")
    hashed = store.hash_media(clip)
    media = probe_media(clip)
    with pytest.raises(ValueError, match="list_token"):
        ReviewServer(
            media, hashed.sha256, None, store,
            media_identity=hashed.identity, list_token="short",
        )


def test_detach_scrubs_inherited_token_env_and_restores_kept_on_failure(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yap_studio.review import detach, keep, tokens

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    monkeypatch.setenv(tokens.ENV_TOKEN_FILE, str(tmp_path / "leaked.json"))
    cleaned = detach._child_env_for_token(None)
    assert cleaned is not None and tokens.ENV_TOKEN_FILE not in cleaned

    reinstalled: list[dict] = []
    monkeypatch.setattr(
        keep,
        "install",
        lambda command, **kw: reinstalled.append({"command": command, **kw}) or {
            "pid": 999, "document": {"list": None, "videos": [{"url": "http://127.0.0.1:52916/"}]},
        },
    )
    detach._restore(
        [],
        stopped_kept=[{
            "command": [sys.executable, "-m", "yap_studio", "review", str(tmp_path / "a.mp4")],
            "media": [str(tmp_path / "a.mp4")],
            "versions": False,
            "covers": False,
            "port": 52916,
            "token_file": str(tmp_path / "tok.json"),
        }],
        json_output=True,
    )
    assert len(reinstalled) == 1
    assert reinstalled[0]["port"] == 52916


def test_status_path_does_not_collide_with_spec_glob_and_refresh_preserves_kept_port(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yap_studio.review import detach, keep

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    label = keep.label_for(port=52916, media=[str(tmp_path)], versions=True, covers=False)
    status_file = keep._status_path(label)
    background.directory().mkdir(parents=True, mode=0o700, exist_ok=True)
    status_file.write_text('{"state": "failed"}')
    keep.stop_kept(None, json_output=True)
    assert status_file.exists()

    # _reusable matches kept child command that appends --token-file.
    base_cmd = [
        sys.executable, "-m", "yap_studio", "review", str(tmp_path),
        "--versions", "--port", "52916", "--json", "--no-open",
    ]
    child_cmd = [*base_cmd, "--token-file", str(tmp_path / "tok.json")]
    assert detach._strip_token_file_flag(child_cmd) == detach._strip_token_file_flag(base_cmd)


@pytest.mark.e2e
def test_expanding_single_video_review_preserves_original_bookmark_url(
    tmp_path: Path, review_env: dict[str, str],
) -> None:
    a = _make_video(tmp_path / "a.mp4", hue=0)
    b = _make_video(tmp_path / "b.mp4", hue=120)
    token_file = tmp_path / "expand-tokens.json"
    port = _free_port()

    def request_raw(
        url: str, *, method: str = "GET", headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str]]:
        parsed = urlsplit(url)
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
        try:
            path = parsed.path or "/"
            if parsed.query:
                path = f"{path}?{parsed.query}"
            conn.request(method, path, headers=headers or {})
            response = conn.getresponse()
            response.read()
            return response.status, dict(response.getheaders())
        finally:
            conn.close()

    try:
        r1 = _run_review(
            review_env, str(a), "--port", str(port),
            "--token-file", str(token_file), "--detach", "--no-open", "--json",
        )
        assert r1.returncode == 0, r1.stderr
        doc1 = json.loads(r1.stdout)
        assert doc1["list"] is None
        bookmark_a = doc1["videos"][0]["url"]
        tok_a = parse_qs(urlsplit(bookmark_a).query)["t"][0]
        assert _get_status(bookmark_a) == 200

        # Expand to 2 videos with a first -> old single-video bookmark redirects to /v/1/.
        r2 = _run_review(
            review_env, str(a), str(b), "--port", str(port),
            "--token-file", str(token_file), "--detach", "--no-open", "--json",
        )
        assert r2.returncode == 0, r2.stderr
        doc2 = json.loads(r2.stdout)
        list_tok = parse_qs(urlsplit(doc2["list"]).query)["t"][0]

        status, hdrs = request_raw(bookmark_a)
        assert status == 302
        assert hdrs["Location"] == f"/v/1/?t={tok_a}"
        assert list_tok not in hdrs["Location"]
        assert _get_status(f"http://127.0.0.1:{port}{hdrs['Location']}") == 200
        assert _get_status(f"http://127.0.0.1:{port}/v/1/api/review?t={tok_a}") == 200

        # Non-GET bookmark query returns 405, header auth and wrong token still return 403.
        head_status, _ = request_raw(bookmark_a, method="HEAD")
        assert head_status == 405
        hdr_status, _ = request_raw(
            f"http://127.0.0.1:{port}/", method="GET", headers={"X-Yap-Token": tok_a},
        )
        assert hdr_status == 403
        assert _get_status(f"http://127.0.0.1:{port}/?t=" + "X" * 32) == 403

        # Reordering puts a second -> original bookmark redirects to /v/2/.
        r3 = _run_review(
            review_env, str(b), str(a), "--port", str(port),
            "--token-file", str(token_file), "--detach", "--no-open", "--json",
        )
        assert r3.returncode == 0, r3.stderr
        status3, hdrs3 = request_raw(bookmark_a)
        assert status3 == 302
        assert hdrs3["Location"] == f"/v/2/?t={tok_a}"
        assert _get_status(f"http://127.0.0.1:{port}{hdrs3['Location']}") == 200
        assert _run_review(review_env, "--stop").returncode == 0
    finally:
        _cleanup(review_env)


def test_keep_relaunch_without_fixed_port_carries_bound_port_and_falls_back_if_busy(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from yap_studio.review import keep

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    agents_dir = tmp_path / "LaunchAgents"
    agents_dir.mkdir()
    monkeypatch.setattr(keep, "supported", lambda: True)
    monkeypatch.setattr(keep, "launch_agents_dir", lambda: agents_dir)
    monkeypatch.setattr(background, "command_matches", lambda _pid, _path: False)

    clip = _make_video(tmp_path / "ephemeral.mp4")
    installed_specs: list[dict] = []

    def fake_launchctl(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if argv[1] == "bootstrap":
            plist_data = plistlib.loads(Path(argv[-1]).read_bytes())
            spec_file = Path(plist_data["ProgramArguments"][-1])
            spec = json.loads(spec_file.read_text())
            installed_specs.append(dict(spec))
            chosen_port = spec.get("bound_port") or 54321
            background.write_json(Path(spec["record"]), {
                "pid": 43000 + len(installed_specs),
                "media": spec["media"],
                "versions": False,
                "command": spec["command"],
                "log": spec["log"],
                "started_at": "2099-01-01T00:00:00+00:00",
                "document": {
                    "list": None,
                    "videos": [{
                        "name": "ephemeral.mp4",
                        "sha256": "1" * 64,
                        "url": f"http://127.0.0.1:{chosen_port}/?t=" + "B" * 32,
                    }],
                },
            })
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(keep, "_run_launchctl", fake_launchctl)

    assert main(["review", str(clip), "--keep", "--detach", "--no-open", "--json"]) == 0
    capsys.readouterr()
    assert len(installed_specs) == 1
    assert "bound_port" not in installed_specs[0]

    # Relaunch without --port -> carries bound_port from live record / stopped spec.
    assert main(["review", str(clip), "--keep", "--detach", "--no-open", "--json"]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert len(installed_specs) == 2
    assert installed_specs[1]["bound_port"] == 54321
    assert ":54321/" in out2["videos"][0]["url"]

    # If a carried ephemeral bound_port is busy on first launch, supervisor falls back to ephemeral
    # without writing a failure status file.
    spec_file = tmp_path / "fallback-spec.json"
    record_file = tmp_path / "fallback-rec.json"
    status_file = tmp_path / "fallback-status.json"
    log_file = tmp_path / "fallback.log"
    launches: list[list[str]] = []
    stop_event = threading.Event()

    class Child:
        def __init__(self, exit_code: int | None) -> None:
            self._code = exit_code

        def poll(self) -> int | None:
            return self._code

    def fake_spawn(argv: list[str], **_kwargs: object) -> Child:
        launches.append(argv)
        if len(launches) == 1:
            return Child(2)
        background.write_json(record_file, {
            "pid": 5555,
            "media": [str(clip)],
            "versions": False,
            "command": argv,
            "log": str(log_file),
            "started_at": "2099-01-01T00:00:00+00:00",
            "document": {
                "list": None,
                "videos": [{
                    "name": "ephemeral.mp4",
                    "sha256": "1" * 64,
                    "url": "http://127.0.0.1:54322/?t=" + "B" * 32,
                }],
            },
        })
        return Child(None)

    def fake_probe(_doc: dict, *, timeout_s: float) -> bool:
        stop_event.set()
        return True

    background.write_json(spec_file, {
        "schema": "yap-studio/review-keep@1",
        "label": "app.yapstudio.review.1111222233334444",
        "command": [sys.executable, "-m", "yap_studio", "review", str(clip), "--json", "--no-open"],
        "media": [str(clip)],
        "versions": False,
        "port": None,
        "bound_port": 54321,
        "token_file": str(tmp_path / "tok.json"),
        "record": str(record_file),
        "log": str(log_file),
        "status_file": str(status_file),
        "health_interval_s": 0.01,
        "health_timeout_s": 0.1,
        "max_failures": 2,
    })
    monkeypatch.setattr(keep, "_spawn_child", fake_spawn)
    monkeypatch.setattr(background, "terminate", lambda _c: None)
    monkeypatch.setattr(keep, "probe_healthy", fake_probe)
    assert keep.supervise(spec_file, stop_event=stop_event) == 0
    assert "--port" in launches[0] and "54321" in launches[0]
    assert "--port" not in launches[1]
    assert not status_file.exists()
    assert json.loads(spec_file.read_text())["bound_port"] == 54322


def test_keep_stop_fails_without_deleting_files_when_bootout_fails(
    tmp_path: Path, review_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from yap_studio.review import keep

    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", review_env["YAP_STUDIO_DATA_DIR"])
    agents_dir = tmp_path / "LaunchAgents"
    agents_dir.mkdir()
    monkeypatch.setattr(keep, "launch_agents_dir", lambda: agents_dir)

    label = "app.yapstudio.review.fedcba9876543210"
    background.directory().mkdir(parents=True, mode=0o700, exist_ok=True)
    plist = keep.plist_path(label)
    spec_file = keep.spec_path(label)
    record_file = background.directory() / "review-keep-fedcba9876543210.json"
    plist.write_text("<plist/>")
    background.write_json(spec_file, {
        "schema": "yap-studio/review-keep@1",
        "label": label,
        "command": [sys.executable, "-m", "yap_studio", "review", str(tmp_path / "a.mp4")],
        "media": [str(tmp_path / "a.mp4")],
        "versions": False,
        "port": 52916,
        "token_file": str(tmp_path / "tok.json"),
        "record": str(record_file),
        "log": str(tmp_path / "a.log"),
    })
    background.write_json(record_file, {
        "pid": 99999,
        "media": [str(tmp_path / "a.mp4")],
        "versions": False,
        "command": [sys.executable, "-m", "yap_studio", "review", str(tmp_path / "a.mp4")],
        "log": str(tmp_path / "a.log"),
        "started_at": "2099-01-01T00:00:00+00:00",
        "document": {"list": None, "videos": [{"url": "http://127.0.0.1:52916/?t=" + "A" * 32}]},
    })

    # All unload attempts fail and launchctl print says the job is still loaded -> must fail.
    def fail_unload(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if argv[1] == "print":
            return subprocess.CompletedProcess(argv, 0, "state = running\n", "")
        return subprocess.CompletedProcess(argv, 1, "", "Operation not permitted")

    monkeypatch.setattr(keep, "_run_launchctl", fail_unload)
    stopped, failed, _handled, stopped_specs = keep.stop_kept(None, json_output=True)
    assert failed is True
    assert stopped == []
    assert stopped_specs == []
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "review_stop_failed"
    assert plist.exists()
    assert spec_file.exists()
    assert record_file.exists()

    # If unload fails with ambiguous error 5 but launchctl print confirms not loaded -> succeeds.
    def already_unloaded(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if argv[1] == "print":
            return subprocess.CompletedProcess(
                argv, 113, "", f'Could not find service "{label}" in domain',
            )
        return subprocess.CompletedProcess(argv, 5, "", "Boot-out failed: 5: Input/output error")

    monkeypatch.setattr(keep, "_run_launchctl", already_unloaded)
    monkeypatch.setattr(background, "command_matches", lambda _pid, _path: False)
    stopped2, failed2, _handled2, _specs2 = keep.stop_kept(None, json_output=True)
    assert failed2 is False
    assert len(stopped2) == 1
    assert not plist.exists()
    assert not spec_file.exists()
    assert not record_file.exists()


def test_keep_preserved_env_keeps_tool_overrides_as_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yap_studio.review import keep

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("YAP_STUDIO_FFMPEG", "./tools/ffmpeg")
    monkeypatch.setenv("YAP_STUDIO_FFPROBE", "./tools/ffprobe")
    monkeypatch.setenv("YAP_STUDIO_CHROME", "./tools/chrome")
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", "./data")
    monkeypatch.setenv("YAP_STUDIO_CACHE", "./cache")
    monkeypatch.setenv("YAP_STUDIO_CONFIG", "./config")

    env = keep._preserved_env()
    assert env["YAP_STUDIO_FFMPEG"] == os.path.abspath("./tools/ffmpeg")
    assert env["YAP_STUDIO_FFPROBE"] == os.path.abspath("./tools/ffprobe")
    assert env["YAP_STUDIO_CHROME"] == os.path.abspath("./tools/chrome")
    assert env["YAP_STUDIO_DATA_DIR"] == os.path.abspath("./data")
    assert env["YAP_STUDIO_CACHE"] == os.path.abspath("./cache")
    assert env["YAP_STUDIO_CONFIG"] == os.path.abspath("./config")


def test_load_tokens_tightens_broad_permissions_and_rejects_unfixable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yap_studio.errors import InputError
    from yap_studio.review import tokens

    sha = "a" * 64
    token_file = tmp_path / "tokens.json"
    tok = "T" * 32
    tokens.save_tokens(token_file, list_token=None, video_tokens={sha: tok})
    token_file.chmod(0o644)
    assert token_file.stat().st_mode & 0o777 == 0o644

    # Unchanged resolve_tokens still tightens permissions back to 0600.
    list_tok, video_toks = tokens.resolve_tokens(token_file, shas=[sha], needs_list=False)
    assert list_tok is None
    assert video_toks == {sha: tok}
    assert token_file.stat().st_mode & 0o777 == 0o600

    # Corrupt 0644 file is rejected without altering its permissions.
    unrelated = tmp_path / "unrelated.json"
    unrelated.write_text('{"hello": "world"}')
    unrelated.chmod(0o644)
    with pytest.raises(InputError, match="not a valid review token file"):
        tokens.load_tokens(unrelated)
    assert unrelated.stat().st_mode & 0o777 == 0o644

    # Valid 0644 file whose permissions cannot be tightened is rejected.
    token_file.chmod(0o644)
    monkeypatch.setattr(os, "fchmod", lambda _fd, _mode: (_ for _ in ()).throw(PermissionError()))
    with pytest.raises(InputError, match="readable by other users"):
        tokens.load_tokens(token_file)



