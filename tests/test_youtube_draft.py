from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import stat
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest

from yap_studio import ffmpeg
from yap_studio.cli import main
from yap_studio.review import youtube_draft

SHA = "b" * 64
AT = "2026-12-09T19:20:01Z"


def _make_mp4(path: Path, size: str) -> Path:
    ffmpeg.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=black:s={size}:d=0.1:r=10",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path),
        ],
        timeout_s=30,
    )
    return path


@pytest.fixture(scope="module")
def sample_videos(tmp_path_factory):
    root = tmp_path_factory.mktemp("yt_videos")
    return {
        "horizontal": _make_mp4(root / "horizontal.mp4", "160x90"),
        "vertical": _make_mp4(root / "vertical.mp4", "90x160"),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replace_flipped_byte(path: Path) -> bytes:
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    replacement = path.with_suffix(".replacement.mp4")
    replacement.write_bytes(raw)
    os.replace(replacement, path)
    return bytes(raw)


def _event(
    path: Path | str | None,
    *,
    decision: str = "approved",
    media: str = "video",
    title: str = "Episode One",
    sha: str | None = None,
) -> dict:
    resolved_sha = sha
    if resolved_sha is None:
        file_path = Path(path) if path is not None else None
        resolved_sha = _sha256(file_path) if file_path is not None and file_path.is_file() else SHA
    return {
        "schema": "yap-studio/decision-event@1",
        "id": f"{resolved_sha}:{decision}:{AT}",
        "sha": resolved_sha,
        "title": title,
        "decision": decision,
        "path": str(path) if path is not None else None,
        "at": AT,
        "reviewer": "Lee",
        "media": media,
        "fixes": None,
    }


def _write_creds(config_dir: Path, payload: dict | None = None, *, mode: int = 0o600) -> Path:
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / "youtube-oauth.json"
    data = payload if payload is not None else {
        "client_id": "cid-test",
        "client_secret": "csec-test",
        "refresh_token": "rtok-test",
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, mode)
    return path


class _FakeYouTube:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.sessions: list[str] = []
        self.video_id = "vid123abc"
        self.put_failures = 0
        self.query_status = 308
        self.query_range: str | None = None
        self.refresh_token: str | None = "rtok-login"
        self.server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        state = self

        class Handler(BaseHTTPRequestHandler):
            def _record(self, body: bytes) -> None:
                state.requests.append({
                    "method": self.command,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                })

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                self._record(body)
                if self.path == "/token":
                    form = parse_qs(body.decode("utf-8"))
                    data = {"access_token": "access-xyz"}
                    if (
                        form.get("grant_type") == ["authorization_code"]
                        and state.refresh_token is not None
                    ):
                        data["refresh_token"] = state.refresh_token
                    payload = json.dumps(data).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path.startswith("/upload/youtube/v3/videos"):
                    port = self.server.server_port
                    session = f"http://127.0.0.1:{port}/session/{len(state.sessions) + 1}"
                    state.sessions.append(session)
                    self.send_response(200)
                    self.send_header("Location", session)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()

            def do_PUT(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                self._record(body)
                content_range = self.headers.get("Content-Range", "")
                if content_range.startswith("bytes */"):
                    if state.query_status in (200, 201):
                        payload = json.dumps({"id": state.video_id}).encode("utf-8")
                        self.send_response(state.query_status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    self.send_response(state.query_status)
                    if state.query_status == 308 and state.query_range is not None:
                        self.send_header("Range", state.query_range)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if state.put_failures > 0:
                    state.put_failures -= 1
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                payload = json.dumps({"id": state.video_id}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.05}
        )
        self._thread.start()

    @property
    def port(self) -> int:
        assert self.server is not None
        return self.server.server_port

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)


@pytest.fixture
def env(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(data_dir))
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(config_dir))
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    fake = _FakeYouTube()
    fake.start()
    monkeypatch.setattr(youtube_draft, "AUTH_URL", f"http://127.0.0.1:{fake.port}/auth")
    monkeypatch.setattr(youtube_draft, "TOKEN_URL", f"http://127.0.0.1:{fake.port}/token")
    monkeypatch.setattr(
        youtube_draft,
        "UPLOAD_URL",
        f"http://127.0.0.1:{fake.port}/upload/youtube/v3/videos",
    )
    try:
        yield {"root": tmp_path, "data": data_dir, "config": config_dir, "fake": fake}
    finally:
        fake.close()


def _invoke(monkeypatch, event: dict, extra_args: list[str] | None = None) -> int:
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(event)))
    return main(["hooks", "youtube-draft", *(extra_args or [])])


def test_horizontal_upload_with_chapters_and_idempotent_rerun(
    env, sample_videos, monkeypatch, capsys,
):
    video = env["root"] / "clip.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    sha = _sha256(video)
    chapters = "0:00 Intro\n0:15 Middle\n0:30 End\n"
    video.with_suffix(".chapters.txt").write_text(chapters, encoding="utf-8")
    _write_creds(env["config"])

    assert _invoke(monkeypatch, _event(video, title="My Clip")) == 0
    out = capsys.readouterr()
    assert out.out.strip() == (
        "Uploaded My Clip to YouTube as a private draft: "
        "https://studio.youtube.com/video/vid123abc/edit"
    )

    reqs = env["fake"].requests
    assert [r["method"] for r in reqs] == ["POST", "POST", "PUT"]

    token_form = parse_qs(reqs[0]["body"].decode("utf-8"))
    assert token_form == {
        "client_id": ["cid-test"],
        "client_secret": ["csec-test"],
        "refresh_token": ["rtok-test"],
        "grant_type": ["refresh_token"],
    }

    assert reqs[1]["path"] == "/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"
    assert reqs[1]["headers"]["authorization"] == "Bearer access-xyz"
    assert reqs[1]["headers"]["x-upload-content-type"] == "video/mp4"
    assert reqs[1]["headers"]["x-upload-content-length"] == str(video.stat().st_size)
    session_body = json.loads(reqs[1]["body"].decode("utf-8"))
    assert session_body == {
        "snippet": {"title": "My Clip", "description": chapters},
        "status": {"privacyStatus": "private"},
    }

    assert reqs[2]["path"] == "/session/1"
    assert reqs[2]["headers"]["content-length"] == str(video.stat().st_size)
    assert reqs[2]["body"] == video.read_bytes()

    state_file = env["data"] / "youtube-drafts.json"
    assert json.loads(state_file.read_text(encoding="utf-8")) == {sha: {"video_id": "vid123abc"}}
    if os.name != "nt":
        assert stat.S_IMODE(state_file.stat().st_mode) == 0o600

    # Running the same event again makes zero HTTP requests.
    env["fake"].requests.clear()
    assert _invoke(monkeypatch, _event(video, title="My Clip")) == 0
    assert env["fake"].requests == []
    assert "vid123abc" in capsys.readouterr().out


def test_failed_put_keeps_session_and_resumes_from_range(env, sample_videos, monkeypatch, capsys):
    video = env["root"] / "resume.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    sha = _sha256(video)
    raw = video.read_bytes()
    size = len(raw)
    split_at = size // 3
    _write_creds(env["config"])

    env["fake"].put_failures = 1
    assert _invoke(monkeypatch, _event(video, title="Resume Me")) == 1
    assert "500" in capsys.readouterr().err

    state_file = env["data"] / "youtube-drafts.json"
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved == {sha: {"session": env["fake"].sessions[0], "size": size}}

    # Second run queries status, receives 308 with Range: bytes=0-<split_at>, sends remaining bytes.
    env["fake"].requests.clear()
    env["fake"].query_status = 308
    env["fake"].query_range = f"bytes=0-{split_at}"
    assert _invoke(monkeypatch, _event(video, title="Resume Me")) == 0

    reqs = env["fake"].requests
    assert [r["method"] for r in reqs] == ["POST", "PUT", "PUT"]
    query, resume = reqs[1], reqs[2]
    assert query["path"] == "/session/1"
    assert query["headers"]["content-length"] == "0"
    assert query["headers"]["content-range"] == f"bytes */{size}"
    assert resume["path"] == "/session/1"
    assert resume["headers"]["content-range"] == f"bytes {split_at + 1}-{size - 1}/{size}"
    assert resume["headers"]["content-length"] == str(size - (split_at + 1))
    assert resume["body"] == raw[split_at + 1:]
    assert json.loads(state_file.read_text(encoding="utf-8")) == {sha: {"video_id": "vid123abc"}}


def test_resume_from_zero_when_308_has_no_range(env, sample_videos, monkeypatch):
    video = env["root"] / "zero.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    sha = _sha256(video)
    raw = video.read_bytes()
    size = len(raw)
    _write_creds(env["config"])

    env["data"].mkdir(parents=True, exist_ok=True)
    session_url = f"http://127.0.0.1:{env['fake'].port}/session/existing"
    (env["data"] / "youtube-drafts.json").write_text(
        json.dumps({sha: {"session": session_url, "size": size}}),
        encoding="utf-8",
    )
    env["fake"].query_status = 308
    env["fake"].query_range = None

    assert _invoke(monkeypatch, _event(video)) == 0
    reqs = env["fake"].requests
    assert [r["method"] for r in reqs] == ["POST", "PUT", "PUT"]
    assert reqs[2]["headers"]["content-range"] == f"bytes 0-{size - 1}/{size}"
    assert reqs[2]["body"] == raw


@pytest.mark.parametrize("status", [404, 410])
def test_expired_session_creates_new_session(env, sample_videos, monkeypatch, status):
    video = env["root"] / "expired.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    sha = _sha256(video)
    size = video.stat().st_size
    _write_creds(env["config"])

    env["data"].mkdir(parents=True, exist_ok=True)
    stale_url = f"http://127.0.0.1:{env['fake'].port}/session/stale"
    (env["data"] / "youtube-drafts.json").write_text(
        json.dumps({sha: {"session": stale_url, "size": size}}),
        encoding="utf-8",
    )
    env["fake"].query_status = status

    assert _invoke(monkeypatch, _event(video)) == 0
    reqs = env["fake"].requests
    assert [r["method"] for r in reqs] == ["POST", "PUT", "POST", "PUT"]
    assert reqs[1]["path"] == "/session/stale"
    assert reqs[2]["path"].startswith("/upload/youtube/v3/videos")
    assert reqs[3]["path"] == "/session/1"
    assert reqs[3]["body"] == video.read_bytes()


def test_query_200_completes_without_reuploading(env, sample_videos, monkeypatch, capsys):
    video = env["root"] / "already-done.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    sha = _sha256(video)
    size = video.stat().st_size
    _write_creds(env["config"])

    env["data"].mkdir(parents=True, exist_ok=True)
    session_url = f"http://127.0.0.1:{env['fake'].port}/session/finished"
    (env["data"] / "youtube-drafts.json").write_text(
        json.dumps({sha: {"session": session_url, "size": size}}),
        encoding="utf-8",
    )
    env["fake"].query_status = 200

    assert _invoke(monkeypatch, _event(video, title="Finished")) == 0
    reqs = env["fake"].requests
    assert [r["method"] for r in reqs] == ["POST", "PUT"]
    assert reqs[1]["headers"]["content-range"] == f"bytes */{size}"
    assert "https://studio.youtube.com/video/vid123abc/edit" in capsys.readouterr().out
    state = json.loads((env["data"] / "youtube-drafts.json").read_text(encoding="utf-8"))
    assert state == {sha: {"video_id": "vid123abc"}}


def test_missing_and_world_readable_credentials(env, sample_videos, monkeypatch, capsys):
    video = env["root"] / "nocreds.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)

    assert _invoke(monkeypatch, _event(video)) == 2
    err = capsys.readouterr().err
    creds_path = env["config"] / "youtube-oauth.json"
    assert str(creds_path) in err
    for key in ("client_id", "client_secret", "refresh_token", "--login"):
        assert key in err
    assert "nothing was uploaded" in err.lower()
    assert env["fake"].requests == []

    # Incomplete credentials also fail with exit 2.
    _write_creds(env["config"], {"client_id": "only-id"})
    assert _invoke(monkeypatch, _event(video)) == 2
    err = capsys.readouterr().err
    assert str(creds_path) in err and "--login" in err
    assert env["fake"].requests == []

    if os.name != "nt":
        _write_creds(env["config"], mode=0o644)
        assert _invoke(monkeypatch, _event(video)) == 2
        err = capsys.readouterr().err
        assert "chmod 600" in err
        assert env["fake"].requests == []


def test_skips_notes_cover_and_non_video_and_errors_on_missing_path(
    env, sample_videos, monkeypatch, capsys,
):
    video = env["root"] / "ok.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)

    # Notes event
    assert _invoke(monkeypatch, _event(None, decision="notes")) == 0
    assert len(capsys.readouterr().err.splitlines()) == 1

    # Cover event
    assert _invoke(monkeypatch, _event(video, media="cover")) == 0
    assert len(capsys.readouterr().err.splitlines()) == 1

    # Non-video text file
    text_file = env["root"] / "readme.txt"
    text_file.write_text("not a video", encoding="utf-8")
    assert _invoke(monkeypatch, _event(text_file)) == 0
    assert len(capsys.readouterr().err.splitlines()) == 1

    # Missing path / missing file -> exit 2
    assert _invoke(monkeypatch, _event(None)) == 2
    assert "path" in capsys.readouterr().err.lower()

    assert _invoke(monkeypatch, _event(env["root"] / "missing.mp4")) == 2
    assert "missing.mp4" in capsys.readouterr().err

    assert env["fake"].requests == []


def test_vertical_video_scheduler_and_without_scheduler(env, sample_videos, monkeypatch, capsys):
    video = env["root"] / "short.mp4"
    shutil.copyfile(sample_videos["vertical"], video)
    event = _event(video, title="Short Cut")

    # Without --vertical: exit 0 with note, no HTTP.
    assert _invoke(monkeypatch, event) == 0
    assert "no scheduler command" in capsys.readouterr().err
    assert env["fake"].requests == []

    # With --vertical: runs argv + path, passes event JSON on stdin, propagates exit code.
    out_file = env["root"] / "vertical-out.json"
    script = env["root"] / "schedule.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"Path({str(out_file)!r}).write_text(json.dumps({{\n"
        "    'argv': sys.argv[1:],\n"
        "    'event': json.load(sys.stdin),\n"
        "    'env_marker': os.environ.get('VERTICAL_TEST_ENV'),\n"
        "}))\n"
        "sys.exit(int(os.environ.get('VERTICAL_EXIT', '0')))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VERTICAL_TEST_ENV", "yes")
    monkeypatch.setenv("VERTICAL_EXIT", "0")

    rc = _invoke(monkeypatch, event, ["--vertical", sys.executable, str(script), "--queue", "ig"])
    assert rc == 0
    recorded = json.loads(out_file.read_text(encoding="utf-8"))
    assert recorded["argv"] == ["--queue", "ig", str(video)]
    assert recorded["event"] == event
    assert recorded["env_marker"] == "yes"
    assert env["fake"].requests == []

    # Non-zero exit code from scheduler is propagated.
    monkeypatch.setenv("VERTICAL_EXIT", "17")
    assert _invoke(monkeypatch, event, ["--vertical", sys.executable, str(script)]) == 17
    assert env["fake"].requests == []


def test_title_from_project_json_and_sanitization(env, sample_videos, monkeypatch):
    project = env["root"] / "proj"
    final_dir = project / "final"
    final_dir.mkdir(parents=True)
    video = final_dir / "render.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    long_name = "  <Launch> " + "x" * 120 + " >"
    (project / "project.json").write_text(json.dumps({"name": long_name}), encoding="utf-8")
    video.with_suffix(".chapters.txt").write_text("0:00 <Intro>\n", encoding="utf-8")
    _write_creds(env["config"])

    assert _invoke(monkeypatch, _event(video, title="ignored-event-title")) == 0
    session_body = json.loads(env["fake"].requests[1]["body"].decode("utf-8"))
    title = session_body["snippet"]["title"]
    assert "<" not in title and ">" not in title
    assert len(title) == 100
    assert title == ("Launch " + "x" * 120)[:100]
    assert session_body["snippet"]["description"] == "0:00 Intro\n"


def test_title_and_chapters_from_saved_version_manifest(env, sample_videos, monkeypatch):
    project = env["root"] / "verproj"
    v1 = project / "versions" / "v1"
    v1.mkdir(parents=True)
    video = v1 / "media.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    sha = hashlib.sha256(video.read_bytes()).hexdigest()

    def write_snap(name: str, obj: dict) -> dict:
        raw = json.dumps(obj).encode("utf-8")
        (v1 / name).write_bytes(raw)
        return {"file": name, "sha256": hashlib.sha256(raw).hexdigest()}

    chapters = "0:00 Opening\n0:12 Demo\n0:24 Wrap\n"
    qa_snap = write_snap("qa-report.json", {"status": "pass", "youtube_chapters": chapters})
    manifest = {
        "schema": "yap-studio/version@1",
        "project": "Saved <Version> Title",
        "id": "v1",
        "parent": None,
        "created_at": "2026-12-09T19:00:00Z",
        "note": None,
        "media": {
            "file": "media.mp4",
            "source": "final/saved.mp4",
            "sha256": sha,
            "fps": "30",
            "frame_count": 3,
            "duration_s": 0.1,
        },
        "qa": {**qa_snap, "status": "pass"},
        "snapshots": {
            "edit": write_snap("edit.json", {}),
            "removals": None,
            "spans": write_snap("spans.json", {}),
            "cut_words": write_snap("cut-words.json", {}),
            "cut_pieces": write_snap("cut-pieces.json", {}),
            "timeline": None,
            "layers": None,
            "style": None,
            "taste": None,
        },
    }
    (v1 / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _write_creds(env["config"])

    assert _invoke(monkeypatch, _event(video, title="event-title", sha=sha)) == 0
    session_body = json.loads(env["fake"].requests[1]["body"].decode("utf-8"))
    assert session_body["snippet"]["title"] == "Saved Version Title"
    assert session_body["snippet"]["description"] == chapters


def _write_client_secrets(path: Path, payload: dict | None = None) -> Path:
    data = payload if payload is not None else {
        "installed": {
            "client_id": "cid-desktop",
            "client_secret": "csec-desktop",
        }
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _get_local(url: str) -> tuple[int, str]:
    try:
        with youtube_draft._opener().open(url, timeout=5) as response:
            return response.status, response.read().decode("utf-8")
    except HTTPError as exc:
        body = exc.read().decode("utf-8")
        exc.close()
        return exc.code, body


class _UnreadableStdin:
    def read(self, *args, **kwargs):
        raise AssertionError("--login must not read stdin")


def test_login_happy_path_then_upload(env, sample_videos, monkeypatch, capsys):
    secrets_file = _write_client_secrets(env["root"] / "client_secrets.json")
    opened: list[str] = []
    callback_results: list[tuple[int, str]] = []
    threads: list[threading.Thread] = []

    def fake_open(url: str) -> bool:
        opened.append(url)
        parts = urlsplit(url)
        query = parse_qs(parts.query)
        assert f"{parts.scheme}://{parts.netloc}{parts.path}" == youtube_draft.AUTH_URL
        assert query["response_type"] == ["code"]
        assert query["scope"] == ["https://www.googleapis.com/auth/youtube.upload"]
        assert query["access_type"] == ["offline"]
        assert query["prompt"] == ["consent"]
        assert query["code_challenge_method"] == ["S256"]
        assert query["client_id"] == ["cid-desktop"]
        redirect_uri = query["redirect_uri"][0]
        redirect_parts = urlsplit(redirect_uri)
        assert redirect_parts.scheme == "http"
        assert redirect_parts.hostname == "127.0.0.1"
        assert redirect_parts.port and redirect_parts.port > 0
        assert redirect_parts.path == "/"
        state = query["state"][0]
        assert len(state) >= 16

        def send_callback() -> None:
            # Browser favicon request must be ignored without completing sign-in.
            favicon_status, _ = _get_local(f"{redirect_uri}favicon.ico")
            assert favicon_status == 404
            callback_url = f"{redirect_uri}?{urlencode({'code': 'abc', 'state': state})}"
            callback_results.append(_get_local(callback_url))

        thread = threading.Thread(target=send_callback)
        threads.append(thread)
        thread.start()
        return True

    monkeypatch.setattr(webbrowser, "open", fake_open)
    monkeypatch.setattr(sys, "stdin", _UnreadableStdin())

    assert main(["hooks", "youtube-draft", "--login", str(secrets_file)]) == 0
    for thread in threads:
        thread.join(timeout=5)

    assert len(opened) == 1
    assert len(callback_results) == 1
    status, html = callback_results[0]
    assert status == 200
    assert "Signed in. You can close this tab." in html

    out = capsys.readouterr()
    creds_path = env["config"] / "youtube-oauth.json"
    assert opened[0] in out.out
    assert str(creds_path) in out.out
    assert "nothing was uploaded" in out.out.lower()

    assert len(env["fake"].requests) == 1
    token_req = env["fake"].requests[0]
    assert token_req["method"] == "POST"
    assert token_req["path"] == "/token"
    token_form = parse_qs(token_req["body"].decode("utf-8"))
    assert token_form["grant_type"] == ["authorization_code"]
    assert token_form["code"] == ["abc"]
    assert token_form["client_id"] == ["cid-desktop"]
    assert token_form["client_secret"] == ["csec-desktop"]
    auth_query = parse_qs(urlsplit(opened[0]).query)
    assert token_form["redirect_uri"] == auth_query["redirect_uri"]
    verifier = token_form["code_verifier"][0]
    expected_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    assert expected_challenge == auth_query["code_challenge"][0]

    saved = json.loads(creds_path.read_text(encoding="utf-8"))
    assert saved == {
        "client_id": "cid-desktop",
        "client_secret": "csec-desktop",
        "refresh_token": "rtok-login",
    }
    if os.name != "nt":
        assert stat.S_IMODE(creds_path.stat().st_mode) == 0o600

    # A normal upload run works with the saved credentials file.
    env["fake"].requests.clear()
    video = env["root"] / "after-login.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    assert _invoke(monkeypatch, _event(video, title="After Login")) == 0
    reqs = env["fake"].requests
    assert [r["method"] for r in reqs] == ["POST", "POST", "PUT"]
    refresh_form = parse_qs(reqs[0]["body"].decode("utf-8"))
    assert refresh_form == {
        "client_id": ["cid-desktop"],
        "client_secret": ["csec-desktop"],
        "refresh_token": ["rtok-login"],
        "grant_type": ["refresh_token"],
    }


def test_login_wrong_state_fails_without_writing_or_token_request(env, monkeypatch, capsys):
    secrets_file = _write_client_secrets(env["root"] / "client_secrets.json")
    threads: list[threading.Thread] = []

    def fake_open(url: str) -> bool:
        redirect_uri = parse_qs(urlsplit(url).query)["redirect_uri"][0]

        def send_callback() -> None:
            status, _ = _get_local(f"{redirect_uri}?code=abc&state=wrong-state")
            assert status == 400

        thread = threading.Thread(target=send_callback)
        threads.append(thread)
        thread.start()
        return True

    monkeypatch.setattr(webbrowser, "open", fake_open)

    rc = main(["hooks", "youtube-draft", "--login", str(secrets_file)])
    for thread in threads:
        thread.join(timeout=5)

    assert rc == 2
    assert "state" in capsys.readouterr().err.lower()
    assert not (env["config"] / "youtube-oauth.json").exists()
    assert env["fake"].requests == []


def test_login_missing_refresh_token_exits_two_without_writing(env, monkeypatch, capsys):
    secrets_file = _write_client_secrets(env["root"] / "client_secrets.json")
    env["fake"].refresh_token = None
    threads: list[threading.Thread] = []

    def fake_open(url: str) -> bool:
        query = parse_qs(urlsplit(url).query)
        callback_url = (
            f"{query['redirect_uri'][0]}?"
            f"{urlencode({'code': 'abc', 'state': query['state'][0]})}"
        )
        thread = threading.Thread(target=_get_local, args=(callback_url,))
        threads.append(thread)
        thread.start()
        return True

    monkeypatch.setattr(webbrowser, "open", fake_open)

    rc = main(["hooks", "youtube-draft", "--login", str(secrets_file)])
    for thread in threads:
        thread.join(timeout=5)

    assert rc == 2
    assert "refresh_token" in capsys.readouterr().err
    assert not (env["config"] / "youtube-oauth.json").exists()


def test_login_rejects_web_and_incomplete_client_secrets(env, monkeypatch, capsys):
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)

    web_file = _write_client_secrets(
        env["root"] / "web.json",
        {"web": {"client_id": "cid-web", "client_secret": "csec-web"}},
    )
    assert main(["hooks", "youtube-draft", "--login", str(web_file)]) == 2
    err = capsys.readouterr().err
    assert "desktop app" in err.lower()
    assert not (env["config"] / "youtube-oauth.json").exists()
    assert opened == []
    assert env["fake"].requests == []

    missing_keys = _write_client_secrets(
        env["root"] / "incomplete.json",
        {"installed": {"client_id": "only-id"}},
    )
    assert main(["hooks", "youtube-draft", "--login", str(missing_keys)]) == 2
    err = capsys.readouterr().err
    assert "desktop app" in err.lower()
    assert not (env["config"] / "youtube-oauth.json").exists()
    assert opened == []
    assert env["fake"].requests == []


def test_login_callback_error_and_timeout(env, monkeypatch, capsys):
    secrets_file = _write_client_secrets(env["root"] / "client_secrets.json")
    threads: list[threading.Thread] = []

    def fake_open_error(url: str) -> bool:
        redirect_uri = parse_qs(urlsplit(url).query)["redirect_uri"][0]
        thread = threading.Thread(
            target=_get_local, args=(f"{redirect_uri}?error=access_denied",)
        )
        threads.append(thread)
        thread.start()
        return True

    monkeypatch.setattr(webbrowser, "open", fake_open_error)
    assert main(["hooks", "youtube-draft", "--login", str(secrets_file)]) == 2
    for thread in threads:
        thread.join(timeout=5)
    assert "access_denied" in capsys.readouterr().err
    assert not (env["config"] / "youtube-oauth.json").exists()
    assert env["fake"].requests == []

    monkeypatch.setattr(youtube_draft, "LOGIN_TIMEOUT_S", 0.05)
    monkeypatch.setattr(webbrowser, "open", lambda url: True)
    assert main(["hooks", "youtube-draft", "--login", str(secrets_file)]) == 2
    assert "timed out" in capsys.readouterr().err.lower()
    assert not (env["config"] / "youtube-oauth.json").exists()
    assert env["fake"].requests == []


def test_retry_after_failed_put_rejects_same_size_replacement(
    env, sample_videos, monkeypatch, capsys,
):
    video = env["root"] / "replace.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    original_sha = _sha256(video)
    original_size = video.stat().st_size
    _write_creds(env["config"])

    env["fake"].put_failures = 1
    assert _invoke(monkeypatch, _event(video, title="Original", sha=original_sha)) == 1
    assert "500" in capsys.readouterr().err

    state_file = env["data"] / "youtube-drafts.json"
    saved_before = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved_before == {
        original_sha: {"session": env["fake"].sessions[0], "size": original_size}
    }

    replaced = _replace_flipped_byte(video)
    assert len(replaced) == original_size
    assert _sha256(video) != original_sha

    env["fake"].requests.clear()
    assert _invoke(monkeypatch, _event(video, title="Original", sha=original_sha)) == 2
    err = capsys.readouterr().err.lower()
    assert "changed after it was approved" in err
    assert "nothing was sent" in err
    assert env["fake"].requests == []
    assert json.loads(state_file.read_text(encoding="utf-8")) == saved_before


def test_fresh_event_with_mismatched_sha_exits_two_without_http(
    env, sample_videos, monkeypatch, capsys,
):
    video = env["root"] / "mismatch.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    _write_creds(env["config"])
    wrong_sha = "a" * 64
    assert wrong_sha != _sha256(video)

    assert _invoke(monkeypatch, _event(video, sha=wrong_sha)) == 2
    err = capsys.readouterr().err.lower()
    assert "changed after it was approved" in err
    assert "nothing was sent" in err
    assert env["fake"].requests == []


def test_vertical_mismatched_sha_skips_scheduler_and_exits_two(
    env, sample_videos, monkeypatch, capsys,
):
    video = env["root"] / "vertical-mismatch.mp4"
    shutil.copyfile(sample_videos["vertical"], video)
    out_file = env["root"] / "vertical-ran.json"
    script = env["root"] / "schedule.py"
    script.write_text(
        f"from pathlib import Path\nPath({str(out_file)!r}).write_text('ran', encoding='utf-8')\n",
        encoding="utf-8",
    )
    wrong_sha = "c" * 64
    assert wrong_sha != _sha256(video)

    rc = _invoke(
        monkeypatch,
        _event(video, sha=wrong_sha),
        ["--vertical", sys.executable, str(script)],
    )
    assert rc == 2
    err = capsys.readouterr().err.lower()
    assert "changed after it was approved" in err
    assert "nothing was sent" in err
    assert not out_file.exists()
    assert env["fake"].requests == []


@pytest.mark.parametrize("bad_sha", ["<missing>", None, "", "not-a-sha", "a" * 63, "g" * 64])
def test_event_without_valid_sha_exits_two(env, sample_videos, monkeypatch, capsys, bad_sha):
    video = env["root"] / "nosha.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    _write_creds(env["config"])
    event = _event(video)
    if bad_sha == "<missing>":
        event.pop("sha")
    else:
        event["sha"] = bad_sha

    assert _invoke(monkeypatch, event) == 2
    assert "sha" in capsys.readouterr().err.lower()
    assert env["fake"].requests == []


def test_upload_uses_checked_handle_after_rename_replacement(env, sample_videos, monkeypatch):
    video = env["root"] / "stable.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    original_bytes = video.read_bytes()
    original_sha = _sha256(video)
    _write_creds(env["config"])

    real_hash = youtube_draft._sha256_stream
    replaced_bytes: list[bytes] = []

    def hash_then_replace(stream):
        digest = real_hash(stream)
        replacement = video.with_suffix(".replacement.mp4")
        new_bytes = original_bytes[:-1] + bytes([original_bytes[-1] ^ 0xFF]) + b"extra"
        replacement.write_bytes(new_bytes)
        os.replace(replacement, video)
        replaced_bytes.append(new_bytes)
        return digest

    monkeypatch.setattr(youtube_draft, "_sha256_stream", hash_then_replace)

    assert _invoke(monkeypatch, _event(video, sha=original_sha)) == 0
    assert len(replaced_bytes) == 1
    assert video.read_bytes() == replaced_bytes[0]
    assert video.read_bytes() != original_bytes

    put_reqs = [r for r in env["fake"].requests if r["method"] == "PUT"]
    assert len(put_reqs) == 1
    assert put_reqs[0]["body"] == original_bytes


@pytest.mark.skipif(os.name == "nt", reason="flock is POSIX only")
def test_held_lock_exits_one_and_uploads_after_release(
    env, sample_videos, monkeypatch, capsys,
):
    import fcntl

    video = env["root"] / "locked.mp4"
    shutil.copyfile(sample_videos["horizontal"], video)
    sha = _sha256(video)
    _write_creds(env["config"])

    env["data"].mkdir(parents=True, exist_ok=True)
    state_file = env["data"] / "youtube-drafts.json"
    initial_state = {"0" * 64: {"video_id": "existing123"}}
    initial_text = json.dumps(initial_state)
    state_file.write_text(initial_text, encoding="utf-8")

    lock_file = env["data"] / "youtube-drafts.lock"
    with lock_file.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert _invoke(monkeypatch, _event(video, title="Locked Clip")) == 1
        err = capsys.readouterr().err
        assert "another youtube upload" in err.lower()
        assert env["fake"].requests == []
        assert state_file.read_text(encoding="utf-8") == initial_text

    assert _invoke(monkeypatch, _event(video, title="Locked Clip")) == 0
    assert [r["method"] for r in env["fake"].requests] == ["POST", "POST", "PUT"]
    assert json.loads(state_file.read_text(encoding="utf-8")) == {
        **initial_state,
        sha: {"video_id": "vid123abc"},
    }
