"""Upload approved horizontal videos as private YouTube drafts."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import threading
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, TextIO
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from yap_studio import ffmpeg
from yap_studio.errors import InputError, YapError
from yap_studio.local_http import LocalHTTPServer
from yap_studio.review.store import data_dir
from yap_studio.style.library import config_root
from yap_studio.taste.covers import is_cover

if TYPE_CHECKING:
    from yap_studio.feedback.versions import VersionManifest

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
LOGIN_TIMEOUT_S = 300

_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
_PRIVACY_STATUS = "private"
_STUDIO_URL = "https://studio.youtube.com/video/{}/edit"
_CREDENTIAL_KEYS = ("client_id", "client_secret", "refresh_token")
_SIGNED_IN_HTML = (
    "<!doctype html><title>Signed in</title>"
    "<p>Signed in. You can close this tab.</p>\n"
)
_SIGN_IN_FAILED_HTML = (
    "<!doctype html><title>Sign-in failed</title>"
    "<p>Sign-in failed. You can close this tab.</p>\n"
)
_VERSION_DIR = re.compile(r"v[1-9][0-9]*")
_RANGE_HEADER = re.compile(r"bytes=0-(\d+)", re.I)
_SHA256 = re.compile(r"[0-9a-f]{64}", re.I)
_HASH_CHUNK_SIZE = 1024 * 1024
_NON_VIDEO_REASONS = frozenset({
    "no audio or video stream",
    "ffmpeg cannot decode it as audio or video",
})
_REQUEST_TIMEOUT_S = 30
_UPLOAD_TIMEOUT_S = 120


class _UserError(Exception):
    """Non-retryable input or configuration error (exit 2)."""


class _UploadError(Exception):
    """Transient HTTP or network failure (exit 1 so the watcher retries)."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _opener():
    return build_opener(ProxyHandler({}), _NoRedirect())


def _clean_text(value: str) -> str:
    return value.replace("<", "").replace(">", "")


def _clean_title(value: str) -> str:
    return _clean_text(value).strip()[:100].strip()


def _load_event(stream: TextIO) -> tuple[dict, str]:
    raw = stream.read()
    try:
        event = json.loads(raw)
    except ValueError as exc:
        raise _UserError(f"expected a decision event JSON object on stdin ({exc})") from exc
    if not isinstance(event, dict):
        raise _UserError("expected a decision event JSON object on stdin")
    return event, raw


def _parse_sha(event: dict) -> str:
    raw_sha = event.get("sha")
    if not isinstance(raw_sha, str) or not _SHA256.fullmatch(raw_sha):
        raise _UserError("decision event must carry a 64-hex sha")
    return raw_sha.lower()


def _sha256_stream(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(_HASH_CHUNK_SIZE), b""):
        digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _open_approved(path: Path, expected_sha: str) -> Iterator[BinaryIO]:
    try:
        stream = path.open("rb")
    except FileNotFoundError as exc:
        raise _UserError(f"video file not found: {path}") from exc
    except OSError as exc:
        raise _UserError(f"cannot read {path}: {exc}") from exc
    try:
        try:
            actual_sha = _sha256_stream(stream)
        except OSError as exc:
            raise _UserError(f"cannot read {path}: {exc}") from exc
        if not secrets.compare_digest(actual_sha, expected_sha):
            raise _UserError(
                f"{path} changed after it was approved; "
                "approve the new file to send it. Nothing was sent."
            )
        yield stream
    finally:
        stream.close()


def _credentials_path() -> Path:
    return config_root() / "youtube-oauth.json"


def _missing_credentials_error(path: Path) -> _UserError:
    keys = ", ".join(_CREDENTIAL_KEYS)
    return _UserError(
        f"YouTube credentials missing or incomplete in {path} (need {keys}). "
        "Nothing was uploaded. Run `yap-studio hooks youtube-draft --login` to sign in."
    )


def _load_credentials(path: Path) -> dict[str, str]:
    try:
        info = path.stat()
    except FileNotFoundError as exc:
        raise _missing_credentials_error(path) from exc
    except OSError as exc:
        raise _UserError(f"cannot read {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise _missing_credentials_error(path)
    if os.name != "nt":
        mode = stat.S_IMODE(info.st_mode)
        if mode & 0o077:
            raise _UserError(
                f"{path} is readable by group or others (mode {mode:04o}); "
                f"run chmod 600 {path}"
            )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _missing_credentials_error(path) from exc
    if not isinstance(data, dict):
        raise _missing_credentials_error(path)
    creds: dict[str, str] = {}
    for key in _CREDENTIAL_KEYS:
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise _missing_credentials_error(path)
        creds[key] = value
    return creds


def _load_state(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise _UserError(f"cannot read {path}: expected a JSON object ({exc})") from exc
    if not isinstance(data, dict):
        raise _UserError(f"cannot read {path}: expected a JSON object")
    return data


def _write_private_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    while True:
        temporary = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(temporary, flags, 0o600)
        except FileExistsError:
            continue
        break
    try:
        with os.fdopen(fd, "wb") as stream:
            if os.name != "nt":
                os.fchmod(stream.fileno(), 0o600)
            stream.write(payload)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _save_state(path: Path, state: dict) -> None:
    _write_private_json(path, state)


@contextmanager
def _upload_lock(lock_path: Path) -> Iterator[None]:
    # Windows has no flock. Keep uploads usable there without a process lock.
    if os.name == "nt":
        yield
        return
    import fcntl

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise _UploadError(
                "another YouTube upload is running; this one will retry"
            ) from exc
        yield
    finally:
        os.close(fd)


def _load_client_secrets(path: Path) -> tuple[str, str]:
    resolved = path.expanduser()
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _UserError(f"cannot read client secrets {resolved}: {exc}") from exc
    if not isinstance(data, dict):
        raise _UserError(
            f"{resolved} is not a Google OAuth client secrets file; "
            "create a Desktop app OAuth client in Google Cloud Console"
        )
    installed = data.get("installed")
    if not isinstance(installed, dict):
        if "web" in data:
            raise _UserError(
                f"{resolved} is a web OAuth client; "
                "create a Desktop app OAuth client in Google Cloud Console instead"
            )
        raise _UserError(
            f"{resolved} is missing an 'installed' section; "
            "create a Desktop app OAuth client in Google Cloud Console"
        )
    client_id = installed.get("client_id")
    client_secret = installed.get("client_secret")
    if (
        not isinstance(client_id, str)
        or not client_id.strip()
        or not isinstance(client_secret, str)
        or not client_secret.strip()
    ):
        raise _UserError(
            f"{resolved} is missing client_id or client_secret; "
            "create a Desktop app OAuth client in Google Cloud Console"
        )
    return client_id, client_secret


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _wait_for_callback(client_id: str, state: str, code_challenge: str) -> tuple[str, str]:
    done = threading.Event()
    result: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def _send_html(self, status: int, body: str) -> None:
            payload = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path != "/":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if done.is_set():
                self.send_response(410)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            query = parse_qs(parsed.query, keep_blank_values=True)
            if "error" in query:
                error = query["error"][0] or "unknown error"
                description = query.get("error_description", [""])[0].strip()
                detail = f"{error}: {description}" if description else error
                result["error"] = f"Google sign-in failed: {detail}"
                self._send_html(400, _SIGN_IN_FAILED_HTML)
                done.set()
                return
            if "code" not in query and "state" not in query:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            received_state = query.get("state", [""])[0]
            code = query.get("code", [""])[0]
            if not secrets.compare_digest(received_state, state):
                result["error"] = "OAuth state mismatch; try signing in again"
                self._send_html(400, _SIGN_IN_FAILED_HTML)
                done.set()
                return
            if not code:
                result["error"] = "OAuth callback missing authorization code"
                self._send_html(400, _SIGN_IN_FAILED_HTML)
                done.set()
                return
            result["code"] = code
            self._send_html(200, _SIGNED_IN_HTML)
            done.set()

        def log_message(self, *args: object) -> None:
            pass

    server = LocalHTTPServer(("127.0.0.1", 0), Handler)
    redirect_uri = f"http://127.0.0.1:{server.server_port}/"
    query = urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": _UPLOAD_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    })
    separator = "&" if "?" in AUTH_URL else "?"
    auth_url = f"{AUTH_URL}{separator}{query}"

    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    try:
        print(f"Open this URL to sign in:\n{auth_url}", flush=True)
        try:
            webbrowser.open(auth_url)
        except (webbrowser.Error, OSError):
            pass
        if not done.wait(timeout=LOGIN_TIMEOUT_S):
            raise _UserError(f"timed out waiting for sign-in after {LOGIN_TIMEOUT_S}s")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    if "error" in result:
        raise _UserError(result["error"])
    return result["code"], redirect_uri


def _exchange_code(
    client_id: str,
    client_secret: str,
    code: str,
    code_verifier: str,
    redirect_uri: str,
) -> str:
    body = urlencode({
        "client_id": client_id,
        "client_secret": client_secret,
        "code": code,
        "code_verifier": code_verifier,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    }).encode("utf-8")
    request = Request(
        TOKEN_URL,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with _opener().open(request, timeout=_REQUEST_TIMEOUT_S) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise _UploadError(_http_error_message("token exchange failed", exc)) from exc
    except (URLError, HTTPException, OSError, UnicodeDecodeError, ValueError) as exc:
        raise _UploadError(f"token exchange failed: {exc}") from exc
    refresh_token = payload.get("refresh_token") if isinstance(payload, dict) else None
    if not isinstance(refresh_token, str) or not refresh_token.strip():
        raise _UserError(
            "Google did not return a refresh_token. "
            "Revoke this app's access in your Google Account and run --login again."
        )
    return refresh_token


def login(client_secrets: Path | str) -> int:
    """Sign in with a Google Desktop app client secrets file and save credentials."""
    client_id, client_secret = _load_client_secrets(Path(client_secrets))
    state = secrets.token_urlsafe(32)
    code_verifier, code_challenge = _pkce_pair()
    code, redirect_uri = _wait_for_callback(client_id, state, code_challenge)
    refresh_token = _exchange_code(client_id, client_secret, code, code_verifier, redirect_uri)
    creds_path = _credentials_path()
    _write_private_json(
        creds_path,
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
        },
    )
    print(f"Saved YouTube credentials to {creds_path}. Nothing was uploaded.")
    return 0


def _matched_version(path: Path, sha: str) -> VersionManifest | None:
    resolved = path.resolve()
    if (
        resolved.parent.parent.name != "versions"
        or not _VERSION_DIR.fullmatch(resolved.parent.name)
    ):
        return None
    from yap_studio.feedback.versions import find_version_by_media

    try:
        return find_version_by_media(resolved.parent.parent.parent, sha)
    except (YapError, OSError):
        return None


def _project_name(path: Path) -> str | None:
    resolved = path.resolve()
    if resolved.parent.name != "final":
        return None
    project_file = resolved.parent.parent / "project.json"
    if not project_file.is_file():
        return None
    try:
        data = json.loads(project_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict):
        name = data.get("name")
        if isinstance(name, str) and name.strip():
            return name
    return None


def _metadata(path: Path, sha: str, event: dict) -> tuple[str, str]:
    manifest = _matched_version(path, sha)
    raw_title: str | None = None
    if manifest is not None:
        raw_title = manifest.project
    else:
        raw_title = _project_name(path)
    if not raw_title:
        event_title = event.get("title")
        if isinstance(event_title, str) and event_title.strip():
            raw_title = event_title
    title = _clean_title(raw_title or "") or _clean_title(path.stem) or "Untitled"

    chapters_path = path.with_suffix(".chapters.txt")
    raw_description: str | None = None
    if chapters_path.is_file():
        try:
            raw_description = chapters_path.read_text(encoding="utf-8")
        except OSError:
            raw_description = None
    elif manifest is not None:
        from yap_studio.youtube_chapters import version_chapters

        try:
            raw_description = version_chapters(manifest)
        except (YapError, OSError):
            raw_description = None
    return title, _clean_text(raw_description or "")


def _http_error_message(context: str, exc: HTTPError) -> str:
    try:
        exc.read()
    except OSError:
        pass
    finally:
        exc.close()
    reason = f" {exc.reason}" if exc.reason else ""
    return f"{context}: HTTP {exc.code}{reason}"


def _parse_video_id(body: bytes) -> str:
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise _UploadError(f"YouTube upload returned invalid JSON ({exc})") from exc
    if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not data["id"]:
        raise _UploadError("YouTube upload response missing video id")
    return data["id"]


def _refresh_token(creds: dict[str, str]) -> str:
    body = urlencode({
        "client_id": creds["client_id"],
        "client_secret": creds["client_secret"],
        "refresh_token": creds["refresh_token"],
        "grant_type": "refresh_token",
    }).encode("utf-8")
    request = Request(
        TOKEN_URL,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with _opener().open(request, timeout=_REQUEST_TIMEOUT_S) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise _UploadError(_http_error_message("token refresh failed", exc)) from exc
    except (URLError, HTTPException, OSError, UnicodeDecodeError, ValueError) as exc:
        raise _UploadError(f"token refresh failed: {exc}") from exc
    token = payload.get("access_token") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token:
        raise _UploadError("token refresh response missing access_token")
    return token


def _create_session(token: str, title: str, description: str, size: int) -> str:
    body = json.dumps({
        "snippet": {"title": title, "description": description},
        "status": {"privacyStatus": _PRIVACY_STATUS},
    }).encode("utf-8")
    url = f"{UPLOAD_URL}?uploadType=resumable&part=snippet,status"
    request = Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": "video/mp4",
            "X-Upload-Content-Length": str(size),
        },
        method="POST",
    )
    try:
        with _opener().open(request, timeout=_REQUEST_TIMEOUT_S) as response:
            location = response.headers.get("Location")
    except HTTPError as exc:
        raise _UploadError(_http_error_message("failed to start upload session", exc)) from exc
    except (URLError, HTTPException, OSError) as exc:
        raise _UploadError(f"failed to start upload session: {exc}") from exc
    if not location:
        raise _UploadError("upload session response missing Location header")
    return urljoin(UPLOAD_URL, location)


def _query_session(session_url: str, token: str, size: int) -> tuple[str, str | int | None]:
    request = Request(
        session_url,
        data=b"",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Length": "0",
            "Content-Range": f"bytes */{size}",
        },
        method="PUT",
    )
    try:
        with _opener().open(request, timeout=_REQUEST_TIMEOUT_S) as response:
            if response.status in (200, 201):
                return "done", _parse_video_id(response.read())
            raise _UploadError(f"unexpected session status: HTTP {response.status}")
    except HTTPError as exc:
        code = exc.code
        range_header = exc.headers.get("Range") if exc.headers else None
        if code == 308:
            try:
                exc.read()
            except OSError:
                pass
            finally:
                exc.close()
            if not range_header:
                return "resume", 0
            match = _RANGE_HEADER.fullmatch(range_header.strip())
            if not match:
                raise _UploadError(
                    f"invalid Range header from upload session: {range_header}"
                ) from None
            offset = int(match.group(1)) + 1
            if offset >= size:
                raise _UploadError(
                    f"upload session Range exceeds file size: {range_header}"
                ) from None
            return "resume", offset
        if code in (404, 410):
            try:
                exc.read()
            except OSError:
                pass
            finally:
                exc.close()
            return "expired", None
        raise _UploadError(_http_error_message("upload status query failed", exc)) from exc
    except (URLError, HTTPException, OSError) as exc:
        raise _UploadError(f"upload status query failed: {exc}") from exc


def _put_file(
    session_url: str,
    token: str,
    stream: BinaryIO,
    size: int,
    *,
    offset: int,
    resuming: bool,
) -> str:
    remaining = size - offset
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "video/mp4",
        "Content-Length": str(remaining),
    }
    if resuming:
        headers["Content-Range"] = f"bytes {offset}-{size - 1}/{size}"
    try:
        stream.seek(offset)
        request = Request(session_url, data=stream, headers=headers, method="PUT")
        with _opener().open(request, timeout=_UPLOAD_TIMEOUT_S) as response:
            if response.status not in (200, 201):
                raise _UploadError(f"upload returned unexpected HTTP {response.status}")
            return _parse_video_id(response.read())
    except HTTPError as exc:
        raise _UploadError(_http_error_message("video upload failed", exc)) from exc
    except (URLError, HTTPException, OSError) as exc:
        raise _UploadError(f"video upload failed: {exc}") from exc


def _run_vertical(argv: list[str], path: Path, raw_event: str) -> int:
    try:
        result = subprocess.run(
            [*argv, str(path)],
            input=raw_event,
            text=True,
            encoding="utf-8",
        )
    except OSError as exc:
        raise _UserError(f"cannot run vertical scheduler {argv[0]}: {exc}") from exc
    return result.returncode


def run(vertical: list[str] | None = None, *, stdin: TextIO | None = None) -> int:
    """Handle one decision event from stdin."""
    if vertical is not None and (not vertical or not vertical[0]):
        raise _UserError("--vertical requires a program to run")

    event, raw_event = _load_event(sys.stdin if stdin is None else stdin)

    decision = event.get("decision")
    if decision != "approved":
        print(f"Skipping {decision or 'unknown'} decision.", file=sys.stderr)
        return 0

    media = event.get("media")
    if media == "cover":
        print("Skipping cover image.", file=sys.stderr)
        return 0
    if media not in (None, "video"):
        print(f"Skipping non-video media ({media}).", file=sys.stderr)
        return 0

    raw_path = event.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise _UserError("decision event has no file path")
    path = Path(raw_path).expanduser()
    if not path.is_file():
        raise _UserError(f"video file not found: {path}")

    if is_cover(path):
        print(f"Skipping cover image: {path.name}", file=sys.stderr)
        return 0

    try:
        info = ffmpeg.probe(path, count_frames=False)
    except InputError as exc:
        if exc.reason in _NON_VIDEO_REASONS:
            print(f"Skipping non-video file: {path.name}", file=sys.stderr)
            return 0
        raise _UserError(str(exc)) from exc
    except (YapError, OSError) as exc:
        raise _UserError(str(exc)) from exc

    if not getattr(info, "has_video", True):
        print(f"Skipping non-video file: {path.name}", file=sys.stderr)
        return 0

    sha = _parse_sha(event)

    if info.orientation != "horizontal":
        if vertical is not None:
            with _open_approved(path, sha):
                pass
            return _run_vertical(vertical, path, raw_event)
        label = info.orientation or "non-horizontal"
        print(f"Skipping {label} video {path.name}: no scheduler command.", file=sys.stderr)
        return 0

    state_path = data_dir() / "youtube-drafts.json"
    with _upload_lock(state_path.with_name("youtube-drafts.lock")):
        state = _load_state(state_path)
        entry = state.get(sha)
        if isinstance(entry, dict):
            existing_id = entry.get("video_id")
            if isinstance(existing_id, str) and existing_id:
                print(f"Already uploaded to YouTube: {_STUDIO_URL.format(existing_id)}")
                return 0

        # shortcut: reusing the open handle blocks rename swaps, not in-place overwrites during
        # send; copy to a private file first if uploads need to guard against concurrent in-place
        # edits.
        with _open_approved(path, sha) as stream:
            creds = _load_credentials(_credentials_path())
            size = os.fstat(stream.fileno()).st_size
            if size <= 0:
                raise _UserError(f"video file is empty: {path}")

            title, description = _metadata(path, sha, event)
            token = _refresh_token(creds)

            session_url: str | None = None
            offset = 0
            resuming = False
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("session"), str)
                and entry["session"]
                and type(entry.get("size")) is int
                and entry["size"] == size
            ):
                status, value = _query_session(entry["session"], token, size)
                if status == "done" and isinstance(value, str):
                    state[sha] = {"video_id": value}
                    _save_state(state_path, state)
                    print(
                        f"Uploaded {title} to YouTube as a private draft: "
                        f"{_STUDIO_URL.format(value)}"
                    )
                    return 0
                if status == "resume" and isinstance(value, int):
                    session_url = entry["session"]
                    offset = value
                    resuming = True

            if session_url is None:
                session_url = _create_session(token, title, description, size)
                state[sha] = {"session": session_url, "size": size}
                _save_state(state_path, state)

            video_id = _put_file(
                session_url, token, stream, size, offset=offset, resuming=resuming
            )
        state[sha] = {"video_id": video_id}
        _save_state(state_path, state)
        print(f"Uploaded {title} to YouTube as a private draft: {_STUDIO_URL.format(video_id)}")
        return 0


def _command(args: argparse.Namespace) -> int:
    try:
        if args.login is not None:
            if args.vertical is not None:
                raise _UserError("--login cannot be combined with --vertical")
            return login(args.login)
        return run(vertical=args.vertical)
    except _UserError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except _UploadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register `yap-studio hooks youtube-draft` under the hooks command."""
    parser = subparsers.add_parser(
        "youtube-draft",
        help="upload approved horizontal videos as private YouTube drafts",
    )
    parser.add_argument(
        "--login",
        type=Path,
        metavar="CLIENT_SECRETS",
        help="sign in with a Google Desktop app client secrets JSON and save credentials",
    )
    parser.add_argument(
        "--vertical",
        nargs=argparse.REMAINDER,
        metavar="PROGRAM [ARGS...]",
        help="run this command for non-horizontal videos, appending the file path",
    )
    parser.set_defaults(func=_command)
