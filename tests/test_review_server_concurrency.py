"""Concurrency, lock isolation, and socket-timeout regression tests for review servers (#190)."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import threading
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_feedback_outline import outline_project as outline_project

from yap_studio import ffmpeg
from yap_studio.errors import OutputPathError
from yap_studio.review.media import KnownMedia, ReviewMedia, file_identity
from yap_studio.review.outline_server import OutlineServer
from yap_studio.review.server import ReviewServer
from yap_studio.review.store import ReviewStore


def _make_media(path: Path, payload: bytes) -> tuple[ReviewMedia, str]:
    path.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    media = ReviewMedia(
        path=path,
        name=path.name,
        duration_s=10.0,
        width=1080,
        height=1920,
        cfr=True,
        fps=Fraction(30, 1),
        codec="h264",
    )
    return media, sha


def _open_stalled_get(
    host: str, port: int, target: str, *, extra_headers: str = "",
) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(5.0)
    # Set receive buffer BEFORE connect() so TCP advertises a tiny window from the handshake.
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    except OSError:
        pass
    sock.connect((host, port))
    request = (
        f"GET {target} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"{extra_headers}"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    sock.sendall(request)
    # Read just the response headers and stop reading mid-body without closing.
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(256)
        if not chunk:
            break
        buf += chunk
    assert buf.startswith((b"HTTP/1.0 20", b"HTTP/1.1 20")), (
        f"unexpected response start: {buf[:80]!r}"
    )
    return sock


def _http_request(
    port: int,
    method: str,
    target: str,
    *,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 2.0,
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        req_headers = dict(headers or {})
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        conn.request(method, target, body=payload, headers=req_headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _new_handler_threads(baseline: set[int]) -> list[threading.Thread]:
    return [
        t for t in threading.enumerate()
        if t.is_alive() and t.ident not in baseline and "process_request_thread" in t.name
    ]


def _wait_for_threads_exit(baseline: set[int], timeout: float = 2.5) -> list[threading.Thread]:
    deadline = time.monotonic() + timeout
    while _new_handler_threads(baseline) and time.monotonic() < deadline:
        time.sleep(0.05)
    return _new_handler_threads(baseline)


def test_stalled_media_clients_do_not_block_api_and_reap_after_socket_timeout(
    tmp_path: Path,
) -> None:
    """Issue #190 synthetic acceptance test: stalled media peers time out cleanly."""
    payload = b"x" * (6 * 1024 * 1024)
    media, sha = _make_media(tmp_path / "clip.mp4", payload)
    store = ReviewStore(tmp_path / "data")
    baseline = {t.ident for t in threading.enumerate() if t.ident is not None}
    server = ReviewServer(
        media, sha, None, store, token="tok-190", socket_timeout=0.5,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stalled: list[socket.socket] = []
    try:
        for _ in range(3):
            stalled.append(
                _open_stalled_get(
                    "127.0.0.1",
                    server.port,
                    "/media?t=tok-190",
                    extra_headers=f"Range: bytes=0-{len(payload) - 1}\r\n",
                )
            )
        assert len(_new_handler_threads(baseline)) >= 3, "expected stalled media handlers alive"

        start = time.monotonic()
        post_status, _ = _http_request(
            server.port,
            "POST",
            "/api/comments",
            body={"text": "Tighten join", "start_frame": 10},
            headers={"X-Yap-Token": "tok-190"},
            timeout=2.0,
        )
        assert post_status == 201
        api_status, api_body = _http_request(
            server.port, "GET", "/api/review?t=tok-190", timeout=2.0,
        )
        assert api_status == 200
        assert len(json.loads(api_body)["comments"]) == 1
        media_status, media_body = _http_request(
            server.port,
            "GET",
            "/media?t=tok-190",
            headers={"Range": "bytes=0-999"},
            timeout=2.0,
        )
        assert media_status == 206
        assert len(media_body) == 1000
        assert time.monotonic() - start < 2.0

        leftover = _wait_for_threads_exit(baseline, timeout=2.5)
        assert leftover == [], f"stalled request threads stayed blocked: {leftover}"
    finally:
        for sock in stalled:
            sock.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        _wait_for_threads_exit(baseline, timeout=2.0)


def test_stalled_thumbnail_client_does_not_wedge_thumbnail_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_thumbnail_lock must not be held across socket writes or ffmpeg execution."""
    media, sha = _make_media(tmp_path / "clip.mp4", b"0123456789" * 1024)
    big_jpeg = b"\xff\xd8" + (b"\x00" * (6 * 1024 * 1024)) + b"\xff\xd9"
    monkeypatch.setattr(
        ffmpeg, "run", lambda *_args, **_kwargs: SimpleNamespace(stdout=big_jpeg),
    )
    store = ReviewStore(tmp_path / "data")
    baseline = {t.ident for t in threading.enumerate() if t.ident is not None}
    # socket_timeout (2.0s) > latency bound (0.8s) so socket timeout cannot mask a held lock.
    server = ReviewServer(
        media, sha, None, store, token="tok-thumb", socket_timeout=2.0,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stalled: socket.socket | None = None
    try:
        stalled = _open_stalled_get("127.0.0.1", server.port, "/api/thumbnail?t=tok-thumb")
        assert len(_new_handler_threads(baseline)) >= 1
        start = time.monotonic()
        status, body = _http_request(
            server.port, "GET", "/api/thumbnail?t=tok-thumb", timeout=1.5,
        )
        assert status == 200
        assert len(body) == len(big_jpeg)
        assert time.monotonic() - start < 0.8
    finally:
        if stalled is not None:
            stalled.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        _wait_for_threads_exit(baseline, timeout=2.5)


def test_concurrent_thumbnail_failure_shares_outcome_without_retry_convoy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent thumbnail waiters share a failed flight instead of serially re-running ffmpeg."""
    media, sha = _make_media(tmp_path / "clip.mp4", b"0123456789" * 1024)
    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def empty_ffmpeg(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(timeout=3.0)
        return SimpleNamespace(stdout=b"")

    monkeypatch.setattr(ffmpeg, "run", empty_ffmpeg)
    store = ReviewStore(tmp_path / "data")
    baseline = {t.ident for t in threading.enumerate() if t.ident is not None}
    server = ReviewServer(media, sha, None, store, token="tok-fail", socket_timeout=3.0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        statuses: list[int] = []

        def fetch():
            status, _ = _http_request(
                server.port, "GET", "/api/thumbnail?t=tok-fail", timeout=3.0,
            )
            statuses.append(status)

        t1 = threading.Thread(target=fetch)
        t2 = threading.Thread(target=fetch)
        t1.start()
        assert entered.wait(timeout=2.0)
        flight = server._thumbnail_inflight[sha]
        joined = threading.Event()
        real_wait = flight.event.wait

        def spy_wait(timeout: float | None = None) -> bool:
            joined.set()
            return real_wait(timeout=timeout)

        flight.event.wait = spy_wait  # type: ignore[method-assign]
        t2.start()
        assert joined.wait(timeout=2.0)
        release.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        assert statuses == [422, 422]
        assert calls == 1
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        _wait_for_threads_exit(baseline, timeout=2.0)


@pytest.mark.skipif(os.name == "nt", reason="POSIX flock timeout test")
def test_review_store_posix_write_lock_times_out_without_blocking_reads_and_maps_503(
    tmp_path: Path,
) -> None:
    """External .lock contention times out cleanly (503) without blocking in-process reads."""
    import fcntl

    root = tmp_path / "data"
    root.mkdir(parents=True, exist_ok=True)
    media, sha = _make_media(tmp_path / "clip.mp4", b"0123456789")
    facts = media.facts(sha)
    store = ReviewStore(root, lock_timeout_s=0.35)
    store.add_comment(sha, facts, {"text": "initial", "start_frame": 1})

    lock_fd = os.open(root / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    baseline = {t.ident for t in threading.enumerate() if t.ident is not None}
    server = ReviewServer(media, sha, None, store, token="tok-lock", socket_timeout=2.0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        write_status: list[int] = []
        write_thread = threading.Thread(
            target=lambda: write_status.append(
                _http_request(
                    server.port,
                    "POST",
                    "/api/comments",
                    body={"text": "blocked", "start_frame": 2},
                    headers={"X-Yap-Token": "tok-lock"},
                    timeout=2.0,
                )[0]
            ),
        )
        write_thread.start()
        # While the write waits on the external .lock, in-process reads must remain fast.
        time.sleep(0.05)
        read_start = time.monotonic()
        assert len(store.comments(sha)) == 1
        assert time.monotonic() - read_start < 0.15

        write_thread.join(timeout=2.0)
        assert write_status == [503]

        # Direct store call also raises OutputPathError(code="review_locked").
        with pytest.raises(OutputPathError) as raised:
            store.add_comment(sha, facts, {"text": "blocked2", "start_frame": 3})
        assert raised.value.code == "review_locked"
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        _wait_for_threads_exit(baseline, timeout=2.0)


def test_known_media_does_not_hold_lock_across_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KnownMedia._lock must not block other threads while hashing a replaced file."""
    first = tmp_path / "a.mp4"
    second = tmp_path / "b.mp4"
    first.write_bytes(b"first-content")
    second.write_bytes(b"second-content")
    sha1 = hashlib.sha256(b"first-content").hexdigest()
    sha2 = hashlib.sha256(b"second-content").hexdigest()
    id1 = file_identity(first)
    id2 = file_identity(second)
    assert id1 is not None and id2 is not None
    stale_id1 = (id1[0], id1[1] + 1, id1[2], id1[3], id1[4])
    known = KnownMedia()

    entered_hash = threading.Event()
    release_hash = threading.Event()

    import yap_studio.review.media as media_mod

    real_hash = media_mod._hash_stream

    def slow_hash(stream):
        entered_hash.set()
        assert release_hash.wait(timeout=3.0)
        return real_hash(stream)

    monkeypatch.setattr(media_mod, "_hash_stream", slow_hash)
    result1: list[bool] = []
    worker = threading.Thread(
        target=lambda: result1.append(known.changed(first, sha1, stale_id1)),
        daemon=True,
    )
    worker.start()
    assert entered_hash.wait(timeout=2.0)

    started = time.monotonic()
    assert known.changed(second, sha2, id2) is False
    assert time.monotonic() - started < 0.5

    release_hash.set()
    worker.join(timeout=2.0)
    assert result1 == [False]


def test_outline_server_stalled_post_body_does_not_block_reads_and_reaps(
    outline_project: Path,
) -> None:
    """OutlineServer must not hold _requests across socket reads and must time out dead peers."""
    baseline = {t.ident for t in threading.enumerate() if t.ident is not None}
    # socket_timeout (1.2s) > latency bound (0.5s) so timeout cannot mask a held lock.
    server = OutlineServer(outline_project, token="tok-outline", socket_timeout=1.2)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stalled: socket.socket | None = None
    try:
        stalled = socket.create_connection(("127.0.0.1", server.port), timeout=5.0)
        stalled.sendall(
            f"POST /api/outline/notes HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{server.port}\r\n"
            f"X-Yap-Token: tok-outline\r\n"
            f"Content-Length: 128\r\n"
            f"Connection: close\r\n\r\n".encode("ascii")
        )
        deadline = time.monotonic() + 2.0
        while not _new_handler_threads(baseline) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert _new_handler_threads(baseline), "expected stalled outline POST handler alive"

        start = time.monotonic()
        status, body = _http_request(
            server.port, "GET", "/api/outline?t=tok-outline", timeout=1.0,
        )
        assert status == 200
        assert "outline" in json.loads(body)
        assert time.monotonic() - start < 0.5

        leftover = _wait_for_threads_exit(baseline, timeout=2.5)
        assert leftover == []
    finally:
        if stalled is not None:
            stalled.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        _wait_for_threads_exit(baseline, timeout=2.0)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True])
def test_invalid_timeouts_are_rejected(tmp_path: Path, outline_project: Path, bad: object) -> None:
    media, sha = _make_media(tmp_path / "clip.mp4", b"0123456789")
    store = ReviewStore(tmp_path / "data")
    with pytest.raises(ValueError, match="lock_timeout_s"):
        ReviewStore(tmp_path / "bad-data", lock_timeout_s=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="socket_timeout"):
        ReviewServer(media, sha, None, store, socket_timeout=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="socket_timeout"):
        OutlineServer(outline_project, socket_timeout=bad)  # type: ignore[arg-type]
