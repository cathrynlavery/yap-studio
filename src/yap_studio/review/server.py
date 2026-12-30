"""Loopback HTTP server for local video reviews."""

from __future__ import annotations

import errno
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import socketserver
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from fractions import Fraction
from html import escape
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from yap_studio import ffmpeg, paths, receipt, voice
from yap_studio.brief import load_brief
from yap_studio.captions import _stripped
from yap_studio.checks.model import format_time
from yap_studio.covers import feed_library
from yap_studio.covers.parts import (
    CoverFeed,
    CoverParts,
    RenderError,
    load_parts,
    render_parts,
    save_choice,
)
from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.feedback.changes import series_changes
from yap_studio.feedback.clarify import (
    CarriedQuestionError,
    UnknownQuestionError,
    answer_clarification,
    answered_questions,
    pending_questions,
)
from yap_studio.feedback.moments import map_moment
from yap_studio.feedback.release import approval_record, approve, clear_approval, rollback
from yap_studio.feedback.removed import removed_ranges
from yap_studio.feedback.versions import (
    VersionError,
    current_version,
    find_version_by_media,
    load_version,
    version_brief,
    version_brief_checks,
    version_layers,
    version_report,
)
from yap_studio.homepage import bridge as home_bridge
from yap_studio.local_http import LocalHTTPServer
from yap_studio.project.lock import project_lock, write_json_cas
from yap_studio.project.model import CutWord, CutWords, TextHook, load_words, parse_document
from yap_studio.project.word_fixes import change_word_fix
from yap_studio.review.captions import caption_phrases
from yap_studio.review.covers_view import cover_group_name, cover_mockups
from yap_studio.review.export import (
    comment_to_dict,
    earlier_threads,
    export_filename,
    format_text,
    format_threads,
    format_threads_summary,
    series_export,
    to_export_json,
)
from yap_studio.review.findings import findings_for_media
from yap_studio.review.media import KnownMedia, ReviewMedia, file_identity
from yap_studio.review.model import (
    awaiting_answer,
    conform_comment,
    frame_at,
    frame_start,
    normalize_ask_request_id,
    normalize_ask_rev,
    normalize_input,
    sorted_comments,
)
from yap_studio.review.phone import link_label
from yap_studio.review.rounds import comment_states
from yap_studio.review.send import send_round
from yap_studio.review.series import thread_to_dict
from yap_studio.review.store import (
    AnswerConflictError,
    ReviewStore,
    RoundConflictError,
    UnknownCommentError,
    UnknownRoundError,
    round_to_dict,
)
from yap_studio.review.tabs import TabPublisher, covers_link, next_review_link, read_tabs, tab_bar
from yap_studio.review.video_map import video_map
from yap_studio.review.voice_fixes import clip_bytes, review_fixes
from yap_studio.taste import TasteRefusal, UnknownProposalError, decide, inbox_view
from yap_studio.taste.covers import is_cover, record_cover_decision
from yap_studio.voice.model import VoiceError

_STATIC = Path(__file__).parent / "static"
_STATIC_NAME = re.compile(r"[A-Za-z0-9_-]+\.(css|mjs|svg)\Z")
_COMMENT_PATH = re.compile(r"/api/comments/(c[1-9][0-9]*)\Z")
_RETRY_PATH = re.compile(r"/api/rounds/(n[1-9][0-9]*)/retry\Z")
_VIDEO_PATH = re.compile(r"/v/([1-9][0-9]*)(/.*)\Z")
_RANGE = re.compile(r"bytes=(\d*)-(\d*)\Z")
_HOST = re.compile(
    r"([A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*)(?::([0-9]+))?\Z"
)
_CSP = (
    "default-src 'self'; img-src 'self' data:; media-src 'self'; style-src 'self'; "
    "script-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)
# Served at the root so the worker's scope covers the list and every video page.
_APP_FILES = {"/sw.js", "/manifest.webmanifest"}
_STATIC_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}
_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
}
_SAFE_FILENAME_CHARACTER = re.compile(r"[^A-Za-z0-9._ -]")
_MEDIA_CHANGED_MESSAGE = (
    "The video changed on disk after this review started. "
    "Restart yap-studio review to review the new version."
)


def _list_copy(*, has_videos: bool, has_covers: bool) -> dict[str, str]:
    """Return kind-accurate headings, aria labels and summary text for the review list."""
    if has_videos and has_covers:
        return {
            "heading": "Choose a video or cover",
            "subtitle": "Open a video or cover to leave notes, approve, or scrap it.",
            "list_aria": "Videos and covers to review",
            "approved_aria": "Approved videos and covers",
            "scrapped_aria": "Scrapped videos and covers",
            "all_decided": "Every video and cover has a decision.",
        }
    if has_covers:
        return {
            "heading": "Choose a cover",
            "subtitle": "Open a cover to leave notes, approve, or scrap it.",
            "list_aria": "Covers to review",
            "approved_aria": "Approved covers",
            "scrapped_aria": "Scrapped covers",
            "all_decided": "Every cover has a decision.",
        }
    return {
        "heading": "Choose a video",
        "subtitle": "Open a video to leave notes, approve, or scrap it.",
        "list_aria": "Videos to review",
        "approved_aria": "Approved videos",
        "scrapped_aria": "Scrapped videos",
        "all_decided": "Every video has a decision.",
    }


def decision_status(decision: dict | None) -> dict | None:
    """Name a file review's decision for the list page, or None when absent."""
    if decision is None:
        return None
    if decision.get("scrapped") is not None:
        return {"state": "scrapped", "label": "Scrapped"}
    if decision["approved"] is not None:
        return {"state": "approved", "label": "Approved"}
    sent = decision["notes_sent"]
    if sent is not None and sent["fixes"]:
        fixes = sent["fixes"]
        return {"state": "sent", "label": f"Notes sent ({fixes} fix{'es' if fixes != 1 else ''})"}
    return {"state": "open", "label": "Not reviewed"}


def _file_hook(video: ReviewVideo) -> dict | None:
    if video.series or video.cover_for or is_cover(video.media.path):
        return None
    path = video.media.path
    for sidecar in (Path(f"{path}.text-hook.json"), path.with_suffix(".text-hook.json")):
        if sidecar.is_file() and not sidecar.is_symlink():
            try:
                return parse_document("text-hook", json.loads(sidecar.read_bytes())).to_dict()
            except (OSError, ValueError, YapError):
                # A broken optional plan must not block playback or the rest of the queue.
                return None
    return None


def _plan_id(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def _active_decision(store: ReviewStore, sha256: str, plan: dict | None) -> dict:
    decision = store.decision(sha256)
    hook = decision.get("text_hook")
    if hook and (not plan or hook["plan_sha256"] != _plan_id(plan)):
        del decision["text_hook"]
    return decision


def _check_groups(report: dict) -> list[dict]:
    """Send one jump per problem. The download keeps every occurrence."""
    from yap_studio.report import _CHECK_LABELS

    labels = {"platform.safe_area": "App controls may cover text or pictures",
              "captions.words": "Captions may differ from speech"}
    groups = {}
    findings = report["verify"].get("findings")
    if not isinstance(findings, list):
        return []
    for item in findings:
        if not isinstance(item, dict) or item.get("severity") not in ("warn", "fail"):
            continue
        check = str(item.get("check") or item.get("message") or "Check")
        severity = item["severity"]
        group = groups.setdefault((severity, check), {
            "label": labels.get(check, _CHECK_LABELS.get(check, check)), "severity": severity,
            "count": 0, "time_s": None,
        })
        group["count"] += 1
        time = item.get("time_s")
        first = group["time_s"]
        if type(time) in (float, int) and 0 <= time and (first is None or time < first):
            group["time_s"] = time
    echo = report["verify"].get("checks", {}).get("audio.room_echo", {})
    if echo.get("note"):
        group = groups.setdefault(("warn", "audio.room_echo"), {
            "severity": "info", "count": 1, "time_s": None,
        })
        group["label"] = echo["note"]
    return list(groups.values())


def _series_status(series: ReviewSeries, store: ReviewStore) -> dict[str, str]:
    """Name a project review's newest-version status for the list page."""
    newest = series.versions[-1]
    approval = None
    if series.project_dir is not None:
        try:
            approval = approval_record(series.project_dir, verify_media=False)
        except (InputError, ValidationError, OSError):
            # Treat an unreadable approval.json as unapproved so the list still loads.
            approval = None
    if approval is not None and approval["version"] == newest.version_id:
        return {"state": "approved", "label": "Approved"}
    if any(
        round.version == newest.number and round.status in {"sending", "sent"}
        for round in store.rounds(series.id)
    ):
        return {"state": "sent", "label": "Notes sent"}
    return {"state": "open", "label": "Not reviewed"}


def _project_folder(media_path: Path) -> Path | None:
    """Find a project folder holding project.json one or two levels above media_path."""
    try:
        base = media_path.absolute()
    except OSError:
        return None
    for candidate in (base.parent.parent, base.parent.parent.parent):
        try:
            if (candidate / "project.json").is_file():
                return candidate.resolve()
        except (OSError, RuntimeError):
            continue
    return None


def _short_parent(media_path: Path) -> tuple[Path, str] | None:
    """Return a short video's resolved parent project folder and display name, if any."""
    folder = _project_folder(media_path)
    if folder is None:
        return None
    short_path = folder / "short.json"
    try:
        if not short_path.is_file():
            return None
        data = json.loads(short_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    parent_ref = data.get("parent")
    if not isinstance(parent_ref, str) or not parent_ref.strip():
        return None
    try:
        parent_dir = (folder / parent_ref).resolve()
        if parent_dir == folder or not parent_dir.is_dir():
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    raw_name = data.get("parent_name")
    name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else parent_dir.name
    return parent_dir, name or str(parent_dir)


def _service_worker() -> bytes:
    """The offline worker, versioned by the static files so a new build replaces it."""
    names = sorted(path.name for path in _STATIC.iterdir()
                   if _STATIC_NAME.fullmatch(path.name) and path.is_file())
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8") + b"\0" + (_STATIC / name).read_bytes())
    worker = (_STATIC / "sw.js").read_text(encoding="utf-8")
    digest.update(worker.encode("utf-8"))
    return (worker.replace('"__VERSION__"', json.dumps(digest.hexdigest()[:16]))
            .replace('["__STATIC__"]', json.dumps([f"/static/{name}" for name in names]))
            .encode("utf-8"))


def accepts_query_token(method: str) -> bool:
    """Accept link tokens for GET and HEAD; writes require the token header."""
    # Links and media elements cannot send headers. The link holder is the reviewer.
    return method in {"GET", "HEAD"}


def parse_allowed_host(value: str) -> tuple[str, int | None]:
    """Validate a plain host with an optional port and normalize it for matching."""
    detail = "must be a hostname or IPv4 address, optionally with a port from 1 to 65535"
    match = _HOST.fullmatch(value)
    if match is None:
        raise ValidationError("allow-host", detail)
    name, port_text = match.groups()
    try:
        port = int(port_text) if port_text is not None else None
    except ValueError as exc:
        raise ValidationError("allow-host", detail) from exc
    if port is not None and not 1 <= port <= 65535:
        raise ValidationError("allow-host", detail)
    return name.lower(), port


class _QuietThreadingHTTPServer(LocalHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name = self.server_address[0]
        self.server_port = self.server_address[1]

    def handle_error(self, request: object, client_address: tuple[str, int]) -> None:
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


@dataclass(frozen=True)
class ReviewVersion:
    """One media identity and optional occurrence map in a review series."""

    number: int
    media: ReviewMedia
    sha256: str
    media_identity: tuple[int, int, int, int, int]
    words: CutWords | None
    version_id: str | None
    _known_media: KnownMedia = field(default_factory=KnownMedia, compare=False, repr=False)

    def _media_changed(self, stream=None) -> bool:
        return self._known_media.changed(self.media.path, self.sha256, self.media_identity, stream)


@dataclass(frozen=True)
class ReviewSeries:
    """The ordered versions served together under one video's token."""

    id: str
    versions: tuple[ReviewVersion, ...]
    project_dir: Path | None = None
    preferred_port: int | None = None


def _start_send(work: Callable[[], None]) -> None:
    threading.Thread(target=work, daemon=True).start()


@dataclass(frozen=True)
class ReviewVideo:
    """Keep a video's authorization and launch identity together."""

    media: ReviewMedia
    sha256: str
    previous_sha: str | None = None
    token: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    media_identity: tuple[int, int, int, int, int] | None = None
    series: ReviewSeries | None = None
    cover_for: dict | None = None
    _known_media: KnownMedia = field(default_factory=KnownMedia, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.series is not None:
            newest = self.series.versions[-1]
            object.__setattr__(self, "media", newest.media)
            object.__setattr__(self, "sha256", newest.sha256)
            object.__setattr__(self, "media_identity", newest.media_identity)
            object.__setattr__(self, "previous_sha", None)
        if self.media_identity is None:
            identity = file_identity(self.media.path)
            if identity is None:
                raise InputError(str(self.media.path))
            object.__setattr__(self, "media_identity", identity)

    def _media_changed(self, stream=None) -> bool:
        return self._known_media.changed(self.media.path, self.sha256, self.media_identity, stream)


@dataclass
class _ThumbnailFlight:
    """Coordinate concurrent thumbnail renders for one video without holding locks across I/O."""

    event: threading.Event = field(default_factory=threading.Event)
    payload: bytes | None = None
    error_response: tuple[int, str, str] | None = None
    exc: BaseException | None = None


class ReviewServer:
    """Serve isolated video reviews on one loopback or private-network HTTP port."""

    _socket_timeout: float = 30.0

    def __init__(
        self,
        media: ReviewMedia,
        sha256: str,
        previous_sha: str | None,
        store: ReviewStore,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
        media_identity: tuple | None = None,
        allowed_hosts: Sequence[str] = (),
        additional_videos: Sequence[ReviewVideo] = (),
        *,
        series: ReviewSeries | None = None,
        cover_for: dict | None = None,
        send_runner: Callable[[Callable[[], None]], None] | None = None,
        covers: bool = False,
        tabs: Path | None = None,
        tab: str | None = None,
        no_covers: bool = False,
        socket_timeout: float = 30.0,
        list_token: str | None = None,
    ) -> None:
        from yap_studio.review.phone import is_lan_address

        # A private network address serves a phone on the same Wi-Fi; the token still guards it.
        if host != "127.0.0.1" and not is_lan_address(host):
            raise ValueError("review server must bind to 127.0.0.1 or a private network address")
        if (type(socket_timeout) not in (int, float)
                or not math.isfinite(socket_timeout) or socket_timeout <= 0):
            raise ValueError("socket_timeout must be a positive number")
        self._socket_timeout = float(socket_timeout)
        self.host = host
        self._allowed_hosts = tuple(parse_allowed_host(entry) for entry in allowed_hosts)
        self.store = store
        self.covers, self.tabs, self.tab = covers, tabs, tab
        # Unattached stills on a video list remain ordinary items.
        self.no_covers = no_covers
        self.tab_publisher: TabPublisher | None = None
        self.owner = {"pid": os.getpid(), "instance": secrets.token_hex(16)}
        self._send_runner = send_runner if send_runner is not None else _start_send
        link = store.series_link(series.id) if series is not None else None
        self.token = token if token is not None else (
            link["token"] if link is not None else secrets.token_urlsafe(24)
        )
        first = ReviewVideo(
            media, sha256, previous_sha, self.token, media_identity, series, cover_for=cover_for,
        )
        self.media, self.sha256, self.previous_sha = first.media, first.sha256, first.previous_sha
        self.series = first.series
        self.cover_for = first.cover_for
        self.phone: dict | None = None
        self._media_identity = first.media_identity
        self._known_media = first._known_media
        self.videos = (
            first,
            *additional_videos,
        )
        if len({video.sha256 for video in self.videos}) != len(self.videos):
            raise ValidationError("media", "duplicate video; give each video's contents only once")
        if list_token is not None:
            from yap_studio.review.tokens import is_valid_token

            if not is_valid_token(list_token):
                raise ValueError("list_token must be a valid URL-safe review token")
        self.list_token = (
            list_token if list_token is not None else secrets.token_urlsafe(24)
        ) if (len(self.videos) > 1 or covers or tabs is not None) else None
        self._thumbnails: dict[str, bytes] = {}
        self._thumbnail_lock = threading.Lock()
        self._thumbnail_inflight: dict[str, _ThumbnailFlight] = {}
        self._parts_lock = threading.Lock()
        self._parts_warned: set[Path] = set()
        recovered = set()
        for video in self.videos:
            if video.series is not None and video.series.id not in recovered:
                store.recover_rounds(video.series.id, instance=self.owner["instance"])
                recovered.add(video.series.id)
        preferred = (series.preferred_port or link["port"]) if series is not None else None
        binding_port = port or preferred or 0
        try:
            self._http = _QuietThreadingHTTPServer((host, binding_port), self._handler_type())
        except OSError as exc:
            if port != 0 or not preferred or exc.errno != errno.EADDRINUSE:
                raise
            self._http = _QuietThreadingHTTPServer((host, 0), self._handler_type())
        self.port = self._http.server_port
        try:
            if series is not None and self.port:
                store.save_link_port(series.id, self.port)
        except Exception:
            self._http.server_close()
            raise
        self.list_url = (
            f"http://{self.host}:{self.port}/?t={self.list_token}"
            if self.list_token is not None else None
        )
        self.url = self.list_url or self.video_urls[0]

    @property
    def video_urls(self) -> tuple[str, ...]:
        """Return each token link in argument order."""
        origin = f"http://{self.host}:{self.port}"
        if self.list_token is None:
            return (f"{origin}/?t={self.token}",)
        return tuple(
            f"{origin}/v/{number}/?t={video.token}"
            for number, video in enumerate(self.videos, 1)
        )

    @property
    def media_identity(self) -> tuple:
        """Return the first video's identity captured before serving."""
        return self._media_identity

    def serve_forever(self) -> None:
        """Handle requests until shutdown is called from another thread."""
        self._http.serve_forever()

    def shutdown(self) -> None:
        """Stop a running server from another thread."""
        self._http.shutdown()

    def server_close(self) -> None:
        """Release the listening socket."""
        if self.tab_publisher is not None:
            self.tab_publisher.close()
        self._http.server_close()

    def list_status(self, video: ReviewVideo, decision: dict | None) -> dict | None:
        """Share list status logic with the published waiting count."""
        return (_series_status(video.series, self.store) if video.series is not None
                else decision_status(decision))

    def project(self, video: ReviewVideo, decision: dict | None, plan: dict | None) -> dict | None:
        """One ordered set of steps for both the list and the review page."""
        if self.covers or video.cover_for or is_cover(video.media.path):
            return None
        options = []
        latest = float("-inf")
        cover = {"state": "open", "label": "Open"}
        for number, option in enumerate(self.videos, 1):
            if (option.cover_for or {}).get("sha256") != video.sha256:
                continue
            options.append({"number": number, "token": option.token})
            saved = self.store.decision(option.sha256)
            status = decision_status(saved)
            stamp = ((saved["approved"] or {}).get("approved_at")
                     or (saved["scrapped"] or {}).get("scrapped_at")
                     or (saved["notes_sent"] or {}).get("sent_at"))
            if stamp and (when := datetime.fromisoformat(stamp).timestamp()) > latest:
                latest = when
                label = "picked" if status["state"] == "approved" else status["label"].lower()
                cover = {"state": status["state"], "option": len(options),
                         "label": f"option {len(options)} {label}"}
        if not plan and not options:
            return None
        steps = {"Video": self.list_status(video, decision)}
        if plan and video.series is None:
            hook = decision.get("text_hook")
            steps["Hook"] = ({"state": hook["state"], "label": {
                "approved": hook["text"], "sent": "Notes sent", "scrapped": "Scrapped",
            }[hook["state"]]} if hook else {"state": "open", "label": "Open"})
        if options:
            steps["Cover"] = cover
        return {"steps": steps, "options": options, "title": video.media.name,
                **({"plan_sha256": _plan_id(plan)} if plan else {})}

    def publish_tab(self, url: str) -> None:
        """Publish the final public list URL and keep its waiting count current."""
        def waiting() -> int:
            count = 0
            for video in self.videos:
                if video.cover_for:
                    continue
                plan = None if self.covers else _file_hook(video)
                decision = _active_decision(self.store, video.sha256, plan)
                project = self.project(video, decision, plan)
                steps = (project["steps"].values() if project
                         else [self.list_status(video, decision)])
                count += any(step and step["state"] == "open" for step in steps)
            return count

        self.tab_publisher = TabPublisher(self.tabs, self.tab, url, waiting)
        self.tab_publisher.start()

    def _media_changed(self, stream=None) -> bool:
        if not hasattr(self, "_known_media"):
            self._known_media = KnownMedia()
        return self._known_media.changed(self.media.path, self.sha256, self._media_identity,
                                         stream)

    def _accepts_host(self, host: str | None) -> bool:
        if host in {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}:
            return True
        if host == f"{self.host}:{self.port}":
            return True
        if host is None or not self._allowed_hosts:
            return False
        try:
            name, port = parse_allowed_host(host)
        except ValidationError:
            return False
        return any(
            name == allowed_name and (allowed_port is None or port == allowed_port)
            for allowed_name, allowed_port in self._allowed_hosts
        )

    def _handler_type(self) -> type[BaseHTTPRequestHandler]:
        review = self

        class Handler(BaseHTTPRequestHandler):
            timeout = getattr(review, "_socket_timeout", 30.0)
            _video: ReviewVideo | ReviewServer = review
            _selected: ReviewVideo | ReviewVersion | ReviewServer = review
            _version_number: int | None = None

            def log_message(self, _format: str, *args: object) -> None:
                pass

            def _headers(
                self,
                status: int,
                content_type: str | None,
                length: int,
                extra: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                if content_type is not None:
                    self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(length))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Cache-Control", (extra or {}).get("Cache-Control", "no-store"))
                if content_type and content_type.startswith("text/html"):
                    self.send_header("Content-Security-Policy", _CSP)
                for key, value in (extra or {}).items():
                    if key != "Cache-Control":
                        self.send_header(key, value)
                self.end_headers()

            def _bytes(
                self,
                status: int,
                payload: bytes,
                content_type: str | None = None,
                extra: dict[str, str] | None = None,
            ) -> None:
                self._headers(status, content_type, len(payload), extra)
                if self.command != "HEAD" and payload:
                    self.wfile.write(payload)

            def _json(
                self, status: int, value: object, extra: dict[str, str] | None = None
            ) -> None:
                payload = (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8")
                self._bytes(status, payload, "application/json; charset=utf-8", extra)

            def _error(
                self,
                status: int,
                kind: str,
                message: str,
                extra: dict[str, str] | None = None,
            ) -> None:
                self._json(
                    status, {"error": {"type": kind, "code": kind, "message": message}}, extra
                )

            def _body(self) -> dict:
                length_text = self.headers.get("Content-Length")
                if length_text is None or not length_text.isdecimal():
                    raise ValidationError("body", "Content-Length is required and must be valid")
                length = int(length_text)
                if length > 65536:
                    self._error(413, "payload_too_large", "request body exceeds 64 KB")
                    raise _Handled()
                try:
                    value = json.loads(self.rfile.read(length))
                except (UnicodeError, ValueError) as exc:
                    raise ValidationError("body", "must be valid JSON") from exc
                if not isinstance(value, dict):
                    raise ValidationError("body", "must be a JSON object")
                return value

            def _authorized(self, query: dict[str, list[str]], token: str | None = None) -> bool:
                supplied = self.headers.get("X-Yap-Token")
                if supplied is None and accepts_query_token(self.command):
                    supplied = query.get("t", [None])[0]
                expected = self._video.token if token is None else token
                return supplied is not None and hmac.compare_digest(
                    supplied.encode("utf-8"), expected.encode("utf-8")
                )

            def _previous(self) -> tuple | None:
                if self._video.previous_sha is None:
                    return None
                comments = review.store.comments(self._video.previous_sha)
                if not comments:
                    return None
                facts = review.store.review_facts(self._video.previous_sha)
                if facts is None:
                    facts = self._video.media.facts(self._video.previous_sha)
                conformed = [conform_comment(comment, facts) for comment in comments]
                return facts, sorted_comments(conformed)

            def _current(self) -> tuple:
                facts = self._selected.media.facts(self._selected.sha256)
                saved = review.store.comments(self._selected.sha256)
                comments = sorted_comments([conform_comment(comment, facts) for comment in saved])
                return facts, comments

            def _series_json(self) -> dict | None:
                series = self._video.series
                if series is None:
                    return None
                versions = []
                current = current_version(series.project_dir) if series.project_dir else None
                approval = approval_record(series.project_dir, verify_media=False) if (
                    series.project_dir
                ) else None
                numbers = {item.version_id: item.number for item in series.versions}
                changes_by_version: dict[str, list | None] | None = None
                if series.project_dir is not None:
                    try:
                        changes_by_version = series_changes(
                            series.project_dir, store=review.store,
                        )
                    except YapError:
                        changes_by_version = None
                for item in series.versions:
                    manifest = load_version(series.project_dir, item.version_id) if (
                        series.project_dir is not None) else None
                    report = version_report(manifest) if manifest is not None else None
                    value = {"number": item.number, "name": item.media.name,
                             "sha256": item.sha256, "version_id": item.version_id,
                             "note": manifest.note if manifest is not None else None,
                             "final": bool(manifest and
                                           manifest.media["source"].startswith("final/")),
                             "report_status": report["status"] if report else None}
                    if value["final"]:
                        value["report_subject"] = report["subject"] if report else None
                        if value["report_subject"] == "final":
                            value["check_groups"] = _check_groups(report)
                    value["youtube_chapters"] = (((report or {}).get("qa") or {}).get(
                        "youtube_chapters") if value["final"] else None)
                    raw_changes = (
                        changes_by_version.get(item.version_id)
                        if changes_by_version is not None and item.version_id is not None
                        else None
                    )
                    if raw_changes is None:
                        value["changes"] = None
                    else:
                        value["changes"] = [
                            {
                                **change,
                                "notes": [
                                    {**note, "version": numbers[note["version"]], "id": note["id"]}
                                    for note in change.get("notes") or ()
                                    if isinstance(note.get("version"), str)
                                    and note["version"] in numbers
                                    and isinstance(note.get("id"), str)
                                ],
                            }
                            for change in raw_changes
                        ]
                    value.update(duration_s=item.media.duration_s, fps=None,
                                 cfr=item.media.cfr, word_map=item.words is not None,
                                 comment_count=len(review.store.comments(item.sha256)))
                    if item.media.fps is not None:
                        value["fps"] = (
                            f"{item.media.fps.numerator}/{item.media.fps.denominator}"
                        )
                    versions.append(value)
                threads = review.store.threads(series.id, self._version_number)
                return {
                    "id": series.id,
                    "title": series.project_dir.name if series.project_dir else None,
                    "current": self._version_number, "newest": len(series.versions),
                    "current_version": numbers.get(current.id) if current else len(series.versions),
                    "approved": {"version": numbers[approval["version"]],
                                 "approved_at": approval["approved_at"],
                                 "report_status": approval["report_status"]} if (
                        approval and approval["version"] in numbers
                    ) else None,
                    "project": series.project_dir is not None,
                    "versions": versions,
                    "threads": [thread_to_dict(item) for item in threads],
                }

            def _layers(self, sha256: str, version_id: str | None = None):
                series = self._video.series
                root = series.project_dir if series is not None else next(
                    (parent for parent in self._video.media.path.parents
                     if (parent / "project.json").is_file()), None,
                )
                if root is None:
                    return None
                manifest = (load_version(root, version_id) if version_id is not None else
                            find_version_by_media(root, sha256))
                return version_layers(manifest) if manifest is not None else None

            def _text(self, facts, comments, reviewer, exported_on: date, *,
                      earlier: bool = False) -> str:
                series = self._video.series
                version = (
                    (self._version_number, len(series.versions)) if series is not None else None
                )
                version_id = (self._selected.version_id
                              if isinstance(self._selected, ReviewVersion) else None)
                text = format_text(facts, comments, reviewer, exported_on, version=version,
                                   layers=self._layers(facts.sha256, version_id))
                if series is not None:
                    threads = review.store.threads(series.id, self._version_number)
                    if threads:
                        text += "\n" + format_threads_summary(threads)
                        if earlier:
                            facts_by_version = {item.number: item.media.facts(item.sha256)
                                                for item in series.versions}
                            layers_by_version = {
                                item.number: layers for item in series.versions
                                if (layers := self._layers(item.sha256, item.version_id))
                                is not None
                            }
                            text += format_threads(
                                threads, facts_by_version, layers_by_version=layers_by_version,
                                as_of=self._version_number,
                            )
                return text

            def _review_json(self) -> dict:
                from yap_studio.homepage.link import for_path
                from yap_studio.install_info import workspace_agent

                facts, comments = self._current()
                reviewer = review.store.reviewer()
                previous = self._previous()
                series = self._series_json()
                records = [comment_to_dict(item) for item in comments]
                if series is not None:
                    if self._video.series.project_dir is not None:
                        series["questions"] = self._questions()
                        series["taste"] = self._taste_json()
                        try:
                            series["voice_fixes"] = self._voice_fixes_json()
                        except YapError as exc:
                            series["voice_fixes"] = []
                            series["voice_fixes_error"] = exc.to_dict()
                    rounds = review.store.rounds(self._video.series.id)
                    series["rounds"] = [round_to_dict(item) for item in
                                        sorted(rounds, key=lambda item: int(item.id[1:]),
                                               reverse=True)]
                    states = comment_states(comments, [item for item in rounds
                                                       if item.version == self._version_number])
                    records = [{**item, "send": states[item["id"]]} for item in records]
                earlier = None
                if previous is not None:
                    old_facts, old_comments = previous
                    earlier = {
                        "sha256": old_facts.sha256,
                        "count": len(old_comments),
                        "comments": [comment_to_dict(item) for item in old_comments],
                        "text": format_text(old_facts, old_comments, reviewer, date.today(),
                                            layers=self._layers(old_facts.sha256)),
                    }
                threads = (review.store.threads(self._video.series.id, self._version_number)
                           if series is not None else [])
                earlier_count = len(earlier_threads(threads, self._version_number))
                phone = None
                if review.phone:
                    origin = urlsplit(review.phone["url"])
                    path = urlsplit(self.path).path.removesuffix("api/review")
                    query = f"t={self._video.token}"
                    if self._version_number is not None:
                        query += f"&version={self._version_number}"
                    phone = {**review.phone, "url": origin._replace(
                        path=path, query=query, fragment="",
                    ).geturl()}
                return {
                    "agent": workspace_agent(self._video.series.project_dir)
                    if self._video.series is not None and self._video.series.project_dir is not None
                    else "claude-code",
                    "media_changed": self._selected._media_changed(),
                    "cover": {
                        **self._cover_parts_json(),
                        "mockups": [
                            {"label": label, "url": f"api/cover-mockup?view={key}"}
                            for key, label, _ in cover_mockups(self._selected.media.path)
                        ],
                        **({"for": cover_for}
                           if (cover_for := getattr(self._video, "cover_for", None)) is not None
                           else {}),
                    } if is_cover(self._selected.media.path) else None,
                    "text_hook": (plan := self._text_hook()),
                    "brief": self._brief_json(),
                    "phone": phone,
                    "home": for_path(self._video.series.project_dir
                                     if self._video.series is not None else None),
                    "media": {
                        "name": facts.name,
                        "sha256": facts.sha256,
                        "duration_s": facts.duration_s,
                        "fps": (
                            f"{facts.fps.numerator}/{facts.fps.denominator}"
                            if facts.fps is not None
                            else None
                        ),
                        "cfr": facts.cfr,
                        "codec": self._selected.media.codec,
                        "width": self._selected.media.width,
                        "height": self._selected.media.height,
                    },
                    "reviewer": reviewer,
                    "comments": records,
                    "text": self._text(facts, comments, reviewer, date.today()),
                    "text_earlier": (self._text(facts, comments, reviewer, date.today(),
                                                earlier=True) if threads else None),
                    "earlier_count": earlier_count,
                    "previous": earlier,
                    "series": series,
                    "decision": (decision := self._decision_json(plan)),
                    "project": review.project(self._video, decision, plan if not series else None),
                    "findings": findings_for_media(
                        self._selected.media.path, self._selected.sha256,
                        project_dir=(self._video.series.project_dir
                                     if self._video.series is not None else None),
                        version_id=(self._selected.version_id
                                    if self._video.series is not None else None),
                    ),
                }

            def _decision_json(self, plan: dict | None = None) -> dict | None:
                if getattr(self._video, "series", None) is not None:
                    return None
                previous = getattr(self._video, "previous_sha", None)
                return {
                    **_active_decision(review.store, self._video.sha256, plan or self._text_hook()),
                    "previous_approved": bool(
                        previous and review.store.decision(previous)["approved"]),
                }

            def _parts(self) -> CoverParts | None:
                cover = self._selected.media.path
                if not is_cover(cover):
                    return None
                try:
                    return load_parts(cover)
                except ValidationError as exc:
                    warn = False
                    with review._parts_lock:
                        if cover not in review._parts_warned:
                            review._parts_warned.add(cover)
                            warn = True
                    if warn:
                        print("Cover parts ignored: " + " ".join(str(exc).splitlines()),
                              file=sys.stderr)
                return None

            def _feed_mode(self, parts: CoverParts | None) -> tuple[bool, tuple[CoverFeed, ...]]:
                cover = self._selected.media.path
                if not is_cover(cover):
                    return False, ()
                if parts is not None and parts.feed:
                    return False, parts.feed
                if cover_mockups(cover):
                    return False, ()
                return True, ()

            def _cover_parts_json(self) -> dict:
                parts = self._parts()
                uses_library, own_feed = self._feed_mode(parts)
                if uses_library:
                    feed = []
                    for item in feed_library.pick(self._selected.sha256):
                        try:
                            ref = feed_library.feed_ref(item)
                        except OSError:
                            continue
                        feed.append({
                            "url": f"api/cover-feed?k={ref}",
                            "tile": list(item.tile),
                            "width": item.width,
                            "height": item.height,
                        })
                else:
                    feed = [
                        {"url": f"api/cover-feed?i={i}", "tile": list(item.tile),
                         "width": item.width, "height": item.height}
                        for i, item in enumerate(own_feed)
                    ]
                if parts is None:
                    return {"feed": feed} if feed else {}
                approved = review.store.decision(self._selected.sha256)["approved"]
                return {"parts": {
                    "looks": [{"id": look.id, "label": look.label, "words": look.words}
                              for look in parts.looks],
                    "words": [{"id": words.id, "lines": list(words.lines)}
                              for words in parts.words],
                    "feed": feed,
                    "selected": {"look": parts.selected[0], "words": parts.selected[1]},
                    "chosen": approved.get("cover_choice") if approved else None,
                }}

            def _cover_compose(self, query: dict[str, list[str]]) -> None:
                parts = self._parts()
                if parts is None:
                    self._error(404, "not_found", "cover parts not found")
                    return
                fields = {key: values for key, values in query.items()
                          if key not in {"t", "version"}}
                if any(len(values) != 1 for values in fields.values()):
                    raise ValidationError("cover_choice", "choose one look and one wording")
                choice = {key: values[0] for key, values in fields.items()}
                if "lines" in choice:
                    try:
                        choice["lines"] = json.loads(choice["lines"])
                    except (ValueError, RecursionError) as exc:
                        raise ValidationError("lines", "expected a JSON array of strings") from exc
                look, _, lines = parts.choice(choice)
                image = render_parts(look, lines, review.store.root)
                self._bytes(200, image.read_bytes(), "image/png",
                            {"Cache-Control": "private, max-age=3600"})

            def _cover_feed(self, query: dict[str, list[str]]) -> None:
                uses_library, own_feed = self._feed_mode(self._parts())
                keys = query.get("k", [])
                indices = query.get("i", [])
                image: Path | None = None
                if keys and not indices:
                    if (uses_library and len(keys) == 1
                            and re.fullmatch(r"[0-9a-f]{16}", keys[0])):
                        found = feed_library.find(keys[0])
                        if found is not None:
                            image = found.image
                elif indices and not keys:
                    if (len(indices) == 1 and re.fullmatch(r"[0-9]+", indices[0])
                            and len(indices[0]) <= 2 and int(indices[0]) < len(own_feed)):
                        image = own_feed[int(indices[0])].image
                if image is None:
                    self._error(404, "not_found", "cover feed not found")
                    return
                try:
                    self._bytes(200, image.read_bytes(), _MEDIA_TYPES[image.suffix.lower()])
                except OSError:
                    self._error(404, "not_found", "cover feed not found")

            def _record_cover(self, decision: str, cover_choice: dict | None = None) -> None:
                if not is_cover(self._selected.media.path):
                    return
                try:
                    record_cover_decision(
                        media_path=self._selected.media.path, media_sha256=self._selected.sha256,
                        decision=decision,
                        comments=([item for item in review.store.comments(self._selected.sha256)
                                   if not awaiting_answer(item)]
                                  if decision == "notes" else ()),
                        video=getattr(self._video, "cover_for", None),
                        cover_choice=cover_choice,
                    )
                except Exception as exc:
                    detail = " ".join(str(exc).splitlines())
                    print(f"Could not record cover taste: {detail}", file=sys.stderr)

            def _file_approve(self) -> None:
                if self.command == "DELETE":
                    review.store.clear_media_approval(self._selected.sha256)
                else:
                    body = self._body() if self.headers.get("Content-Length") is not None else {}
                    choice = None
                    if body:
                        parts = self._parts()
                        if parts is None or set(body) != {"cover_choice"}:
                            raise ValidationError("body", "must be empty or contain a cover_choice")
                        look, words_id, lines = parts.choice(body["cover_choice"])
                        choice = save_choice(self._selected.media.path, look, words_id, lines,
                                             review.store.root)
                        if self._selected._media_changed():
                            self._error(409, "media_changed", _MEDIA_CHANGED_MESSAGE)
                            return
                    review.store.approve_media(self._selected.sha256, cover_choice=choice)
                    self._record_cover("approved", choice)
                self._json(200, {"decision": self._decision_json()})

            def _file_scrap(self) -> None:
                if self.command == "DELETE":
                    review.store.clear_media_scrap(self._selected.sha256)
                else:
                    if self.headers.get("Content-Length") is not None and self._body():
                        raise ValidationError("body", "must be an empty JSON object")
                    review.store.scrap_media(self._selected.sha256)
                    self._record_cover("scrapped")
                self._json(200, {"decision": self._decision_json()})

            def _file_send(self) -> None:
                if self.headers.get("Content-Length") is not None and self._body():
                    raise ValidationError("body", "must be an empty JSON object")
                review.store.send_media_notes(self._selected.sha256)
                self._record_cover("notes")
                self._json(200, {"decision": self._decision_json()})

            def _text_hook(self) -> dict | None:
                series = self._video.series
                if series is None:
                    return None if review.covers else _file_hook(self._video)
                if series.project_dir is None:
                    return None
                target = series.project_dir / "plans/text-hook.json"
                if not target.is_file():
                    return None
                return parse_document("text-hook", json.loads(target.read_bytes())).to_dict()

            def _brief_json(self) -> dict | None:
                series = self._video.series
                if series is None or series.project_dir is None:
                    return None
                try:
                    brief = load_brief(series.project_dir)
                except YapError:
                    return None
                if brief is None:
                    return None
                made_under = None
                checks = None
                if self._selected.version_id is not None:
                    try:
                        manifest = load_version(series.project_dir, self._selected.version_id)
                    except YapError:
                        manifest = None
                    if manifest is not None:
                        try:
                            saved = version_brief(manifest)
                        except YapError:
                            saved = None
                        if saved is not None:
                            made_under = saved.revision
                        try:
                            raw_checks = version_brief_checks(manifest)
                        except YapError:
                            raw_checks = None
                        if raw_checks is not None and raw_checks.get("ran") is True:
                            missing = raw_checks.get("missing")
                            checks = {
                                "revision": raw_checks.get("revision"),
                                "met": raw_checks.get("met"),
                                "total": raw_checks.get("total"),
                                "missing": list(missing) if isinstance(missing, list) else [],
                            }
                data = brief.to_dict()
                data.pop("transcript", None)
                data.pop("schema", None)
                return {
                    **data,
                    "approved": brief.approved,
                    "made_under": made_under,
                    "checks": checks,
                }

            def _file_hook_decision(self) -> None:
                plan = self._text_hook()
                body = self._body()
                state, text, source = (body.get(key) for key in ("state", "text", "source"))
                if (not plan or set(body) != {"state", "text", "source", "plan_sha256"}
                        or state not in ("approved", "sent", "scrapped")
                        or source not in ("typed", "idea") or not isinstance(text, str)
                        or len(text) > 4000 or (state != "scrapped" and not text.strip())):
                    raise ValidationError("text_hook", "Choose a hook or write a note.")
                if body["plan_sha256"] != _plan_id(plan):
                    self._error(409, "hook_changed", "Hook ideas changed. Reload to review them.")
                    return
                if state == "approved":
                    try:
                        parse_document("text-hook", {**plan, "chosen": text, "source": source})
                    except YapError as exc:
                        raise ValidationError("text_hook", exc.message) from exc
                review.store.decide_hook(self._selected.sha256, state, text, source, _plan_id(plan))
                self._json(200, self._review_json())

            def _choose_text_hook(self, body: dict):
                series = self._video.series
                if (series is None or series.project_dir is None
                        or self._version_number != len(series.versions)):
                    raise ValidationError("text_hook",
                                          "Choose the text at the top on the newest review.")
                value = body.get("text_hook")
                if (set(body) != {"text_hook"} or not isinstance(value, dict)
                        or set(value) != {"text", "source"}
                        or not isinstance(value.get("source"), str)
                        or value.get("source") not in {"idea", "typed"}
                        or not isinstance(value.get("text"), str)):
                    raise ValidationError("text_hook", "Choose an idea or write your own text.")
                with project_lock(series.project_dir):
                    plan = self._text_hook()
                    if plan is None:
                        raise ValidationError("text_hook",
                                              "No ideas for text at the top are ready yet.")
                    plan.update(chosen=" ".join(value["text"].split()), source=value["source"])
                    chosen = parse_document("text-hook", plan)
                    assert isinstance(chosen, TextHook)
                    label = "Opening title" if chosen.kind == "opening" else "Text hook"
                    comment = review.store.add_comment(
                        self._selected.sha256, self._selected.media.facts(self._selected.sha256),
                        {"kind": "fix", "target": "element",
                         **({"start_frame": 0} if self._selected.media.cfr else {"start_s": 0}),
                         "text": f'{label}: "{chosen.chosen}"'},
                    )
                    paths.atomic_write_text(series.project_dir / "plans/text-hook.json",
                                            json.dumps(chosen.to_dict(), indent=2) + "\n")
                return comment

            def _taste_json(self) -> dict:
                series = self._video.series
                try:
                    taste = inbox_view(series.project_dir)
                except YapError as exc:
                    return {"available": False, "error": exc.to_dict(), "proposals": []}
                versions = {item.sha256: item.number for item in series.versions}
                for item in taste["proposals"]:
                    for source in item["sources"]:
                        source["version"] = versions.get(source.get("media_sha256"))
                return {"available": True, **taste}

            def _decide_taste(self) -> None:
                series = self._video.series
                if series is None or series.project_dir is None:
                    self._error(409, "no_project", "Open the project folder with --versions.")
                    return
                body = self._body()
                required = {"proposal", "action"}
                if not required <= body.keys() or body.keys() - required - {"sentence"}:
                    raise ValidationError("body", "must name a proposal and action")
                if not isinstance(body["proposal"], str):
                    raise ValidationError("proposal", "expected string")
                if (not isinstance(body["action"], str)
                        or body["action"] not in {"approve", "reject", "revoke"}):
                    raise ValidationError("action", "choose one of approve, reject, revoke")
                if "sentence" in body:
                    if body["action"] != "approve":
                        raise ValidationError("sentence", "only allowed with approve")
                    if not isinstance(body["sentence"], str):
                        raise ValidationError("sentence", "expected string")
                decide(series.project_dir, body["proposal"], body["action"],
                       sentence=body.get("sentence"))
                self._json(200, {"taste": self._taste_json()})

            def _voice_fixes_json(self) -> list[dict]:
                return review_fixes(self._video.series.project_dir, self._words()["words"])

            def _decide_voice_fix(self) -> None:
                series = self._video.series
                if series is None or series.project_dir is None:
                    self._error(409, "no_project", "Open the project folder with --versions.")
                    return
                body = self._body()
                if set(body) != {"fix", "action", "generation"}:
                    raise ValidationError("body", "must name a fix, action and generation")
                if not isinstance(body["fix"], str):
                    raise ValidationError("fix", "expected string")
                if not isinstance(body["generation"], str) or not body["generation"]:
                    raise ValidationError("generation", "expected string")
                if (not isinstance(body["action"], str)
                        or body["action"] not in {"approve", "reject"}):
                    raise ValidationError("action", "choose one of approve, reject")
                voice.decide(series.project_dir, body["fix"], body["action"], via="review",
                             generation=body["generation"])
                self._json(200, {"voice_fixes": self._voice_fixes_json()})

            def _voice_fix_audio(self, query: dict[str, list[str]]) -> None:
                series = self._video.series
                if series is None or series.project_dir is None:
                    self._error(409, "no_project", "Open the project folder with --versions.")
                    return
                if (len(query.get("fix", [])) != 1 or len(query.get("clip", [])) != 1
                        or query["clip"][0] not in {"before", "after"}):
                    raise ValidationError("clip", "name a fix and choose before or after")
                if "generation" in query and len(query["generation"]) != 1:
                    raise ValidationError("generation", "expected one generation")
                data = clip_bytes(series.project_dir, query["fix"][0], query["clip"][0],
                                  generation=query.get("generation", [None])[0])
                size = len(data)
                requested = self.headers.get("Range")
                start, end = 0, size - 1
                if requested is not None:
                    match = _RANGE.fullmatch(requested)
                    if match is None or not any(match.groups()):
                        self._range_error(size)
                        return
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(int(last), size - 1) if last else size - 1
                    else:
                        start = max(0, size - int(last))
                    if start >= size or end < start or (not first and int(last) == 0):
                        self._range_error(size)
                        return
                extra = {"Accept-Ranges": "bytes", "Cache-Control": "no-cache"}
                if requested is not None:
                    extra["Content-Range"] = f"bytes {start}-{end}/{size}"
                self._headers(206 if requested is not None else 200, "audio/wav", end - start + 1,
                              extra)
                if self.command != "HEAD":
                    self.wfile.write(data[start:end + 1])

            def _questions(self) -> list[dict]:
                series = self._video.series
                if series is None or series.project_dir is None:
                    return []
                versions = {item.version_id: item.number for item in series.versions
                            if item.version_id is not None}
                questions = []
                for state, records in (
                    ("asked", pending_questions(series.project_dir)),
                    ("answered", answered_questions(series.project_dir)),
                ):
                    for item in records:
                        number = versions.get(item["comment"]["version"])
                        if number is not None:
                            questions.append({**item, "state": state,
                                              "answer": item.get("answer"),
                                              "option": item.get("option"),
                                              "comment_version": item["comment"]["version"],
                                              "comment": {"version": number,
                                                          "id": item["comment"]["id"]}})
                return questions

            def _removed(self) -> dict:
                series = self._video.series
                if series is None or series.project_dir is None:
                    return {"available": False, "ranges": []}
                manifest = load_version(series.project_dir, self._selected.version_id)
                return {"available": True, "version": self._version_number,
                        "ranges": removed_ranges(series.project_dir, manifest)}

            def _video_map(self) -> dict:
                series = self._video.series
                manifest = (load_version(series.project_dir, self._selected.version_id)
                            if series is not None and series.project_dir is not None else None)
                return {"version": self._version_number, "lanes": video_map(manifest)}

            def _word_phrases(self) -> list[list[CutWord]]:
                words = getattr(self._selected, "words", None)
                phrases = []
                for word in words.words if words is not None else ():
                    if word.text.strip() or not phrases or phrases[-1][-1].segment != word.segment:
                        phrases.append([])
                    phrases[-1].append(word)
                return [phrase for phrase in phrases if any(word.text.strip() for word in phrase)]

            def _words(self) -> dict:
                words = getattr(self._selected, "words", None)
                return {"available": words is not None, "version": self._version_number,
                        "words": [{"phrase": index, **{key: getattr(word, key)
                                   for key in ("id", "segment", "text", "start", "end")}}
                                  for index, phrase in enumerate(self._word_phrases())
                                  for word in phrase]}

            def _captions(self) -> dict:
                series = self._video.series
                data = {"available": False, "phrases": []}
                if series is not None and series.project_dir is not None:
                    manifest = load_version(series.project_dir, self._selected.version_id)
                    data = caption_phrases(series.project_dir, manifest)
                return {**data, "version": self._version_number}

            def _caption_fix(self) -> None:
                series = self._video.series
                if series is None or series.project_dir is None:
                    self._error(409, "no_project", "Open the project folder with --versions.")
                    return
                body = self._body()
                root = series.project_dir
                target = root / "project.json"
                facts = self._selected.media.facts(self._selected.sha256)
                error_response: tuple[int, str, str] | None = None
                undone_id: str | None = None
                note = None
                with project_lock(root):
                    digest = receipt.sha256_file(target)
                    data = json.loads(target.read_bytes())
                    captions = self._captions()
                    if not captions["available"]:
                        error_response = (
                            409,
                            "captions_unavailable",
                            "Caption words are unavailable for this version. "
                            "Fix them with a note.",
                        )
                    elif set(body) == {"undo"}:
                        notes = review.store.comments(self._selected.sha256)
                        note = next((note for note in notes if note.id == body["undo"]), None)
                        if note is None or (note.request or {}).get("type") != "caption_fix":
                            raise ValidationError("undo", "choose a caption fix note")
                        request = note.request
                        field = "word_fixes" if request["heard"] else "word_text_fixes"
                        key = request["heard"] or request["word"]
                        newer = any(
                            (datetime.fromisoformat(other.created_at)
                             > datetime.fromisoformat(note.created_at)
                             or (version.sha256 == self._selected.sha256
                                 and int(other.id[1:]) > int(note.id[1:])))
                            and (other.request or {}).get("type") == "caption_fix"
                            and other.request["heard"] == request["heard"]
                            and (request["heard"] or other.request["word"] == request["word"])
                            for version in series.versions
                            for other in review.store.comments(version.sha256)
                        )
                        if newer or data.get(field, {}).get(key) != request["to"]:
                            error_response = (
                                409, "fix_changed", "This word has another fix. Undo it first.",
                            )
                        else:
                            original = json.loads(target.read_bytes())
                            change_word_fix(root, data,
                                            word=None if request["heard"] else request["word"],
                                            heard=request["heard"], to=request["previous"],
                                            remove=request["previous"] is None)
                            after = write_json_cas(target, data, base_sha256=digest)
                            try:
                                review.store.delete_comment(self._selected.sha256, note.id)
                            except Exception:
                                write_json_cas(target, original, base_sha256=after)
                                raise
                            undone_id = note.id
                    else:
                        if (not {"word", "start", "to"} <= body.keys()
                                or body.keys() - {"word", "start", "to", "every_time"}
                                or not isinstance(body["word"], str)
                                or not isinstance(body["to"], str)
                                or type(body["start"]) not in (int, float)
                                or not math.isfinite(body["start"]) or body["start"] < 0
                                or type(body.get("every_time", False)) is not bool):
                            raise ValidationError("body", "choose a word and replacement text")
                        word = min((word for phrase in captions["phrases"]
                                    for word in phrase["words"] if word["id"] == body["word"]),
                                   key=lambda word: abs(word["start"] - body["start"]),
                                   default=None)
                        rate = facts.fps or Fraction(
                            load_version(root, self._selected.version_id).media["fps"])
                        if word is None or abs(word["start"] - body["start"]) > 0.5 / float(rate):
                            raise ValidationError(
                                "word", "choose a word in this version's captions",
                            )
                        if not word["editable"]:
                            error_response = (409, "caption_merged", word["reason"])
                        else:
                            every_time = body.get("every_time", False)
                            if every_time and word["repeats"] < 2:
                                raise ValidationError(
                                    "every_time", "this heard word does not repeat",
                                )
                            one_offs = data.get("word_text_fixes", {})
                            if every_time and any(
                                source.id in one_offs
                                and _stripped(source.text) == _stripped(word["heard"])
                                for take in {identifier.split(":")[0] for identifier in one_offs}
                                for source in load_words(
                                    paths.validate_input(root / f"ingest/{take}/words.json")
                                ).words
                            ):
                                error_response = (
                                    409,
                                    "fix_changed",
                                    "This word has a one-off fix. Undo it first.",
                                )
                            else:
                                original = json.loads(target.read_bytes())
                                field, key = change_word_fix(
                                    root, data,
                                    word=None if every_time else word["id"],
                                    heard=word["heard"] if every_time else None,
                                    to=body["to"],
                                )
                                request = {"type": "caption_fix", "word": word["id"],
                                           "heard": key if every_time else None,
                                           "from": word["text"], "to": body["to"].strip(),
                                           "previous": original.get(field, {}).get(key)}
                                timing = (
                                    {"start_frame": frame_at(word["start"], facts.fps)}
                                    if facts.cfr else {"start_s": word["start"]}
                                )
                                fields = {
                                    "kind": "fix", "target": "caption", "request": request,
                                    **timing,
                                    "text": f'Caption: {word["text"]} -> {request["to"]} '
                                            f'at {format_time(word["start"])}'
                                            + (" (every time)" if every_time else ""),
                                }
                                normalize_input(fields, facts)
                                note = review.store.add_comment(
                                    self._selected.sha256, facts, fields,
                                )
                                try:
                                    write_json_cas(target, data, base_sha256=digest)
                                except Exception:
                                    review.store.delete_comment(self._selected.sha256, note.id)
                                    raise
                if error_response is not None:
                    self._error(*error_response)
                    return
                if undone_id is not None:
                    self._json(200, {"undone": undone_id})
                    return
                assert note is not None
                self._json(201, comment_to_dict(note))

            def _cut(self) -> None:
                words = getattr(self._selected, "words", None)
                if words is None:
                    self._error(409, "no_words", "This version has no word list. Open the "
                                "project folder with --versions to cut by words.")
                    return
                facts = self._selected.media.facts(self._selected.sha256)
                body = self._body()
                edges = {"start_frame", "end_frame"} if facts.cfr else {"start_s", "end_s"}
                if not edges <= body.keys() or body.keys() - edges - {"text"}:
                    raise ValidationError("body", "must name a start and an end, "
                                          "with optional text")
                text = body.get("text", "")
                if not isinstance(text, str):
                    raise ValidationError("text", "must be a string")
                timing = {key: body[key] for key in edges}
                fields = {"kind": "fix", "target": "story", "text": text.strip() or "Cut this.",
                          **timing}
                normalized = normalize_input(fields, facts)
                if normalized["end_s"] is None:
                    raise ValidationError("range", "Cut this needs a range with a start and an end")
                start, end = (
                    (frame_start(normalized["start_frame"], facts.fps),
                     frame_start(normalized["end_frame"], facts.fps)) if facts.cfr else
                    (Fraction(str(normalized["start_s"])), Fraction(str(normalized["end_s"])))
                )
                covered = [{"id": word.id, "segment": word.segment, "text": word.text}
                           for phrase in self._word_phrases()
                           if any(start <= (Fraction(str(word.start))
                                           + Fraction(str(word.end))) / 2 < end
                                  for word in phrase)
                           for word in phrase]
                if not covered:
                    raise ValidationError("range", "No spoken words in this range")
                if len(covered) > 200:
                    raise ValidationError("range", "Select at most 200 words to cut in one note")
                fields["request"] = {"type": "cut", "start": normalized["start_s"],
                                     "end": normalized["end_s"], "words": covered}
                comment = review.store.add_comment(self._selected.sha256, facts, fields)
                self._json(201, comment_to_dict(comment))

            def _restore(self) -> None:
                removed = self._removed()
                if not removed["available"]:
                    self._error(409, "no_project", "Open the project folder with --versions.")
                    return
                body = self._body()
                if set(body) != {"range"} or not isinstance(body["range"], str):
                    raise ValidationError("body", "must name a removed range")
                stretch = next((item for item in removed["ranges"]
                                if item["id"] == body["range"]), None)
                if stretch is None:
                    self._error(404, "not_found", "removed range not found")
                    return
                text = stretch["text"][:500] if stretch["text"] is not None else None
                request = {"type": "restore", "range": stretch["id"],
                           **{key: stretch[key] for key in ("take", "start", "end")},
                           "text": text}
                facts = self._selected.media.facts(self._selected.sha256)
                timing = ({"start_frame": stretch["at_frame"]} if facts.cfr else
                          {"start_s": stretch["at_s"]})
                comment = review.store.add_comment(self._selected.sha256, facts, {
                    "kind": "fix", "target": "story", "request": request, **timing,
                    "text": f'Bring back: "{text}"' if text is not None else
                    f'Bring back the removed part at {format_time(stretch["at_s"])}',
                })
                self._json(201, comment_to_dict(comment))

            def _answer_question(self) -> None:
                series = self._video.series
                if series is None or series.project_dir is None:
                    self._error(409, "no_project", "Open the project folder with --versions.")
                    return
                body = self._body()
                required = {"batch", "comment_version", "comment_id"}
                if not required <= body.keys() or body.keys() - required - {"answer", "option"}:
                    raise ValidationError("body", "must name a batch, comment, "
                                          "and answer or option")
                if (not isinstance(body["comment_version"], str)
                        or body["comment_version"] not in {item.version_id
                                                           for item in series.versions}
                        or not isinstance(body["comment_id"], str)):
                    raise ValidationError("comment", "must name a comment on this series")
                answer_clarification(series.project_dir, body["batch"], body["comment_version"],
                                     body["comment_id"], answer=body.get("answer"),
                                     option=body.get("option"))
                self._json(200, {"questions": self._questions()})

            def _export(self, path: str, query: dict[str, list[str]]) -> None:
                if path.endswith(".txt") and "earlier" in query and query["earlier"] != ["1"]:
                    raise ValidationError("earlier", "must be 1")
                if query.get("version") == ["previous"]:
                    selected = self._previous()
                    if selected is None:
                        self._error(404, "not_found", "previous review not found")
                        return
                    facts, comments = selected
                else:
                    facts, comments = self._current()
                reviewer = review.store.reviewer()
                extension = "txt" if path.endswith(".txt") else "json"
                if extension == "txt":
                    payload = self._text(facts, comments, reviewer, date.today(),
                                         earlier=query.get("earlier") == ["1"]).encode("utf-8")
                    kind = "text/plain; charset=utf-8"
                else:
                    value = to_export_json(facts, comments, reviewer, datetime.now(UTC))
                    series = self._video.series
                    value["series"] = (series_export(review.store, series, self._version_number)
                                       if series is not None else None)
                    if series is None:
                        decision = (review.store.decision(facts.sha256)
                                    if query.get("version") == ["previous"] else
                                    _active_decision(review.store, facts.sha256, self._text_hook()))
                        value["approved"] = decision["approved"]
                        value["scrapped"] = decision["scrapped"]
                        value["notes_sent"] = decision["notes_sent"]
                        if "text_hook" in decision:
                            value["text_hook"] = decision["text_hook"]
                    payload = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode(
                        "utf-8"
                    )
                    kind = "application/json; charset=utf-8"
                filename = export_filename(facts.name, extension)
                safe_filename = _SAFE_FILENAME_CHARACTER.sub("_", filename)
                disposition = (
                    f'attachment; filename="{safe_filename}"; '
                    f"filename*=UTF-8''{quote(filename, safe='')}"
                )
                self._bytes(
                    200,
                    payload,
                    kind,
                    {"Content-Disposition": disposition},
                )

            def _release(self, path: str) -> None:
                series = self._video.series
                if self.command == "DELETE":
                    previous = approval_record(series.project_dir, verify_media=False)
                    clear_approval(series.project_dir)
                    if previous is not None:
                        review.store.clear_media_approval(previous["media_sha256"])
                    self._bytes(204, b"")
                    return
                body = self._body()
                if set(body) != {"version"} or type(body["version"]) is not int:
                    raise ValidationError("body", "must name a series version number")
                version = self._series_version([str(body["version"])], "version")
                action = rollback if path == "/api/rollback" else approve
                result = action(series.project_dir, version.version_id)
                if path == "/api/approve":
                    manifest = load_version(series.project_dir, version.version_id)
                    hashed = review.store.hash_media(manifest.media_path)
                    if hashed.sha256 == manifest.media["sha256"]:
                        # Mirror the approval into the review store so decision hooks see it.
                        review.store.approve_media(hashed.sha256)
                self._json(200, result)

            def _final(self) -> None:
                from yap_studio.homepage.link import workspace_for_path

                series = self._video.series
                body = self._body()
                if set(body) != {"version"} or type(body["version"]) is not int:
                    raise ValidationError("body", "must name a series version number")
                version = self._series_version([str(body["version"])], "version")
                workspace = workspace_for_path(series.project_dir)
                if workspace is None:
                    raise home_bridge.ConflictError(
                        "Open Yap Studio home for this workspace before asking for the final video."
                    )
                relative = home_bridge.relative_project(workspace, series.project_dir)
                row = home_bridge.create_request(workspace, "final", {"project": relative},
                                                 version_id=version.version_id)
                self._json(200, {"request": row})

            def _download(self, path: str) -> None:
                series = self._video.series
                approval = approval_record(series.project_dir, verify_media=False)
                if approval is None or approval["version"] != self._selected.version_id:
                    self._error(403, "not_approved", "Approve this version to download it.")
                    return
                if self._selected._media_changed():
                    self._error(409, "media_changed", _MEDIA_CHANGED_MESSAGE)
                    return
                manifest = load_version(series.project_dir, self._selected.version_id)
                suffix = "-checks.json" if path.endswith("/report") else manifest.media_path.suffix
                filename = _SAFE_FILENAME_CHARACTER.sub(
                    "_", f"{manifest.project}-{manifest.id}{suffix}",
                )
                disposition = {"Content-Disposition": f'attachment; filename="{filename}"'}
                if path.endswith("/report"):
                    self._json(200, version_report(manifest), disposition)
                else:
                    self._media(disposition)

            def _cover_mockup(self, query: dict[str, list[str]]) -> None:
                try:
                    views = query.get("view", [])
                    if (not is_cover(self._selected.media.path) or len(views) != 1
                            or views[0] not in {"feed-1", "feed-2", "feed-3", "grid"}):
                        raise ValueError
                    image = next(image for key, _, image in cover_mockups(self._selected.media.path)
                                 if key == views[0])
                    with image.open("rb") as stream:
                        if os.fstat(stream.fileno()).st_size > 20 * 1024 * 1024:
                            raise ValueError
                        payload = stream.read(20 * 1024 * 1024 + 1)
                    if len(payload) > 20 * 1024 * 1024:
                        raise ValueError
                except (StopIteration, ValueError, OSError):
                    self._error(404, "not_found", "cover mockup not found")
                    return
                self._bytes(200, payload, _MEDIA_TYPES[image.suffix.lower()])

            def _thumbnail(self) -> None:
                video = self._selected
                payload: bytes | None = None
                error_response: tuple[int, str, str] | None = None
                waiter: _ThumbnailFlight | None = None
                owner: _ThumbnailFlight | None = None
                with review._thumbnail_lock:
                    payload = review._thumbnails.get(video.sha256)
                    if payload is None:
                        waiter = review._thumbnail_inflight.get(video.sha256)
                        if waiter is None:
                            owner = _ThumbnailFlight()
                            review._thumbnail_inflight[video.sha256] = owner
                if payload is None and waiter is not None:
                    if not waiter.event.wait(timeout=35.0):
                        self._error(503, "thumbnail_timeout", "Thumbnail generation timed out.")
                        return
                    if waiter.exc is not None:
                        raise waiter.exc
                    if waiter.error_response is not None:
                        self._error(*waiter.error_response)
                        return
                    payload = waiter.payload
                elif payload is None:
                    assert owner is not None
                    try:
                        cover = is_cover(video.media.path)
                        # Seeking a still image, even to 0, leaves ffmpeg with no frame.
                        seek = [] if cover else [
                            "-ss", str(min(1.0, (video.media.duration_s or 0) * 0.1))]
                        size = "180:320" if cover else "320:180"
                        result = ffmpeg.run([
                            "ffmpeg", "-v", "error", *seek,
                            "-i", str(video.media.path), "-frames:v", "1", "-vf",
                            f"scale={size}:force_original_aspect_ratio=decrease",
                            "-threads", "1", "-f", "image2pipe", "-c:v", "mjpeg", "-",
                        ], timeout_s=30, binary=True)
                        if video._media_changed():
                            error_response = (409, "media_changed", _MEDIA_CHANGED_MESSAGE)
                            owner.error_response = error_response
                        elif not result.stdout:
                            error_response = (
                                422, "thumbnail_failed", "Could not read a video frame.",
                            )
                            owner.error_response = error_response
                        else:
                            payload = result.stdout
                            owner.payload = payload
                            with review._thumbnail_lock:
                                review._thumbnails[video.sha256] = payload
                    except BaseException as exc:
                        owner.exc = exc
                        raise
                    finally:
                        with review._thumbnail_lock:
                            if review._thumbnail_inflight.get(video.sha256) is owner:
                                del review._thumbnail_inflight[video.sha256]
                        owner.event.set()
                if error_response is not None:
                    self._error(*error_response)
                    return
                if payload is None:
                    self._error(422, "thumbnail_failed", "Could not read a video frame.")
                    return
                self._bytes(200, payload, "image/jpeg")

            def _stream_file(
                self,
                stream,
                content_type: str,
                *,
                extra: dict[str, str] | None = None,
                changed: Callable[[], bool] | None = None,
            ) -> None:
                size = os.fstat(stream.fileno()).st_size
                requested = self.headers.get("Range")
                start, end = 0, size - 1
                if requested is not None:
                    match = _RANGE.fullmatch(requested)
                    if match is None or (not match.group(1) and not match.group(2)):
                        self._range_error(size)
                        return
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(int(last), size - 1) if last else size - 1
                    else:
                        count = int(last)
                        start = max(0, size - count)
                    if start >= size or end < start or (not first and int(last) == 0):
                        self._range_error(size)
                        return
                length = end - start + 1
                headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-cache"}
                headers.update(extra or {})
                if requested is not None:
                    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                self._headers(206 if requested is not None else 200, content_type, length, headers)
                if self.command == "HEAD":
                    return
                try:
                    stream.seek(start)
                    remaining = length
                    while remaining:
                        chunk = stream.read(min(remaining, 256 * 1024))
                        if changed is not None and changed():
                            self.close_connection = True
                            return
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except OSError:
                    self.close_connection = True

            def _media(self, attachment: dict[str, str] | None = None) -> None:
                try:
                    stream = self._selected.media.path.open("rb")
                except OSError:
                    self._error(409, "media_changed", _MEDIA_CHANGED_MESSAGE)
                    return
                with stream:
                    if self._selected._media_changed(stream):
                        self._error(409, "media_changed", _MEDIA_CHANGED_MESSAGE)
                        return
                    kind = _MEDIA_TYPES.get(
                        self._selected.media.path.suffix.lower(), "application/octet-stream"
                    )
                    self._stream_file(
                        stream,
                        kind,
                        extra=attachment,
                        changed=lambda: self._selected._media_changed(stream),
                    )

            def _ask_clip(self, query: dict[str, list[str]]) -> None:
                comments = query.get("comment", [])
                sides = query.get("side", [])
                if len(comments) != 1 or not comments[0]:
                    raise ValidationError("comment", "must name a comment id")
                if len(sides) != 1 or sides[0] not in {"before", "after"}:
                    raise ValidationError("side", "must be 'before' or 'after'")
                try:
                    clip = review.store.ask_clip(self._selected.sha256, comments[0], sides[0])
                    stream = clip.open("rb")
                except (UnknownCommentError, FileNotFoundError, OSError):
                    self._error(404, "not_found", "ask clip not found")
                    return
                with stream:
                    if self._selected._media_changed():
                        self._error(409, "media_changed", _MEDIA_CHANGED_MESSAGE)
                        return
                    kind = _MEDIA_TYPES.get(clip.suffix.lower(), "application/octet-stream")
                    self._stream_file(stream, kind, changed=self._selected._media_changed)

            def _range_error(self, size: int) -> None:
                self._error(
                    416,
                    "range_not_satisfiable",
                    "range not satisfiable",
                    {"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"},
                )

            def _series_version(self, values: list[str] | None, parameter: str) -> ReviewVersion:
                series = self._video.series
                if (series is None or values is None or len(values) != 1
                        or re.fullmatch(r"[1-9][0-9]*", values[0]) is None):
                    raise ValidationError(parameter, "must name a version in this series")
                try:
                    number = int(values[0])
                except ValueError as exc:
                    raise ValidationError(parameter, "must name a version in this series") from exc
                if number > len(series.versions):
                    raise ValidationError(parameter, "must name a version in this series")
                return series.versions[number - 1]

            def _select_version(self, path: str, query: dict[str, list[str]]) -> None:
                self._selected = self._video
                self._version_number = None
                values = query.get("version")
                if getattr(self._video, "series", None) is not None:
                    selected = self._series_version(
                        values if values is not None else [str(len(self._video.series.versions))],
                        "version",
                    )
                    self._selected = selected
                    self._version_number = selected.number
                elif values is not None and path not in {
                    "/api/removed", "/api/restore", "/api/words", "/api/cut",
                    "/api/captions", "/api/caption-fixes",
                } and not (
                    path in {"/api/export.txt", "/api/export.json"} and values == ["previous"]
                ):
                    self._error(404, "not_found", "version not found")
                    raise _Handled()

            def _map(self, query: dict[str, list[str]]) -> None:
                if self._video.series is None:
                    self._error(404, "not_found", "route not found")
                    return
                source = self._series_version(query.get("from"), "from")
                target = self._series_version(query.get("to"), "to")
                if source._media_changed() or target._media_changed():
                    self._error(409, "media_changed", _MEDIA_CHANGED_MESSAGE)
                    return
                if source.media.cfr and source.media.fps is not None:
                    values = query.get("frame", [])
                    if (len(values) != 1 or re.fullmatch(r"[0-9]+", values[0]) is None):
                        raise ValidationError("frame", "must be a non-negative integer")
                    try:
                        time_s = float(frame_start(int(values[0]), source.media.fps))
                    except (ValueError, OverflowError) as exc:
                        raise ValidationError(
                            "frame", "must be a finite non-negative integer"
                        ) from exc
                else:
                    try:
                        values = query.get("time", [])
                        if len(values) != 1:
                            raise ValueError("missing time")
                        time_s = float(values[0])
                        if not math.isfinite(time_s) or time_s < 0:
                            raise ValueError("invalid time")
                    except (ValueError, OverflowError) as exc:
                        raise ValidationError(
                            "time", "must be finite non-negative seconds"
                        ) from exc
                result = map_moment(source.words, target.words, time_s,
                                    target_duration=target.media.duration_s)
                self._json(200, {**result.to_dict(), "from": source.number, "to": target.number,
                                 "frame": frame_at(result.time_s, target.media.fps)
                                 if target.media.cfr and target.media.fps is not None else None})

            def _send_notes(self, round_id: str | None = None) -> None:
                series = self._video.series
                if series is None or series.project_dir is None:
                    self._error(409, "no_project",
                                "Open the project folder with --versions to send notes.")
                    return
                has_body = round_id is None or self.headers.get("Content-Length") is not None
                if has_body and self._body():
                    raise ValidationError("body", "must be an empty JSON object")
                if round_id is None:
                    comments = review.store.comments(self._selected.sha256)
                    rounds = [item for item in review.store.rounds(series.id)
                              if item.version == self._version_number]
                    states = comment_states(comments, rounds)
                    drafts = [item for item in comments
                              if states[item.id]["state"] == "draft" and item.done is None
                              and not awaiting_answer(item)]
                    answers = [{"batch": item["batch"], "comment": {
                        "version": item["comment_version"], "id": item["comment"]["id"],
                    }} for item in self._questions() if item["state"] == "answered"]
                    round = review.store.start_round(series.id, self._version_number, drafts,
                                                     answers=answers, owner=review.owner)
                else:
                    current = next((item for item in review.store.rounds(series.id)
                                    if item.id == round_id
                                    and item.version == self._version_number),
                                   None)
                    if current is None:
                        raise UnknownRoundError(round_id)
                    round = review.store.retry_round(series.id, round_id, owner=review.owner)
                version = self._selected
                review._send_runner(lambda: send_round(
                    review.store, series, version, round.id, instance=review.owner["instance"],
                ))
                self._json(202, round_to_dict(round))

            def _list_json(self) -> dict:
                videos = []
                for number, video in enumerate(review.videos, 1):
                    plan = None if review.covers else _file_hook(video)
                    decision = (_active_decision(review.store, video.sha256, plan)
                                if video.series is None else None)
                    status = review.list_status(video, decision)
                    project = review.project(video, decision, plan)
                    if project and any(step["state"] == "open"
                                       for step in project["steps"].values()):
                        status = {"state": "open", "label": "Not reviewed"}
                    videos.append({
                        **({"steps": project["steps"]} if project else {}),
                        "number": number, "name": video.media.name, "sha256": video.sha256,
                        "url": f"v/{number}/?t={video.token}#list={review.list_token}",
                        "decision": decision, "status": status,
                        # A standalone before/after frame can still be a regular list item.
                        "cover": review.covers or video.cover_for is not None or (
                            not review.no_covers and is_cover(video.media.path)
                        ),
                        "cover_for": video.cover_for,
                    })
                return {"videos": videos, "list": f"?t={review.list_token}"}

            def _list_page(self) -> None:
                items: list[str] = []
                parent_indices: dict[Path, int] = {}
                open_shorts: dict[Path, tuple[str, list[str]]] = {}
                approved: list[str] = []
                scrapped: list[str] = []
                listing = self._list_json()
                navigation = read_tabs(review.tabs)
                rows = [item for item in listing["videos"] if not item["cover_for"]]
                has_covers = any(item["cover"] for item in rows)
                has_videos = any(not item["cover"] for item in listing["videos"])
                mixed = has_videos and has_covers
                copy = _list_copy(has_videos=has_videos, has_covers=has_covers)
                if any("steps" in item for item in rows):
                    copy.update(heading="Choose a project", list_aria="Projects to review",
                                subtitle="Review the video, text hook and cover together.",
                                all_decided="All done here.")
                pending_covers: list[str] = []
                pending_key: tuple[str, object] | None = None
                pending_heading = ""
                last_video: tuple[int, str] | None = None

                def flush_covers() -> None:
                    nonlocal pending_covers, pending_key, pending_heading
                    if not pending_covers:
                        return
                    items.append(
                        '<li class="review-cover-group"><section class="cover-group">'
                        f'<h2>{escape(pending_heading, quote=True)}</h2>'
                        '<ul class="cover-grid">' + "\n".join(pending_covers) + "</ul>"
                        "</section></li>"
                    )
                    pending_covers = []
                    pending_key = None
                    pending_heading = ""

                for number, (video, item) in enumerate(
                    zip(review.videos, listing["videos"], strict=True), 1
                ):
                    if item["cover_for"]:
                        continue
                    duration = video.media.duration_s
                    length = ("Still image" if is_cover(video.media.path)
                              else "Unknown duration" if duration is None
                              else f"{duration:.1f} s")
                    if review.phone:
                        length += f" · {link_label(review.phone['via'])}"
                    link = escape(item["url"], quote=True)
                    status = item["status"]
                    state = escape(status["state"], quote=True) if status else ""
                    label = (
                        f'<span class="review-status {state}">'
                        f'{escape(status["label"], quote=True)}</span>'
                    ) if status else ""
                    if "steps" in item:
                        label = "".join(
                            f'<span class="review-status {step["state"]}">{name}: '
                            f'{escape(step["label"])}</span>'
                            for name, step in item["steps"].items()
                        )
                    kind_label = (
                        f'<span class="review-kind">{"Cover" if item["cover"] else "Video"}</span>'
                    ) if mixed else ""
                    tags = (
                        f'<span class="review-tags">{kind_label}{label}</span>'
                        if (kind_label or label) else ""
                    )
                    undo = (
                        '<button type="button" class="review-unscrap" '
                        f'data-video="{escape(str(number), quote=True)}" '
                        f'data-token="{escape(video.token, quote=True)}">Undo scrap</button>'
                    ) if state == "scrapped" else ""
                    secondary = covers_link(navigation, video.media.path)
                    if item["cover"]:
                        if last_video is not None:
                            key: tuple[str, object] = ("video", last_video[0])
                            group_heading = f"Covers for {last_video[1]}"
                        else:
                            key = ("dir", video.media.path.parent)
                            group_heading = f"Covers: {cover_group_name(video.media.path.parent)}"
                        if pending_key != key:
                            flush_covers()
                            pending_key = key
                            pending_heading = group_heading
                        thumbnail = (
                            '<video class="cover-thumbnail" '
                            f'src="v/{number}/media?t={escape(video.token, quote=True)}" '
                            f'poster="v/{number}/api/thumbnail?'
                            f't={escape(video.token, quote=True)}" '
                            'muted autoplay loop playsinline preload="metadata" '
                            'width="180" height="320"></video>'
                        ) if review.covers and video.media.path.suffix.lower() in {
                            ".mp4", ".mov", ".m4v", ".mkv", ".webm",
                        } else (
                            '<img class="cover-thumbnail" '
                            f'src="v/{number}/api/thumbnail?t={escape(video.token, quote=True)}" '
                            'alt="" loading="lazy" width="180" height="320">'
                        )
                        pending_covers.append(
                            f'<li><a href="{link}">{thumbnail}'
                            f'{tags}<small>{escape(video.media.name, quote=True)}</small></a>'
                            f'{secondary}</li>'
                        )
                        continue
                    flush_covers()
                    last_video = (number, video.media.name)
                    row = (
                        f'<li><a href="{link}"><img class="review-thumbnail" '
                        f'src="v/{number}/api/thumbnail?t={escape(video.token, quote=True)}" '
                        'alt="" loading="lazy" width="160" height="90">'
                        '<span class="review-details">'
                        f'<span>{escape(video.media.name, quote=True)}</span>'
                        f'<span class="muted">{escape(length, quote=True)}</span>'
                        f'{tags}</span></a>{secondary}{undo}</li>'
                    )
                    if state == "scrapped":
                        scrapped.append(row)
                    elif state == "approved":
                        approved.append(row)
                    else:
                        short = _short_parent(video.media.path)
                        if short is not None:
                            parent_dir, parent_name = short
                            group = open_shorts.setdefault(parent_dir, (parent_name, []))
                            group[1].append(row)
                        else:
                            folder = _project_folder(video.media.path)
                            if folder is not None:
                                parent_indices.setdefault(folder, len(items))
                            items.append(row)
                flush_covers()
                for parent_dir, (parent_name, short_rows) in open_shorts.items():
                    escaped_parent = escape(parent_name, quote=True)
                    index = parent_indices.get(parent_dir)
                    if index is not None:
                        nested = (
                            f'\n<ul class="review-list review-shorts" '
                            f'aria-label="Shorts from {escaped_parent}">'
                            + "\n".join(short_rows) + "</ul>"
                        )
                        items[index] = items[index].removesuffix("</li>") + f"{nested}</li>"
                    else:
                        items.append(
                            '<li class="review-shorts-group"><section class="shorts-group">'
                            f'<h2>Shorts: {escaped_parent}</h2>'
                            '<ul class="review-list">' + "\n".join(short_rows) + "</ul>"
                            "</section></li>"
                        )
                ordered = sorted(rows, key=lambda item: item["cover"])
                start = next((item for item in ordered
                              if item["status"] and item["status"]["state"] == "open"), None)
                if start is not None:
                    action = (f'<a id="start-reviewing" class="button-link primary" '
                              f'href="{escape(start["url"], quote=True)}">Start reviewing</a>')
                elif any(item["status"] for item in listing["videos"]):
                    action = (
                        '<p id="start-reviewing" class="muted">'
                        f'{escape(copy["all_decided"], quote=True)}</p>'
                    )
                else:
                    action = ""
                if start is None and (review.covers or any("steps" in row for row in rows)):
                    action = '<p id="start-reviewing">All done here.</p>'
                    action += next_review_link(navigation, review.tab)
                approved_aria = escape(copy["approved_aria"], quote=True)
                scrapped_aria = escape(copy["scrapped_aria"], quote=True)
                approved_section = (
                    '<details class="review-approved">'
                    f'<summary>Approved ({len(approved)})</summary>'
                    f'<ul class="review-list" aria-label="{approved_aria}">'
                    + "\n".join(approved) + "</ul></details>"
                ) if approved else ""
                scrapped_section = (
                    '<details class="review-scrapped">'
                    f'<summary>Scrapped ({len(scrapped)})</summary>'
                    f'<ul class="review-list" aria-label="{scrapped_aria}">'
                    + "\n".join(scrapped) + "</ul></details>"
                ) if scrapped else ""
                page = (_STATIC / "list.html").read_text(encoding="utf-8")
                payload = self._with_manifest(
                    page.replace("<!-- heading -->", escape(copy["heading"], quote=True))
                    .replace("<!-- subtitle -->", escape(copy["subtitle"], quote=True))
                    .replace("<!-- list-aria -->", escape(copy["list_aria"], quote=True))
                    .replace("<!-- videos -->", "\n".join(items))
                    .replace("<!-- approved -->", approved_section)
                    .replace("<!-- scrapped -->", scrapped_section)
                    .replace("<!-- start -->", action)
                    .replace("<!-- tabs -->", tab_bar(navigation, review.tab))
                )
                self._bytes(200, payload, "text/html; charset=utf-8")

            def _with_manifest(self, page: str) -> bytes:
                # A home-screen app opens its manifest's start URL, so it keeps this page's token.
                parsed = urlsplit(self.path)
                start = parsed.path + (f"?{parsed.query}" if parsed.query else "")
                link = ('<link rel="manifest" href="/manifest.webmanifest?start='
                        f'{escape(quote(start, safe=""), quote=True)}">')
                return page.replace("<!-- manifest -->", link).encode("utf-8")

            def _manifest(self, query: dict[str, list[str]]) -> None:
                start = query.get("start", ["/"])[0]
                if (not start.startswith("/") or start.startswith("//") or "\\" in start
                        or len(start) > 2048):
                    start = "/"
                manifest = {
                    "name": "Yap Studio review", "short_name": "Yap review",
                    "start_url": start, "scope": "/", "display": "standalone",
                    "background_color": "#ffffff", "theme_color": "#ffffff",
                }
                self._bytes(200, json.dumps(manifest).encode("utf-8"),
                            "application/manifest+json")

            def _route(self) -> None:
                self._video = review
                host = self.headers.get("Host")
                if not review._accepts_host(host):
                    self._error(403, "forbidden", "invalid Host header")
                    return
                parsed = urlsplit(self.path)
                path = parsed.path
                query = parse_qs(parsed.query, keep_blank_values=True)
                multiple = (len(getattr(review, "videos", ())) > 1
                            or getattr(review, "list_token", None) is not None)
                if multiple:
                    if path == "/":
                        if (review.list_token is not None
                                and self._authorized(query, review.list_token)):
                            if self.command != "GET":
                                self._error(
                                    405, "method_not_allowed", "method not allowed",
                                    {"Allow": "GET"},
                                )
                            else:
                                self._list_page()
                            return
                        # Preserve saved single-video browser bookmarks (/?t=<video-token>) when
                        # a review expands to a list, while keeping header-authenticated list
                        # access (X-Yap-Token) restricted strictly to review.list_token.
                        query_token = (
                            query.get("t", [None])[0]
                            if (self.headers.get("X-Yap-Token") is None
                                and accepts_query_token(self.command))
                            else None
                        )
                        if query_token is not None:
                            matched_video = next(
                                (
                                    (number, video)
                                    for number, video in enumerate(review.videos, 1)
                                    if hmac.compare_digest(
                                        query_token.encode("utf-8"), video.token.encode("utf-8"),
                                    )
                                ),
                                None,
                            )
                            if matched_video is not None:
                                if self.command != "GET":
                                    self._error(
                                        405, "method_not_allowed", "method not allowed",
                                        {"Allow": "GET"},
                                    )
                                else:
                                    number, video = matched_video
                                    location = f"/v/{number}/?t={quote(video.token, safe='')}"
                                    self._bytes(302, b"", None, {"Location": location})
                                return
                        self._error(403, "forbidden", "invalid review token")
                        return
                    if path == "/api/list":
                        if not self._authorized(query, review.list_token):
                            self._error(403, "forbidden", "invalid review token")
                        elif self.command != "GET":
                            self._error(
                                405, "method_not_allowed", "method not allowed", {"Allow": "GET"}
                            )
                        else:
                            self._json(200, self._list_json())
                        return
                    if not path.startswith("/static/") and path not in _APP_FILES:
                        selected = _VIDEO_PATH.fullmatch(path)
                        if selected is None or int(selected.group(1)) > len(review.videos):
                            self._error(404, "not_found", "route not found")
                            return
                        self._video = review.videos[int(selected.group(1)) - 1]
                        path = selected.group(2)
                protected = path in {"/media", "/voice-fix-audio"} or path.startswith("/api/") or (
                    multiple and path == "/"
                )
                if protected and not self._authorized(query):
                    self._error(403, "forbidden", "invalid review token")
                    return
                match = _COMMENT_PATH.fullmatch(path)
                retry = _RETRY_PATH.fullmatch(path)
                if path in {"/media", "/voice-fix-audio", "/api/ask-clip", "/api/download",
                            "/api/download/report"}:
                    allowed = {"GET", "HEAD"}
                elif path in {"/api/approve", "/api/scrap"}:
                    allowed = {"POST", "DELETE"}
                elif path in {"/api/text-hook", "/api/comments", "/api/rounds",
                              "/api/questions/answer",
                              "/api/restore", "/api/cut", "/api/rollback", "/api/taste",
                              "/api/final", "/api/caption-fixes", "/api/voice-fixes"} or retry:
                    allowed = {"POST"}
                elif match:
                    allowed = {"PATCH", "DELETE"}
                elif path in {
                    "/",
                    "/api/review",
                    "/api/thumbnail",
                    "/api/cover-mockup",
                    "/api/cover-compose",
                    "/api/cover-feed",
                    "/api/export.txt",
                    "/api/export.json",
                    "/api/map",
                    "/api/removed",
                    "/api/words",
                    "/api/captions",
                    "/api/video-map",
                } or path.startswith("/static/") or path in _APP_FILES:
                    allowed = {"GET"}
                else:
                    self._error(404, "not_found", "route not found")
                    return
                if self.command not in allowed:
                    self._error(
                        405,
                        "method_not_allowed",
                        "method not allowed",
                        {"Allow": ", ".join(sorted(allowed))},
                    )
                    return
                file_review = getattr(self._video, "series", None) is None
                if path in {"/api/scrap", "/api/text-hook"} and not file_review:
                    self._error(404, "not_found", "route not found")
                    return
                if path in {"/api/rollback", "/api/approve", "/api/download",
                            "/api/download/report", "/api/final"} and not (
                    file_review and path == "/api/approve"
                ) and (
                    self._video.series is None or self._video.series.project_dir is None
                ):
                    self._error(409, "no_project", "Open the project folder with --versions.")
                    return
                if path in {"/media", "/voice-fix-audio"} or path.startswith("/api/"):
                    self._select_version(path, query)
                guarded = (path in {"/media", "/voice-fix-audio", "/api/ask-clip",
                                    "/api/voice-fixes", "/api/comments", "/api/rounds",
                                    "/api/questions/answer", "/api/restore", "/api/cut",
                                    "/api/captions", "/api/caption-fixes", "/api/thumbnail",
                                    "/api/cover-mockup", "/api/cover-compose", "/api/cover-feed"}
                           or (file_review and path in {
                               "/api/approve", "/api/scrap", "/api/text-hook"})
                           or match is not None or retry is not None)
                if guarded and self._selected._media_changed():
                    self._error(409, "media_changed", _MEDIA_CHANGED_MESSAGE)
                    return
                if path == "/sw.js":
                    self._bytes(200, _service_worker(), "text/javascript; charset=utf-8")
                elif path == "/manifest.webmanifest":
                    self._manifest(query)
                elif path == "/api/thumbnail":
                    self._thumbnail()
                elif path == "/api/cover-mockup":
                    self._cover_mockup(query)
                elif path == "/api/cover-compose":
                    self._cover_compose(query)
                elif path == "/api/cover-feed":
                    self._cover_feed(query)
                elif path == "/media":
                    self._media()
                elif path == "/api/ask-clip":
                    self._ask_clip(query)
                elif path == "/voice-fix-audio":
                    self._voice_fix_audio(query)
                elif path == "/api/review":
                    self._json(200, self._review_json())
                elif path == "/api/text-hook":
                    self._file_hook_decision()
                elif path == "/api/approve" and file_review:
                    self._file_approve()
                elif path == "/api/scrap" and file_review:
                    self._file_scrap()
                elif path == "/api/rounds" and file_review:
                    self._file_send()
                elif path in {"/api/rollback", "/api/approve"}:
                    self._release(path)
                elif path == "/api/final":
                    self._final()
                elif path in {"/api/download", "/api/download/report"}:
                    self._download(path)
                elif path == "/api/map":
                    self._map(query)
                elif path == "/api/removed":
                    self._json(200, self._removed())
                elif path == "/api/restore":
                    self._restore()
                elif path == "/api/words":
                    self._json(200, self._words())
                elif path == "/api/captions":
                    self._json(200, self._captions())
                elif path == "/api/caption-fixes":
                    self._caption_fix()
                elif path == "/api/video-map":
                    self._json(200, self._video_map())
                elif path == "/api/cut":
                    self._cut()
                elif path in {"/api/export.txt", "/api/export.json"}:
                    self._export(path, query)
                elif path == "/api/rounds" or retry:
                    self._send_notes(retry.group(1) if retry else None)
                elif path == "/api/questions/answer":
                    self._answer_question()
                elif path == "/api/taste":
                    self._decide_taste()
                elif path == "/api/voice-fixes":
                    self._decide_voice_fix()
                elif path == "/api/comments":
                    body = self._body()
                    if isinstance(body.get("request"), dict) and (
                        body["request"].get("type") == "caption_fix"
                    ):
                        raise ValidationError("request", "use the caption panel to save fixes")
                    created = True
                    if "text_hook" in body:
                        comment = self._choose_text_hook(body)
                    else:
                        client_id = body.pop("client_id", None)
                        comment, created = review.store.add_client_comment(
                            self._selected.sha256,
                            self._selected.media.facts(self._selected.sha256), body,
                            client_id,
                        )
                    self._json(201 if created else 200, comment_to_dict(comment))
                elif match:
                    comment_id = match.group(1)
                    body = self._body() if self.command == "PATCH" else None
                    if body is not None and "done" in body:
                        if set(body) != {"done"}:
                            raise ValidationError("done", "must be the only field in its request")
                        self._json(200, comment_to_dict(review.store.set_comment_done(
                            self._selected.sha256, comment_id, body["done"])))
                        return
                    if body is not None and "answer" in body:
                        if not set(body) <= {"answer", "base", "request_id"}:
                            raise ValidationError(
                                "answer",
                                "must contain only answer, optional base and optional request_id",
                            )
                        base = None
                        if "base" in body:
                            base = normalize_ask_rev(body["base"], "base")
                        request_id = None
                        if "request_id" in body:
                            if body["request_id"] is None:
                                raise ValidationError(
                                    "request_id", "must be 8 to 64 letters, digits, - or _"
                                )
                            request_id = normalize_ask_request_id(body["request_id"], "request_id")
                        self._json(200, comment_to_dict(review.store.answer_ask(
                            self._selected.sha256,
                            comment_id,
                            body["answer"],
                            base=base,
                            request_id=request_id,
                        )))
                        return
                    note = next((note for note in review.store.comments(self._selected.sha256)
                                 if note.id == comment_id), None)
                    if note is not None and (note.request or {}).get("type") == "caption_fix":
                        raise ValidationError("request", "use Undo caption fix to remove this fix")
                    if self.command == "PATCH":
                        if isinstance(body.get("request"), dict) and (
                            body["request"].get("type") == "caption_fix"
                        ):
                            raise ValidationError("request", "use the caption panel to save fixes")
                        comment = review.store.update_comment(
                            self._selected.sha256,
                            self._selected.media.facts(self._selected.sha256),
                            comment_id,
                            body,
                        )
                        self._json(200, comment_to_dict(comment))
                    else:
                        review.store.delete_comment(self._selected.sha256, comment_id)
                        self._bytes(204, b"")
                else:
                    name = "index.html" if path == "/" else path.removeprefix("/static/")
                    if path != "/" and _STATIC_NAME.fullmatch(name) is None:
                        self._error(404, "not_found", "file not found")
                        return
                    target = _STATIC / name
                    if not target.is_file() or target.resolve().parent != _STATIC.resolve():
                        self._error(404, "not_found", "file not found")
                        return
                    if path == "/":
                        payload = self._with_manifest(target.read_text(encoding="utf-8"))
                        self._bytes(200, payload, "text/html; charset=utf-8")
                    else:
                        self._bytes(200, target.read_bytes(), _STATIC_TYPES[target.suffix])

            def _dispatch(self) -> None:
                try:
                    try:
                        self._route()
                    except _Handled:
                        pass
                    except UnknownCommentError as exc:
                        self._json(404, {"error": exc.to_dict()})
                    except UnknownRoundError as exc:
                        self._json(404, {"error": exc.to_dict()})
                    except UnknownQuestionError as exc:
                        self._json(404, {"error": exc.to_dict()})
                    except UnknownProposalError as exc:
                        self._json(404, {"error": exc.to_dict()})
                    except TasteRefusal as exc:
                        self._json(409, {"error": exc.to_dict()})
                    except VoiceError as exc:
                        self._json(404 if exc.code == "voice_fix_missing" else 409,
                                   {"error": exc.to_dict()})
                    except CarriedQuestionError as exc:
                        self._json(409, {"error": exc.to_dict()})
                    except AnswerConflictError as exc:
                        self._json(
                            409,
                            {"error": exc.to_dict(), "comment": comment_to_dict(exc.comment)},
                        )
                    except RoundConflictError as exc:
                        self._json(409, {"error": exc.to_dict()})
                    except home_bridge.ConflictError as exc:
                        self._json(409, {"error": exc.to_dict()})
                    except VersionError as exc:
                        self._json(409, {"error": exc.to_dict()})
                    except ValidationError as exc:
                        self._json(400, {"error": exc.to_dict()})
                    except RenderError as exc:
                        self._error(503, "cover_render", str(exc))
                    except YapError as exc:
                        status = 503 if exc.code == "review_locked" else 500
                        self._json(status, {"error": exc.to_dict()})
                    except (ConnectionError, TimeoutError):
                        self.close_connection = True
                    except Exception:
                        self._error(500, "internal_error", "internal server error")
                except OSError:
                    self.close_connection = True

            def do_GET(self) -> None:
                self._dispatch()

            def do_POST(self) -> None:
                self._dispatch()

            def do_PATCH(self) -> None:
                self._dispatch()

            def do_DELETE(self) -> None:
                self._dispatch()

            def do_HEAD(self) -> None:
                self._dispatch()

            def __getattr__(self, name: str):
                if name.startswith("do_"):
                    return self._dispatch
                raise AttributeError(name)

        return Handler


class _Handled(Exception):
    """Mark a request whose response has already been sent."""
