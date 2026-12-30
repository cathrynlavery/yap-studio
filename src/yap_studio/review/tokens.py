"""Private persistent review token files for stable relaunch URLs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from yap_studio import background
from yap_studio.errors import InputError

SCHEMA = "yap-studio/review-tokens@1"
TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{20,128}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
ENV_TOKEN_FILE = "YAP_STUDIO_REVIEW_TOKEN_FILE"


def is_valid_token(value: object) -> bool:
    """Return whether value is a non-empty URL-safe review token."""
    return isinstance(value, str) and TOKEN_RE.fullmatch(value) is not None


def validate_token_path(path: Path) -> Path:
    """Reject symlinks, directories, and dot-segments before touching a token file."""
    raw = str(path)
    if not raw or path.name in {"", ".", ".."} or raw.endswith(("/", "\\")):
        raise InputError(raw, "token file must be a regular file path")
    if path.is_symlink():
        raise InputError(raw, "token file must not be a symlink")
    if path.exists() and path.is_dir():
        raise InputError(raw, "token file must be a file, not a directory")
    return path.parent.resolve() / path.name


def load_tokens(path: Path) -> dict[str, Any] | None:
    """Read and validate an existing token file without following symlinks or blocking on FIFOs."""
    checked = validate_token_path(path)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(checked, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise InputError(
            str(checked), f"could not read token file: {exc.strerror or exc}",
        ) from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            os.close(fd)
            raise InputError(str(checked), "token file must be a regular file")
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            data = json.load(handle)
            if (
                not isinstance(data, dict)
                or set(data) != {"schema", "list", "videos"}
                or data["schema"] != SCHEMA
                or (data["list"] is not None and not is_valid_token(data["list"]))
                or not isinstance(data["videos"], dict)
                or any(
                    not isinstance(sha, str)
                    or SHA256_RE.fullmatch(sha) is None
                    or not is_valid_token(token)
                    for sha, token in data["videos"].items()
                )
            ):
                raise InputError(
                    str(checked),
                    "not a valid review token file; move it aside to start fresh",
                )
            if os.name == "posix" and (info.st_mode & 0o077) != 0:
                try:
                    os.fchmod(handle.fileno(), 0o600)
                except OSError as exc:
                    raise InputError(
                        str(checked),
                        "token file is readable by other users and its permissions could not "
                        f"be tightened to 0600: {exc.strerror or exc}",
                    ) from exc
    except InputError:
        raise
    except (OSError, UnicodeError, ValueError) as exc:
        raise InputError(
            str(checked), "not a valid review token file; move it aside to start fresh",
        ) from exc
    return {"schema": SCHEMA, "list": data["list"], "videos": dict(data["videos"])}


def save_tokens(
    path: Path,
    *,
    list_token: str | None,
    video_tokens: Mapping[str, str],
) -> Path:
    """Atomically write a private (0600) review token file."""
    checked = validate_token_path(path)
    if list_token is not None and not is_valid_token(list_token):
        raise InputError(str(checked), "invalid list review token")
    cleaned: dict[str, str] = {}
    for sha, token in video_tokens.items():
        if (not isinstance(sha, str)
                or SHA256_RE.fullmatch(sha) is None
                or not is_valid_token(token)):
            raise InputError(str(checked), "invalid video review token")
        cleaned[sha] = token
    try:
        checked.parent.mkdir(parents=True, exist_ok=True)
        background.write_json(checked, {
            "schema": SCHEMA,
            "list": list_token,
            "videos": cleaned,
        })
    except OSError as exc:
        raise InputError(
            str(checked), f"could not save token file: {exc.strerror or exc}",
        ) from exc
    return checked


@contextmanager
def _token_lock(checked: Path) -> Iterator[None]:
    """Serialize concurrent load-modify-save updates on the same token file."""
    if os.name != "posix":
        yield
        return
    import fcntl

    lock_path = checked.with_name(f".{checked.name}.lock")
    try:
        checked.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise InputError(
            str(checked), f"could not lock token file: {exc.strerror or exc}",
        ) from exc
    try:
        os.fchmod(fd, 0o600)
        lock = os.fdopen(fd, "w")
    except BaseException as exc:
        os.close(fd)
        if isinstance(exc, OSError):
            raise InputError(
                str(checked), f"could not lock token file: {exc.strerror or exc}",
            ) from exc
        raise
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError as exc:
            raise InputError(
                str(checked), f"could not lock token file: {exc.strerror or exc}",
            ) from exc
        yield


def resolve_tokens(
    path: Path,
    *,
    shas: Sequence[str],
    needs_list: bool,
    existing_video_tokens: Mapping[str, str] | None = None,
) -> tuple[str | None, dict[str, str]]:
    """Load saved tokens, mint any missing ones, persist atomically, and return active tokens."""
    checked = validate_token_path(path)
    with _token_lock(checked):
        data = load_tokens(checked)
        saved_list: str | None = data["list"] if data is not None else None
        saved_videos: dict[str, str] = dict(data["videos"]) if data is not None else {}
        changed = data is None

        if needs_list and saved_list is None:
            saved_list = secrets.token_urlsafe(24)
            changed = True

        active_videos: dict[str, str] = {}
        fallback = existing_video_tokens or {}
        for sha in shas:
            token = saved_videos.get(sha)
            if token is None:
                candidate = fallback.get(sha)
                token = candidate if is_valid_token(candidate) else secrets.token_urlsafe(24)
                saved_videos[sha] = token
                changed = True
            active_videos[sha] = token

        if changed:
            save_tokens(checked, list_token=saved_list, video_tokens=saved_videos)
    return (saved_list if needs_list else None), active_videos


def _url_token(url: object) -> str | None:
    if not isinstance(url, str) or not url:
        return None
    values = parse_qs(urlsplit(url).query).get("t")
    if not values:
        return None
    candidate = values[0]
    return candidate if is_valid_token(candidate) else None


def extract_document_tokens(document: dict) -> tuple[str | None, dict[str, str]]:
    """Extract valid list and per-video tokens from a detached review document."""
    list_token = _url_token(document.get("list"))
    video_tokens: dict[str, str] = {}
    videos = document.get("videos")
    if isinstance(videos, list):
        for item in videos:
            if not isinstance(item, dict):
                continue
            sha = item.get("sha256")
            tok = _url_token(item.get("local_url") or item.get("url"))
            if isinstance(sha, str) and SHA256_RE.fullmatch(sha) and tok is not None:
                video_tokens[sha] = tok
    return list_token, video_tokens


def session_key(*, port: int | None, media: Sequence[str], versions: bool, covers: bool) -> str:
    """Return a deterministic hex digest identifying a review session's media and port."""
    payload = json.dumps(
        {"port": port, "versions": versions, "covers": covers, "media": list(media)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def auto_token_path(
    *, port: int | None, media: Sequence[str], versions: bool, covers: bool,
) -> Path:
    """Return the private auto-persisted token file path for a detached review session."""
    root = background.directory()
    folder = root / "tokens"
    try:
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
        root.chmod(0o700)
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        folder.chmod(0o700)
    except OSError as exc:
        raise InputError(
            str(folder), f"could not create token folder: {exc.strerror or exc}",
        ) from exc
    digest = session_key(port=port, media=media, versions=versions, covers=covers)
    return folder / f"review-{digest[:24]}.json"
