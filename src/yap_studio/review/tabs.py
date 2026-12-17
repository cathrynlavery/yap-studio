"""Shared review navigation and cooperative tab publication."""

import json
import logging
import os
import re
import secrets
import tempfile
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

SCHEMA = "yap-studio/review-tabs@1"
TAB_ID = re.compile(r"[a-z0-9-]{1,32}\Z")


def read_tabs(path: Path | None) -> dict:
    """Read navigation afresh; unavailable or malformed files hide navigation."""
    if path is None:
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if (isinstance(document, dict) and document.get("schema") == SCHEMA
                and isinstance(document.get("tabs"), list) and len(document["tabs"]) <= 6):
            return document
    except (OSError, ValueError):
        pass
    return {}


def _label(value: object) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 40


def _url(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except ValueError:
        return False


def tab_bar(document: dict, current: str | None) -> str:
    """Render the simple navigation markup also used by static galleries."""
    links = []
    for tab in document.get("tabs", []):
        if (not isinstance(tab, dict) or not isinstance(tab.get("id"), str)
                or not TAB_ID.fullmatch(tab["id"]) or not _label(tab.get("label"))):
            continue
        href = f' href="{escape(tab["url"], quote=True)}"' if _url(tab.get("url")) else ""
        selected = ' aria-current="page"' if tab["id"] == current else ""
        count = tab.get("waiting")
        label = tab["label"] + (f" ({count})" if type(count) is int and count >= 0 else "")
        links.append(f'<a class="review-tab"{href}{selected}>{escape(label)}</a>')
    return ('<nav class="review-tabs" aria-label="Review">' + "".join(links) + "</nav>"
            if links else "")


def next_review_link(document: dict, current: str | None) -> str:
    """Offer the next published review with work left, wrapping once."""
    tabs = [tab for tab in document.get("tabs", []) if isinstance(tab, dict)]
    start = next((i + 1 for i, tab in enumerate(tabs) if tab.get("id") == current), 0)
    for tab in tabs[start:] + tabs[:start]:
        if (tab.get("id") != current and type(tab.get("waiting")) is int and tab["waiting"] > 0
                and _url(tab.get("url")) and _label(tab.get("label"))):
            return (f'<a class="button-link primary" href="{escape(tab["url"], quote=True)}">'
                    f'Next review: {escape(tab["label"])}</a>')
    return ""


def covers_link(document: dict, path: Path) -> str:
    """Render a secondary link outside a media row's main link."""
    links = document.get("links")
    link = links.get(str(path.resolve())) if isinstance(links, dict) else None
    if (not isinstance(link, dict) or not _label(link.get("label"))
            or not _url(link.get("url"))):
        return ""
    return (f'<a class="review-covers-link" href="{escape(link["url"], quote=True)}">'
            f'{escape(link["label"])}</a>')


class TabPublisher:
    """Publish one tab without replacing other tools' entries."""

    def __init__(self, path: Path, tab_id: str, url: str, waiting: Callable[[], int]) -> None:
        self.path, self.tab_id, self.url, self.waiting = path, tab_id, url, waiting
        self.owner = f"{os.getpid()}:{secrets.token_hex(8)}"
        self.claimed = False
        self.stopped = threading.Event()
        self.warned = False

    def update(self, *, clear: bool = False) -> None:
        """Lock, re-read and atomically replace only when our count or URL changes."""
        try:
            import fcntl

            url, waiting = (None, None) if clear else (self.url, self.waiting())
            with Path(str(self.path) + ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if self.stopped.is_set() and not clear:
                    return
                try:
                    document = json.loads(self.path.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    document = {"schema": SCHEMA, "tabs": []}
                if (not isinstance(document, dict) or document.get("schema") != SCHEMA
                        or not isinstance(document.get("tabs"), list)):
                    raise ValueError("invalid review tabs file")
                tabs = document["tabs"]
                entry = next((tab for tab in tabs
                              if isinstance(tab, dict) and tab.get("id") == self.tab_id), None)
                if (self.claimed or clear) and (entry is None or entry.get("owner") != self.owner):
                    if not self.stopped.is_set():
                        logging.getLogger(__name__).info("review tab %s changed owner", self.tab_id)
                    self.stopped.set()
                    return
                if (entry is not None and entry.get("owner") == self.owner
                        and entry.get("url") == url and entry.get("waiting") == waiting):
                    return
                if entry is None:
                    if len(tabs) >= 6:
                        raise ValueError("review tabs file already has 6 tabs")
                    entry = {"id": self.tab_id, "label": self.tab_id[:1].upper() + self.tab_id[1:]}
                    tabs.append(entry)
                entry.update(owner=self.owner, url=url, waiting=waiting,
                             updated_at=datetime.now(UTC).isoformat())
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w", encoding="utf-8", dir=self.path.parent, delete=False,
                    ) as output:
                        temporary = Path(output.name)
                        json.dump(document, output, ensure_ascii=False)
                        output.write("\n")
                    os.replace(temporary, self.path)
                    self.claimed = True
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
        except Exception as exc:
            if not self.warned:
                logging.getLogger(__name__).warning("could not publish review tab: %s", exc)
                self.warned = True

    def close(self) -> None:
        """Stop updates and clear the link only while we still own the entry."""
        self.stopped.set()
        self.update(clear=True)

    def start(self) -> None:
        """Publish at startup, then check every 15 seconds until the server closes."""
        self.update()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self.stopped.wait(15):
            self.update()
