"""Deliver local hooks from the file review store."""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import signal
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.paths import atomic_write_text
from yap_studio.review import youtube_draft
from yap_studio.review.store import ReviewStore, data_dir
from yap_studio.taste.covers import is_cover

_FILE = re.compile(r"([0-9a-f]{64})\.json")
_BACKOFF = (15, 30, 60, 120)
_RETRY_WINDOW = 24 * 60 * 60


def _read_json(path: Path, *, missing: dict | None = None) -> dict:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(document, dict):
            return document
    except FileNotFoundError as exc:
        if missing is not None:
            return missing
        raise InputError(str(path), "create this file to configure decision hooks") from exc
    except (OSError, ValueError, RecursionError) as exc:
        raise InputError(str(path), f"expected a JSON object ({exc})") from exc
    raise InputError(str(path), "expected a JSON object")


def _local_url(url: object) -> str:
    if not isinstance(url, str) or any(char.isspace() or ord(char) < 32 for char in url):
        raise ValueError
    url = re.sub(r"^(https?://)::1(?=[/?#]|$)", r"\g<1>[::1]", url, flags=re.I)
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not re.fullmatch(
        r"(?:localhost|\[::1\]|127(?:\.[0-9]+){1,3})(?::[0-9]+)?", parts.netloc, re.I
    ):
        raise ValueError
    if parts.hostname.startswith("127."):
        socket.inet_aton(parts.hostname)
    if parts.port is not None and not 0 < parts.port < 65536:
        raise ValueError
    return url


def _config(path: Path) -> dict:
    document = _read_json(path)
    config = document.get("on_decision")
    if not isinstance(config, dict) or not {"command", "webhook"}.intersection(config):
        raise ValidationError(str(path), "on_decision requires a command or webhook")
    if "command" in config:
        command = config["command"]
        if (not isinstance(command, list) or not command or not command[0]
                or any(not isinstance(arg, str) or "\0" in arg for arg in command)):
            raise ValidationError(str(path), "on_decision.command must be a non-empty argv list")
    if "webhook" in config:
        try:
            _local_url(config["webhook"])
        except (ValueError, OSError) as exc:
            raise ValidationError(
                str(path), "local webhook only (HTTP or HTTPS loopback URL)"
            ) from exc
    if "timeout_s" in config:
        timeout = config["timeout_s"]
        if type(timeout) is not int or timeout < 1:
            raise ValidationError(str(path), "on_decision.timeout_s must be a positive integer")
    return document


def _state(path: Path) -> dict:
    missing: dict = {}
    state = _read_json(path, missing=missing)
    if state is not missing and (not isinstance(state.get("seen"), dict)
                                 or not isinstance(state.get("pending"), list)):
        raise InputError(str(path), "expected a seen object and pending list")
    return state


def _media_paths(path: Path) -> dict[str, str]:
    try:
        entries = _read_json(path, missing={}).get("entries")
    except InputError:
        return {}
    newest: dict[str, tuple[int, str]] = {}
    if isinstance(entries, dict):
        for name, entry in entries.items():
            if not isinstance(entry, dict) or not Path(name).is_absolute():
                continue
            sha, mtime = entry.get("sha256"), entry.get("mtime_ns")
            if isinstance(sha, str) and type(mtime) is int:
                if sha not in newest or mtime > newest[sha][0]:
                    newest[sha] = (mtime, name)
    return {sha: name for sha, (_, name) in newest.items()}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _send(target: str, config: dict, event: dict, root: Path) -> str | None:
    payload = json.dumps(event)
    if target not in config:
        return "target is no longer configured"
    timeout = config.get("timeout_s", 120)
    try:
        if target == "command":
            env = os.environ | {
                "YAP_STUDIO_DATA_DIR": str(root),
                **{f"YAP_{key.upper()}": event[key] or ""
                   for key in ("decision", "sha", "title", "path")},
            }
            result = subprocess.run(config[target], input=payload, text=True, encoding="utf-8",
                                    errors="replace", timeout=timeout, capture_output=True, env=env)
            if result.returncode:
                output = (result.stderr.strip() or result.stdout.strip())[-300:]
                reason = f"exit {result.returncode}"
                return f"{reason}: {output}" if output else reason
        else:
            request = Request(_local_url(config[target]), data=payload.encode("utf-8"),
                              headers={"Content-Type": "application/json"}, method="POST")
            opener = build_opener(ProxyHandler({}), _NoRedirect())
            with opener.open(request, timeout=10) as response:
                if not 200 <= response.status < 300:
                    return f"HTTP {response.status}"
    except subprocess.TimeoutExpired as exc:
        output = exc.stderr or exc.stdout or ""
        # POSIX hands back bytes here even in text mode; Windows hands back str.
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        output = output.strip()[-300:]
        message = f"timed out after {timeout}s"
        return f"{message}: {output}" if output else message
    except (OSError, ValueError, HTTPException) as exc:
        return str(exc) or type(exc).__name__
    return None


def _log(event: dict, target: str, outcome: str, at: float, detail: str = "") -> None:
    stamp = datetime.fromtimestamp(at, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"{stamp} {outcome} {target} {event['decision']} {event['sha'][:12]} {event['title']}"
    print(" ".join((line + detail).splitlines()), file=sys.stderr, flush=True)


class _Watcher:
    def __init__(self, root: Path, config: dict, clock: Callable[[], float]) -> None:
        self.root = root.expanduser().resolve()
        self.store = ReviewStore(root)
        self.directory = root / "decisions"
        self.state_path = root / "hooks-state.json"
        self.config = config
        self.targets = tuple(target for target in ("command", "webhook") if target in config)
        self.clock = clock
        state = _state(self.state_path)
        self.seed = not state
        self.seen = state.get("seen", {})
        self.pending = state.get("pending", [])
        self.cached: dict[str, tuple[int, int]] = {}

    def save(self) -> None:
        state = {"schema": "yap-studio/hooks-state@1", "seen": self.seen, "pending": self.pending}
        atomic_write_text(self.state_path, json.dumps(state) + "\n")

    def scan(self) -> None:
        try:
            files = list(self.directory.iterdir())
        except (FileNotFoundError, NotADirectoryError):
            files = []
        active = set()
        changed = self.seed
        media = None
        events = []
        for path in files:
            match = _FILE.fullmatch(path.name)
            if not match:
                continue
            sha = match[1]
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            active.add(sha)
            signature = (info.st_mtime_ns, info.st_size)
            if self.cached.get(sha) == signature:
                continue
            self.cached.pop(sha, None)
            try:
                # Only the current decision is saved. The latest send includes every open note.
                recorded = self.store._decision(sha)
            except (InputError, RecursionError):
                continue
            self.cached[sha] = signature
            if sha not in self.seen:
                self.seen[sha] = {"approved": None, "notes": None}
                changed = True
            for kind, key, time_key in (("approved", "approved", "approved_at"),
                                        ("notes", "notes_sent", "sent_at")):
                decision = recorded[key]
                if decision is None or self.seen[sha][kind] == decision[time_key]:
                    continue
                at = self.seen[sha][kind] = decision[time_key]
                changed = True
                if self.seed:
                    continue
                if media is None:
                    media = _media_paths(self.directory.parent / "media-index.json")
                name = media.get(sha)
                events.append({
                    "schema": "yap-studio/decision-event@1", "id": f"{sha}:{kind}:{at}",
                    "sha": sha, "title": Path(name).stem if name else sha[:12], "decision": kind,
                    "path": name, "at": at, "reviewer": decision.get("reviewer"),
                    "media": "cover" if name and is_cover(name) else "video",
                    "fixes": sum(ref["kind"] == "fix" for ref in decision["comments"])
                    if kind == "notes" else None,
                    **({"cover_choice": decision["cover_choice"]}
                       if kind == "approved" and "cover_choice" in decision else {}),
                })
        events.sort(key=lambda event: (event["at"], event["decision"] == "approved"))
        for event in events:
            self.pending.extend({"event": event, "target": target, "attempts": 0,
                                 "first_at": 0, "next_at": self.clock(), "last_error": ""}
                                for target in self.targets)
        for sha in self.seen.keys() - active:
            del self.seen[sha]
            self.cached.pop(sha, None)
            changed = True
        if changed:
            self.save()
        self.seed = False

    def deliver(self, stopping: Callable[[], bool]) -> None:
        for item in self.pending.copy():
            if stopping():
                break
            now = self.clock()
            if item["next_at"] > now:
                continue
            event, target = item["event"], item["target"]
            first_attempt = not item["attempts"]
            if first_attempt:
                item["first_at"] = now
            deadline = item["first_at"] + _RETRY_WINDOW
            error = item["last_error"]
            if now < deadline:
                item["attempts"] += 1
                if first_attempt:
                    self.save()
                error = _send(target, self.config, event, self.root)
                now = self.clock()
            if error is None:
                self.pending.remove(item)
                outcome, detail = "DELIVERED", ""
            elif now >= deadline:
                self.pending.remove(item)
                outcome, detail = "GAVE_UP", f": {error}"
            else:
                delay = _BACKOFF[min(item["attempts"] - 1, len(_BACKOFF) - 1)]
                item["next_at"] = min(now + delay, deadline)
                item["last_error"] = error
                outcome, detail = "FAILED", f" (retry in {item['next_at'] - now:.0f}s): {error}"
            self.save()
            _log(event, target, outcome, now, detail)


class _DirectoryWatch:
    def __init__(self, directory: Path, queue: select.kqueue) -> None:
        self.directory = directory
        self.queue = queue
        self.fd: int | None = None
        self.identity: tuple[int, int] | None = None

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = self.identity = None

    def update(self) -> bool:
        try:
            info = self.directory.stat()
            if (info.st_dev, info.st_ino) == self.identity:
                return True
            self.close()
            self.fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        except (FileNotFoundError, NotADirectoryError):
            self.close()
            return False
        info = os.fstat(self.fd)
        self.identity = (info.st_dev, info.st_ino)
        self.queue.control([select.kevent(
            self.fd, filter=select.KQ_FILTER_VNODE, flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
            fflags=(select.KQ_NOTE_WRITE | select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME
                    | select.KQ_NOTE_EXTEND),
        )], 0)
        return True


def watch(root: Path, *, once: bool = False, clock: Callable[[], float] = time.time) -> int:
    config = _config(root / "hooks.json")["on_decision"]
    stopped = False

    def stop(_signum: int, _frame: object) -> None:
        nonlocal stopped
        stopped = True

    with ExitStack() as cleanup:
        # Windows has no flock. Keep the watcher usable there without a process lock.
        if os.name != "nt":
            import fcntl

            lock_path = root / "hooks.lock"
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            cleanup.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"error: another hooks watcher holds {lock_path}", file=sys.stderr)
                return 73
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(signum, stop)
            cleanup.callback(signal.signal, signum, previous)
        watcher = _Watcher(root, config, clock)
        queue = directory = None
        if not once and hasattr(select, "kqueue"):
            queue = select.kqueue()
            cleanup.callback(queue.close)
            directory = _DirectoryWatch(watcher.directory, queue)
            cleanup.callback(directory.close)
            queue.control([select.kevent(signum, filter=select.KQ_FILTER_SIGNAL,
                                         flags=select.KQ_EV_ADD)
                           for signum in (signal.SIGINT, signal.SIGTERM)], 0)
        while not stopped:
            interval = 30 if directory is not None and directory.update() else 2
            watcher.scan()
            watcher.deliver(lambda: stopped)
            if once or stopped:
                break
            now = clock()
            due = min((item["next_at"] for item in watcher.pending), default=now + interval)
            delay = max(0, min(due - now, interval))
            if queue is None:
                time.sleep(delay)
            else:
                queue.control(None, 1, delay)
    return 0


def _command(args: argparse.Namespace) -> int:
    try:
        root = (args.data_dir or data_dir()).expanduser().resolve()
        if args.hooks_command == "watch":
            return watch(root, once=args.once)
        path = root / "hooks.json"
        config = _config(path)
        state = _state(root / "hooks-state.json")
        print(path)
        print(json.dumps(config, indent=2))
        print(f"Seen shas: {len(state.get('seen', {}))}")
        print(f"Pending deliveries: {len(state.get('pending', []))}")
        return 0
    except (YapError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("hooks", help="run local hooks for file review decisions")
    commands = parser.add_subparsers(dest="hooks_command", required=True)
    watch_parser = commands.add_parser("watch", help="watch for approvals and sent notes")
    watch_parser.add_argument("--once", action="store_true", help="deliver due events once")
    show_parser = commands.add_parser("show", help="show hook configuration and delivery counts")
    for command in (watch_parser, show_parser):
        command.add_argument("--data-dir", type=Path, metavar="PATH", help="use this review store")
        command.set_defaults(func=_command)
    youtube_draft.add_parser(commands)
