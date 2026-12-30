"""macOS launchd persistence and health-check supervision for detached reviews."""

from __future__ import annotations

import http.client
import math
import os
import plistlib
import re
import select
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlsplit

from yap_studio import background
from yap_studio.review import tokens

SCHEMA = "yap-studio/review-keep@1"
LABEL_PREFIX = "app.yapstudio.review."
LABEL_RE = re.compile(r"^app\.yapstudio\.review\.[0-9a-f]{16}$")
DEFAULT_HEALTH_INTERVAL_S = 30.0
DEFAULT_HEALTH_TIMEOUT_S = 5.0
DEFAULT_MAX_FAILURES = 3
_MAX_BACKOFF_EXPONENT = 5
_CHILD_POLL_SLICE_S = 0.5


def supported() -> bool:
    """Return whether launchd login-item supervision is available."""
    return sys.platform == "darwin"


def launch_agents_dir() -> Path:
    """Return the current user's LaunchAgents folder."""
    return Path.home() / "Library" / "LaunchAgents"


def label_for(*, port: int | None, media: Sequence[str], versions: bool, covers: bool) -> str:
    """Return a deterministic LaunchAgent label for one review session."""
    digest = tokens.session_key(port=port, media=media, versions=versions, covers=covers)
    return f"{LABEL_PREFIX}{digest[:16]}"


def _validate_label(label: str) -> str:
    if not isinstance(label, str) or LABEL_RE.fullmatch(label) is None:
        raise ValueError(f"invalid launchd label: {label!r}")
    return label


def plist_path(label: str) -> Path:
    """Return the LaunchAgent plist path for a validated review label."""
    _validate_label(label)
    return launch_agents_dir() / f"{label}.plist"


def spec_path(label: str) -> Path:
    """Return the private supervisor spec path for a validated review label."""
    _validate_label(label)
    return background.directory() / f"keep-{label}.json"


def _status_path(label: str) -> Path:
    _validate_label(label)
    return background.directory() / f"keep-status-{label}.json"


_PASSTHROUGH_ENV_KEYS = ("PATH", "HOME")
_PATH_ENV_KEYS = (
    "YAP_STUDIO_DATA_DIR",
    "YAP_STUDIO_CACHE",
    "YAP_STUDIO_CONFIG",
    "YAP_STUDIO_FFMPEG",
    "YAP_STUDIO_FFPROBE",
    "YAP_STUDIO_CHROME",
)


def _preserved_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _PASSTHROUGH_ENV_KEYS:
        value = os.environ.get(key)
        if value:
            env[key] = value
    for key in _PATH_ENV_KEYS:
        value = os.environ.get(key)
        if value:
            env[key] = os.path.abspath(os.path.expanduser(value))
    return env


def _write_plist(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    data = plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True)
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            os.fchmod(fd, 0o644)
            output = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with output:
            output.write(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _run_launchctl(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15, check=False,
    )


def _is_not_loaded(result: subprocess.CompletedProcess[str]) -> bool:
    if result.returncode == 0:
        return False
    if result.returncode in {3, 113}:
        return True
    text = f"{result.stdout}\n{result.stderr}".lower()
    return any(
        phrase in text
        for phrase in (
            "no such process",
            "could not find service",
            "could not find specified service",
            "service not found",
        )
    )


def _bootout(label: str, plist: Path) -> bool:
    """Unload a LaunchAgent; return True only if unloaded or confirmed not loaded."""
    domain = _domain()
    try:
        res1 = _run_launchctl(["launchctl", "bootout", f"{domain}/{label}"])
        if res1.returncode == 0 or _is_not_loaded(res1):
            return True
        if plist.exists():
            res2 = _run_launchctl(["launchctl", "bootout", domain, str(plist)])
            if res2.returncode == 0 or _is_not_loaded(res2):
                return True
            res3 = _run_launchctl(["launchctl", "unload", "-w", str(plist)])
            if res3.returncode == 0 or _is_not_loaded(res3):
                return True
        check = _run_launchctl(["launchctl", "print", f"{domain}/{label}"])
        return _is_not_loaded(check)
    except (OSError, subprocess.SubprocessError):
        return False


def _bootstrap(plist: Path) -> subprocess.CompletedProcess[str]:
    result = _run_launchctl(["launchctl", "bootstrap", _domain(), str(plist)])
    if result.returncode == 0:
        return result
    # launchd can briefly return error 5/37 right after bootout of the same label.
    time.sleep(0.25)
    retry = _run_launchctl(["launchctl", "bootstrap", _domain(), str(plist)])
    if retry.returncode == 0:
        return retry
    fallback = _run_launchctl(["launchctl", "load", "-w", str(plist)])
    return fallback if fallback.returncode == 0 else retry


def _strip_flag(command: Sequence[str], flag: str) -> list[str]:
    cleaned: list[str] = []
    iterator = iter(command)
    for part in iterator:
        if part == flag:
            next(iterator, None)
            continue
        cleaned.append(part)
    return cleaned


def _document_url(saved: dict) -> str:
    links = saved.get("document") or {}
    phone = links.get("phone") or {}
    videos = links.get("videos") or []
    return phone.get("url") or links.get("list") or (videos[0]["url"] if videos else "")


def _document_bound_port(document: dict) -> int | None:
    videos = document.get("videos")
    if isinstance(videos, list) and videos and isinstance(videos[0], dict):
        target = videos[0].get("local_url") or videos[0].get("url")
        if isinstance(target, str) and target:
            return urlsplit(target).port
    list_url = document.get("list")
    if isinstance(list_url, str) and list_url:
        return urlsplit(list_url).port
    return None


def _cleanup_agent_files(label: str, plist: Path, spec_file: Path, record: Path) -> None:
    folder = background.directory()
    plist.unlink(missing_ok=True)
    spec_file.unlink(missing_ok=True)
    _status_path(label).unlink(missing_ok=True)
    (folder / f"keep-{label}.log").unlink(missing_ok=True)
    background.remove_record(record)


def install(
    command: list[str],
    *,
    media: list[str],
    versions: bool,
    covers: bool,
    port: int | None,
    token_file: Path,
    json_output: bool,
    bound_port: int | None = None,
) -> dict | None:
    """Install and bootstrap a macOS LaunchAgent supervising a detached review."""
    folder = background.directory()
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    folder.chmod(0o700)

    label = label_for(port=port, media=media, versions=versions, covers=covers)
    plist = plist_path(label)
    spec_file = spec_path(label)
    status_file = _status_path(label)
    record = folder / f"review-keep-{label.removeprefix(LABEL_PREFIX)}.json"
    child_log = record.with_suffix(".log")
    supervisor_log = folder / f"keep-{label}.log"

    if not _bootout(label, plist):
        background.error(
            f"could not unload existing launchd agent {label}; try again",
            "review_keep_failed",
            json_output=json_output,
        )
        return None
    background.remove_record(record)
    status_file.unlink(missing_ok=True)

    base_command = _strip_flag(command, "--token-file")
    spec: dict[str, object] = {
        "schema": SCHEMA,
        "label": label,
        "command": base_command,
        "media": media,
        "versions": versions,
        "covers": covers,
        "port": port,
        "token_file": str(token_file),
        "record": str(record),
        "log": str(child_log),
        "status_file": str(status_file),
        "health_interval_s": DEFAULT_HEALTH_INTERVAL_S,
        "health_timeout_s": DEFAULT_HEALTH_TIMEOUT_S,
        "max_failures": DEFAULT_MAX_FAILURES,
    }
    if type(bound_port) is int and 1 <= bound_port <= 65535:
        spec["bound_port"] = bound_port
    background.write_json(spec_file, spec)

    plist_payload = {
        "Label": label,
        "ProgramArguments": [
            sys.executable, "-m", "yap_studio", "review", "--keep-supervise", str(spec_file),
        ],
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 5,
        "StandardOutPath": str(supervisor_log),
        "StandardErrorPath": str(supervisor_log),
    }
    env = _preserved_env()
    if env:
        plist_payload["EnvironmentVariables"] = env

    try:
        _write_plist(plist, plist_payload)
    except OSError as exc:
        _cleanup_agent_files(label, plist, spec_file, record)
        background.error(f"could not write launchd plist: {exc}", "review_keep_failed",
                         json_output=json_output)
        return None

    try:
        result = _bootstrap(plist)
    except (OSError, subprocess.SubprocessError) as exc:
        _cleanup_agent_files(label, plist, spec_file, record)
        background.error(f"could not load launchd agent: {exc}", "review_keep_failed",
                         json_output=json_output)
        return None
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or f"exit {result.returncode}").strip()
        _cleanup_agent_files(label, plist, spec_file, record)
        background.error(f"could not load launchd agent: {detail}", "review_keep_failed",
                         json_output=json_output)
        return None

    deadline = time.monotonic() + 120
    while not record.exists():
        if status_file.exists():
            failure = background.read_record(status_file)
            if isinstance(failure, dict) and failure.get("state") == "failed":
                _bootout(label, plist)
                child_lines = background.log_lines(child_log)
                sup_lines = background.log_lines(supervisor_log)
                _cleanup_agent_files(label, plist, spec_file, record)
                if child_lines:
                    for line in child_lines:
                        background.relay_child_line(line, json_output=json_output)
                else:
                    detail = (
                        str(failure.get("detail") or "")
                        or (sup_lines[-1] if sup_lines else "")
                        or "kept review failed to start"
                    )
                    background.error(detail, "review_start_failed", json_output=json_output)
                return None
        if time.monotonic() >= deadline:
            _bootout(label, plist)
            child_lines = background.log_lines(child_log)
            sup_lines = background.log_lines(supervisor_log)
            _cleanup_agent_files(label, plist, spec_file, record)
            if not json_output:
                for line in child_lines + sup_lines:
                    background.relay_child_line(line, json_output=False)
            elif child_lines:
                for line in child_lines:
                    background.relay_child_line(line, json_output=True)
            background.error("kept review did not become ready within 120 seconds; stopped it",
                             "review_ready_timeout", json_output=json_output)
            return None
        time.sleep(0.1)

    saved = background.read_record(record)
    if saved is None or not isinstance(saved.get("document"), dict):
        _bootout(label, plist)
        _cleanup_agent_files(label, plist, spec_file, record)
        background.error("kept review readiness record could not be read",
                         "review_record_unreadable", json_output=json_output)
        return None
    status_file.unlink(missing_ok=True)
    return {
        **saved,
        "keep": {
            "label": label,
            "plist": str(plist),
            "token_file": str(token_file),
        },
    }


def _probe_url(document: dict) -> str | None:
    videos = document.get("videos")
    if isinstance(videos, list) and videos and isinstance(videos[0], dict):
        target = videos[0].get("local_url") or videos[0].get("url")
        if isinstance(target, str) and target:
            parsed = urlsplit(target)
            path = parsed.path.rstrip("/") + "/api/review"
            return parsed._replace(path=path).geturl()
    list_url = document.get("list")
    return list_url if isinstance(list_url, str) and list_url else None


def probe_healthy(document: dict, *, timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S) -> bool:
    """Return True iff the review server answers a live HTTP 200 within timeout_s."""
    url = _probe_url(document)
    if url is None:
        return False
    parsed = urlsplit(url)
    if not parsed.hostname or parsed.port is None:
        return False
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=timeout_s)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        response.read()
        return response.status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def _spawn_child(argv: list[str], *, log_path: Path) -> subprocess.Popen[str]:
    log_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    log_path.parent.chmod(0o700)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(log_path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        output = os.fdopen(fd, "a")
    except BaseException:
        os.close(fd)
        raise
    with output:
        return subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=output,
            close_fds=True,
        )


def _positive_finite(value: object, default: float) -> float | None:
    if value is None:
        return default
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def _read_spec(path: Path) -> dict | None:
    data = background.read_record(path)
    if (
        data is None
        or data.get("schema") != SCHEMA
        or not isinstance(data.get("label"), str)
        or LABEL_RE.fullmatch(data["label"]) is None
        or not isinstance(data.get("command"), list)
        or not data["command"]
        or not all(isinstance(part, str) for part in data["command"])
        or not isinstance(data.get("token_file"), str)
        or not isinstance(data.get("record"), str)
        or not isinstance(data.get("log"), str)
    ):
        return None
    interval = _positive_finite(data.get("health_interval_s"), DEFAULT_HEALTH_INTERVAL_S)
    timeout = _positive_finite(data.get("health_timeout_s"), DEFAULT_HEALTH_TIMEOUT_S)
    max_failures = data.get("max_failures", DEFAULT_MAX_FAILURES)
    if (
        interval is None
        or timeout is None
        or type(max_failures) is not int
        or max_failures < 1
    ):
        return None
    return data


def _backoff_seconds(failures: int) -> float:
    return min(float(2 ** min(max(failures, 0), _MAX_BACKOFF_EXPONENT)), 30.0)


def _build_child_argv(spec: dict, *, bound_port: int | None) -> list[str]:
    base = _strip_flag(spec["command"], "--token-file")
    if spec.get("port") in (None, 0) and bound_port is not None and 1 <= bound_port <= 65535:
        base = [*_strip_flag(base, "--port"), "--port", str(bound_port)]
    return [
        *base,
        "--token-file", spec["token_file"],
        "--detached-record", spec["record"],
    ]


def supervise(spec_file: Path, *, stop_event: threading.Event | None = None) -> int:
    """Supervise a kept review server, restarting on exit or consecutive health probe failures."""
    spec = _read_spec(spec_file)
    if spec is None:
        print(f"error: invalid keep spec {spec_file}", file=sys.stderr, flush=True)
        return 2

    # Lock-free signal termination via a non-blocking self-pipe (never acquires locks in handlers).
    stop_requested = [False]
    pipe_r, pipe_w = os.pipe()
    os.set_blocking(pipe_r, False)
    os.set_blocking(pipe_w, False)
    previous_handlers: dict[int, object] = {}
    if threading.current_thread() is threading.main_thread() and stop_event is None:
        def _handle(_signum: int, _frame: object) -> None:
            stop_requested[0] = True
            try:
                os.write(pipe_w, b"\x01")
            except OSError:
                pass

        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[sig] = signal.signal(sig, _handle)

    def should_stop() -> bool:
        return stop_requested[0] or (stop_event is not None and stop_event.is_set())

    def wait_stop(seconds: float) -> bool:
        if should_stop():
            return True
        if stop_event is not None:
            return stop_event.wait(seconds)
        deadline = time.monotonic() + seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return should_stop()
            try:
                ready_fds, _, _ = select.select([pipe_r], [], [], remaining)
            except InterruptedError:
                if should_stop():
                    return True
                continue
            if ready_fds:
                try:
                    os.read(pipe_r, 64)
                except OSError:
                    pass
                return should_stop()

    record_path = Path(spec["record"])
    log_path = Path(spec["log"])
    status_file = Path(spec["status_file"]) if isinstance(spec.get("status_file"), str) else None
    health_interval_s = float(spec.get("health_interval_s", DEFAULT_HEALTH_INTERVAL_S))
    health_timeout_s = float(spec.get("health_timeout_s", DEFAULT_HEALTH_TIMEOUT_S))
    max_failures = int(spec.get("max_failures", DEFAULT_MAX_FAILURES))
    bound_port: int | None = (
        spec["bound_port"] if type(spec.get("bound_port")) is int else None
    )

    startup_failures = 0
    child: subprocess.Popen | None = None
    try:
        while not should_stop():
            record_path.unlink(missing_ok=True)
            child_argv = _build_child_argv(spec, bound_port=bound_port)
            try:
                child = _spawn_child(child_argv, log_path=log_path)
            except OSError as exc:
                print(f"warning: could not launch kept review: {exc}", file=sys.stderr, flush=True)
                if status_file is not None and startup_failures == 0:
                    try:
                        background.write_json(status_file, {"state": "failed", "detail": str(exc)})
                    except OSError:
                        pass
                startup_failures += 1
                wait_stop(_backoff_seconds(startup_failures))
                continue

            deadline = time.monotonic() + 120
            saved: dict | None = None
            while not should_stop():
                if record_path.exists():
                    saved = background.read_record(record_path)
                    if saved is not None and isinstance(saved.get("document"), dict):
                        break
                if child.poll() is not None:
                    break
                if time.monotonic() >= deadline:
                    print("warning: kept review timed out during startup; restarting",
                          file=sys.stderr, flush=True)
                    background.terminate(child)
                    break
                wait_stop(0.1)

            if should_stop():
                break

            if saved is None or child.poll() is not None:
                # If a remembered ephemeral port became busy, retry on an ephemeral port first.
                if spec.get("port") in (None, 0) and bound_port is not None:
                    bound_port = None
                    spec.pop("bound_port", None)
                    if not should_stop() and spec_file.exists():
                        try:
                            background.write_json(spec_file, spec)
                        except OSError:
                            pass
                    continue
                if status_file is not None and startup_failures == 0:
                    try:
                        background.write_json(
                            status_file,
                            {
                                "state": "failed",
                                "detail": f"review exited with code {child.poll()}",
                            },
                        )
                    except OSError:
                        pass
                startup_failures += 1
                wait_stop(_backoff_seconds(startup_failures))
                continue

            if status_file is not None:
                status_file.unlink(missing_ok=True)
            if spec.get("port") in (None, 0) and not spec.get("versions"):
                observed_port = _document_bound_port(saved["document"])
                if observed_port is not None and observed_port != bound_port:
                    bound_port = observed_port
                    spec["bound_port"] = bound_port
                    if not should_stop() and spec_file.exists():
                        try:
                            background.write_json(spec_file, spec)
                        except OSError:
                            pass

            startup_failures = 0
            consecutive_failures = 0
            next_probe_at = time.monotonic() + health_interval_s
            while not should_stop():
                sleep_s = min(_CHILD_POLL_SLICE_S, max(0.01, next_probe_at - time.monotonic()))
                if wait_stop(sleep_s):
                    break
                if child.poll() is not None:
                    print("warning: kept review exited; restarting", file=sys.stderr, flush=True)
                    break
                if time.monotonic() < next_probe_at:
                    continue
                next_probe_at = time.monotonic() + health_interval_s
                if probe_healthy(saved["document"], timeout_s=health_timeout_s):
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
                    if consecutive_failures >= max_failures:
                        print("warning: kept review failed health checks; restarting",
                              file=sys.stderr, flush=True)
                        background.terminate(child)
                        record_path.unlink(missing_ok=True)
                        break
    finally:
        if child is not None:
            background.terminate(child)
        record_path.unlink(missing_ok=True)
        for sig, previous in previous_handlers.items():
            signal.signal(sig, previous)
        os.close(pipe_r)
        os.close(pipe_w)
    return 0


def matching_specs(
    media: list[str] | None,
    *,
    versions: bool | None = None,
    port: int | None = None,
    token_file: Path | None = None,
) -> list[tuple[Path, dict]]:
    """Return kept spec files matching the selection criteria without mutating them."""
    selected = [str(Path(item).resolve()) for item in media] if media is not None else None
    resolved_token = str(token_file) if token_file is not None else None
    matches: list[tuple[Path, dict]] = []
    folder = background.directory()
    for path in sorted(folder.glob(f"keep-{LABEL_PREFIX}*.json")):
        spec = _read_spec(path)
        if spec is None:
            continue
        if selected is None:
            matches.append((path, spec))
            continue
        same_media = (
            spec.get("media") == selected
            and (versions is None or spec.get("versions") == versions)
        )
        same_port = False
        if port is not None and port > 0:
            if spec.get("port") == port or spec.get("bound_port") == port:
                same_port = True
            else:
                saved = background.read_record(Path(spec["record"]))
                if (saved is not None and isinstance(saved.get("document"), dict)
                        and _document_bound_port(saved["document"]) == port):
                    same_port = True
        same_token = resolved_token is not None and spec.get("token_file") == resolved_token
        if same_media or same_port or same_token:
            matches.append((path, spec))
    return matches


def stop_kept(
    media: list[str] | None,
    *,
    versions: bool | None = None,
    port: int | None = None,
    token_file: Path | None = None,
    json_output: bool = False,
) -> tuple[list[dict], bool, set[Path], list[dict]]:
    """Unload matching LaunchAgents, returning (stopped, failed, handled_records, stopped_specs)."""
    stopped: list[dict] = []
    failed = False
    handled_records: set[Path] = set()
    stopped_specs: list[dict] = []
    folder = background.directory()

    for path in sorted(folder.glob(f"keep-{LABEL_PREFIX}*.json")):
        if _read_spec(path) is None:
            path.unlink(missing_ok=True)

    for path, spec in matching_specs(media, versions=versions, port=port, token_file=token_file):
        label = spec["label"]
        plist = plist_path(label)
        record_path = Path(spec["record"])
        handled_records.add(record_path.resolve())

        # Read pid/url BEFORE bootout so clean exit unlinking record_path doesn't drop metadata.
        saved = background.read_record(record_path)
        url = _document_url(saved) if saved is not None else ""
        saved_pid = saved.get("pid") if saved is not None else None
        pid = saved_pid if isinstance(saved_pid, int) else None

        if not _bootout(label, plist):
            background.error(
                f"could not unload launchd agent {label}; try again",
                "review_stop_failed",
                json_output=json_output,
            )
            failed = True
            continue

        current_saved = background.read_record(record_path)
        if current_saved is not None:
            signaled, done = background.stop_record(record_path, current_saved)
            if done is None:
                background.error(
                    f"could not check review process {current_saved['pid']}; try again",
                    "review_check_failed", json_output=json_output,
                )
                failed = True
                continue
            if signaled and not done:
                background.error(f"review process {current_saved['pid']} did not stop; try again",
                                 "review_stop_failed", json_output=json_output)
                failed = True
                continue
        else:
            background.remove_record(record_path)

        _cleanup_agent_files(label, plist, path, record_path)
        if (
            not spec.get("versions")
            and spec.get("port") in (None, 0)
            and not (type(spec.get("bound_port")) is int and 1 <= spec["bound_port"] <= 65535)
            and saved is not None
            and isinstance(saved.get("document"), dict)
        ):
            live_port = _document_bound_port(saved["document"])
            if type(live_port) is int and 1 <= live_port <= 65535:
                spec = {**spec, "bound_port": live_port}
        stopped_specs.append(spec)
        stopped.append({"pid": pid, "url": url, "label": label})
    return stopped, failed, handled_records, stopped_specs
