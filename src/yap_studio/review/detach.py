"""Start and stop review servers that outlive their caller."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from yap_studio import background
from yap_studio.review import keep, tokens
from yap_studio.review.phone import link_label


def _url(document: dict) -> str:
    links = document.get("document") or {}
    phone = links.get("phone") or {}
    videos = links.get("videos") or []
    return phone.get("url") or links.get("list") or (videos[0]["url"] if videos else "")


def stop(media: list[str] | None, *, json_output: bool) -> int:
    """Stop matching detached reviews without touching foreground servers."""
    selected = [str(Path(item).resolve()) for item in media] if media is not None else None
    stopped, failed, handled_records, _ = keep.stop_kept(media, json_output=json_output)
    for path in background.records("review"):
        if path.resolve() in handled_records:
            continue
        document = background.read_record(path)
        if document is None:
            background.remove_record(path)
            continue
        if selected is not None and document.get("media") != selected:
            continue
        signaled, done = background.stop_record(path, document)
        if done is None:
            background.error(f"could not check review process {document['pid']}; try again",
                             "review_check_failed", json_output=json_output)
            failed = True
        elif signaled and done:
            stopped.append({"pid": document["pid"], "url": _url(document)})
        elif signaled:
            background.error(f"review process {document['pid']} did not stop; try again",
                             "review_stop_failed", json_output=json_output)
            failed = True
    if json_output:
        print(json.dumps({"stopped": stopped}, ensure_ascii=False))
    elif stopped:
        for item in stopped:
            if item.get("url"):
                print(f"Stopped the review at {item['url']}")
            else:
                print(f"Stopped the kept review ({item.get('label', 'unknown')})")
    elif not failed:
        print("No background review is running.")
    return 1 if failed else 0


def _child_env_for_token(token_file: Path | None) -> dict[str, str] | None:
    if token_file is not None:
        return {**os.environ, tokens.ENV_TOKEN_FILE: str(token_file)}
    if tokens.ENV_TOKEN_FILE in os.environ:
        cleaned = dict(os.environ)
        cleaned.pop(tokens.ENV_TOKEN_FILE, None)
        return cleaned
    return None


def _restore(
    stopped: list[dict],
    *,
    stopped_kept: Sequence[dict] = (),
    json_output: bool,
) -> None:
    for spec in stopped_kept:
        restored = keep.install(
            spec["command"],
            media=spec["media"],
            versions=bool(spec.get("versions", False)),
            covers=bool(spec.get("covers", False)),
            port=spec.get("port"),
            token_file=Path(spec["token_file"]),
            json_output=json_output,
            bound_port=spec.get("bound_port"),
        )
        if restored is not None:
            if json_output:
                print(json.dumps({"kept": {"pid": restored["pid"], "url": _url(restored)}},
                                 ensure_ascii=False), file=sys.stderr)
            else:
                print(f"kept the earlier review at {_url(restored)}", file=sys.stderr)
    for previous in stopped:
        command = previous.get("command")
        if not isinstance(command, list) or not all(isinstance(part, str) for part in command):
            background.error(f"could not restore review process {previous['pid']}: command missing",
                             "review_restore_failed", json_output=json_output)
            continue
        restore_env = _child_env_for_token(previous.get("_restore_token_file"))
        try:
            if restore_env is not None:
                child, record, log = background.spawn_record(
                    command, kind="review", env=restore_env,
                )
            else:
                child, record, log = background.spawn_record(command, kind="review")
        except OSError as exc:
            background.error(f"could not restore review process {previous['pid']}: {exc}",
                             "review_restore_failed", json_output=json_output)
            continue
        saved = background.ready(child, record, log, kind="review", label="review",
                                 json_output=json_output)
        if saved is not None:
            if json_output:
                print(json.dumps({"kept": {"pid": saved["pid"], "url": _url(saved)}},
                                 ensure_ascii=False), file=sys.stderr)
            else:
                print(f"kept the earlier review at {_url(saved)}", file=sys.stderr)


def ensure_versions(project_dir: Path) -> dict:
    """Use the detached review command to deliver the newest saved version."""
    command = f"yap-studio review --versions {shlex.quote(str(project_dir))} --phone --detach"
    try:
        result = subprocess.run(
            # Same options as the agent's review command, so its later call reuses this page.
            [sys.executable, "-m", "yap_studio", "review", "--versions", str(project_dir),
             "--phone", "--detach", "--no-open", "--json", "--refresh-tabs"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90, check=False,
        )
        if result.returncode == 0:
            return {"status": "ready", "links": json.loads(result.stdout)}
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return {"status": "failed", "message": "The review page did not start. The final is saved.",
            "command": command}


def start(
    args: argparse.Namespace,
    *,
    newest_sha: str | None = None,
    cover_shas: Sequence[str] = (),
) -> int:
    """Serialize review launches so concurrent callers cannot start duplicates."""
    import fcntl

    folder = background.directory()
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    fd = os.open(folder / "review-launch.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as lock:
        os.fchmod(lock.fileno(), 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _start(args, newest_sha=newest_sha, cover_shas=tuple(cover_shas))


def _strip_token_file_flag(command: object) -> list[str] | None:
    if not isinstance(command, list) or not all(isinstance(part, str) for part in command):
        return None
    cleaned: list[str] = []
    iterator = iter(command)
    for part in iterator:
        if part == "--token-file":
            next(iterator, None)
            continue
        cleaned.append(part)
    return cleaned


def _reusable(
    path: Path,
    saved: dict,
    command: list[str],
    newest_sha: str | None,
    cover_shas: Sequence[str] = (),
) -> bool:
    if newest_sha is None:
        return False
    saved_cmd = saved.get("command")
    if saved_cmd != command:
        # Kept LaunchAgent children append --token-file to spec["command"].
        if _strip_token_file_flag(saved_cmd) != _strip_token_file_flag(command):
            return False
    videos = saved.get("document", {}).get("videos", [])
    expected = [newest_sha, *cover_shas]
    if (not isinstance(videos, list) or len(videos) != len(expected)
            or not all(isinstance(item, dict) for item in videos)):
        return False
    if [item.get("sha256") for item in videos] != expected:
        return False
    if background.command_matches(saved.get("pid"), path) is not True:
        return False
    try:
        for item, expected_sha in zip(videos, expected, strict=True):
            url = urlsplit(item.get("local_url") or item["url"])
            api = url._replace(path=url.path.rstrip("/") + "/api/review").geturl()
            with urlopen(api, timeout=3) as response:
                payload = json.load(response)
            if payload["media"]["sha256"] != expected_sha or payload["media_changed"]:
                return False
        return True
    except (OSError, URLError, ValueError, KeyError, TypeError):
        return False


def _command_flag(command: object, flag: str) -> str | None:
    if not isinstance(command, list):
        return None
    for index, part in enumerate(command):
        if part == flag and index + 1 < len(command) and isinstance(command[index + 1], str):
            return command[index + 1]
    return None


def _carried_bound_port(
    stopped_kept_specs: Sequence[dict],
    *,
    media: list[str],
    versions: bool,
    token_file_str: str | None,
) -> int | None:
    def _valid_port(spec: dict) -> int | None:
        port = spec.get("bound_port")
        if type(port) is int and 1 <= port <= 65535:
            return port
        return None

    for spec in stopped_kept_specs:
        if (spec.get("media") == media
                and spec.get("versions") == versions
                and not spec.get("versions")):
            port = _valid_port(spec)
            if port is not None:
                return port
    if token_file_str is not None:
        for spec in stopped_kept_specs:
            if spec.get("token_file") == token_file_str and not spec.get("versions"):
                port = _valid_port(spec)
                if port is not None:
                    return port
    return None


def _matches_replacement(
    previous: dict,
    *,
    media: list[str],
    versions: bool,
    port: int | None,
    token_file_str: str | None,
) -> bool:
    if previous.get("media") == media and previous.get("versions") == versions:
        return True
    prev_cmd = previous.get("command")
    if token_file_str is not None and _command_flag(prev_cmd, "--token-file") == token_file_str:
        return True
    if port is not None and port > 0:
        if _command_flag(prev_cmd, "--port") == str(port):
            return True
        prev_url = _url(previous)
        if prev_url and urlsplit(prev_url).port == port:
            return True
    return False


def _start(
    args: argparse.Namespace, *, newest_sha: str | None, cover_shas: Sequence[str] = (),
) -> int:
    """Reuse a matching live version page or spawn one and wait for its links."""
    media = [str(Path(value).resolve()) for value in args.media]
    command = [sys.executable, "-m", "yap_studio", "review", *media]
    if args.versions:
        command.append("--versions")
    if args.port is not None:
        command.extend(("--port", str(args.port)))
    if args.reviewer is not None:
        command.extend(("--reviewer", args.reviewer))
    for host in args.allow_host:
        command.extend(("--allow-host", host))
    if args.public_base is not None:
        command.extend(("--public-base", args.public_base))
    if args.phone:
        command.append("--phone")
    if getattr(args, "covers", False):
        command.append("--covers")
    if getattr(args, "tabs", None) is not None:
        command.extend(("--tabs", str(args.tabs.resolve())))
    if getattr(args, "tab", None) is not None:
        command.extend(("--tab", args.tab))
    if getattr(args, "publish_tab", False):
        command.append("--publish-tab")
    explicit_token_file = getattr(args, "token_file", None)
    validated_token_file = (
        tokens.validate_token_path(explicit_token_file)
        if explicit_token_file is not None else None
    )
    if validated_token_file is not None:
        command.extend(("--token-file", str(validated_token_file)))
    command.extend(("--json", "--no-open"))
    covers = getattr(args, "covers", False)
    use_keep = getattr(args, "keep", False)
    refresh_tabs = getattr(args, "refresh_tabs", False)
    effective_port = args.port

    # Inspect matching records and kept specs BEFORE stopping anything so --refresh-tabs and
    # --versions reuse preserve active tabs and LaunchAgents cleanly.
    matched_kept = keep.matching_specs(
        args.media,
        versions=args.versions,
        port=effective_port,
        token_file=validated_token_file,
    )
    copied_tabs = False
    if refresh_tabs and matched_kept and not use_keep:
        for _spec_path, spec in matched_kept:
            if spec.get("media") == media and spec.get("versions") == args.versions:
                use_keep = True
                covers = covers or bool(spec.get("covers", False))
                if effective_port is None and type(spec.get("port")) is int:
                    effective_port = spec["port"]
                    command[-2:-2] = ["--port", str(effective_port)]
                if validated_token_file is None and isinstance(spec.get("token_file"), str):
                    validated_token_file = Path(spec["token_file"])
                saved_command = iter(spec.get("command", []))
                flags: list[str] = []
                for part in saved_command:
                    if part in {"--covers", "--publish-tab"}:
                        flags.append(part)
                    elif part in {"--tabs", "--tab"}:
                        flags.extend((part, next(saved_command)))
                command[-2:-2] = flags
                copied_tabs = True
                break

    auto_token_file: Path | None = None
    if validated_token_file is None and not args.versions and (
        use_keep or (effective_port is not None and effective_port > 0)
    ):
        auto_token_file = tokens.auto_token_path(
            port=effective_port, media=media, versions=args.versions, covers=covers,
        )

    # Check existing records first for --versions reuse and --refresh-tabs flag inheritance.
    for path in background.records("review"):
        previous = background.read_record(path)
        if previous is None:
            continue
        if previous.get("media") == media and previous.get("versions") == args.versions:
            if refresh_tabs and not copied_tabs:
                saved_command = iter(previous.get("command", []))
                flags = []
                for part in saved_command:
                    if part in {"--covers", "--publish-tab"}:
                        flags.append(part)
                    elif part in {"--tabs", "--tab"}:
                        flags.extend((part, next(saved_command)))
                command[-2:-2] = flags
                copied_tabs = True
            if (args.versions and (not use_keep or refresh_tabs)
                    and _reusable(path, previous, command, newest_sha, cover_shas)):
                return _show(previous, args)

    _kept_stopped, kept_failed, handled_records, stopped_kept_specs = keep.stop_kept(
        args.media,
        versions=args.versions,
        port=effective_port,
        token_file=validated_token_file,
        json_output=args.json,
    )
    if kept_failed:
        _restore([], stopped_kept=stopped_kept_specs, json_output=args.json)
        return 2

    token_file_str = str(validated_token_file) if validated_token_file is not None else None
    stopped: list[dict] = []
    for path in background.records("review"):
        if path.resolve() in handled_records:
            continue
        previous = background.read_record(path)
        if previous is None:
            background.remove_record(path)
        elif _matches_replacement(
            previous,
            media=media,
            versions=args.versions,
            port=effective_port,
            token_file_str=token_file_str,
        ):
            same_media_and_mode = (
                previous.get("media") == media and previous.get("versions") == args.versions
            )
            if (same_media_and_mode and auto_token_file is not None and not auto_token_file.exists()
                    and isinstance(previous.get("document"), dict)):
                prev_list, prev_videos = tokens.extract_document_tokens(previous["document"])
                if prev_list is not None or prev_videos:
                    tokens.save_tokens(
                        auto_token_file, list_token=prev_list, video_tokens=prev_videos,
                    )
            signaled, done = background.stop_record(path, previous)
            if done is None:
                background.error(f"could not check review process {previous['pid']}; try again",
                                 "review_check_failed", json_output=args.json)
                _restore(stopped, stopped_kept=stopped_kept_specs, json_output=args.json)
                return 2
            if signaled and not done:
                background.error(f"review process {previous['pid']} did not stop; try again",
                                 "review_stop_failed", json_output=args.json)
                _restore(stopped, stopped_kept=stopped_kept_specs, json_output=args.json)
                return 2
            if signaled:
                prev_port_str = _command_flag(previous.get("command"), "--port")
                prev_port = (
                    int(prev_port_str) if prev_port_str and prev_port_str.isdigit() else None
                )
                prev_restore_tok: Path | None = None
                if (
                    _command_flag(previous.get("command"), "--token-file") is None
                    and not previous.get("versions")
                    and prev_port is not None
                    and prev_port > 0
                    and isinstance(previous.get("media"), list)
                ):
                    prev_covers = "--covers" in (previous.get("command") or [])
                    candidate = tokens.auto_token_path(
                        port=prev_port,
                        media=previous["media"],
                        versions=False,
                        covers=prev_covers,
                    )
                    if candidate.exists():
                        prev_restore_tok = candidate
                stopped.append({**previous, "_restore_token_file": prev_restore_tok})

    if use_keep:
        effective_token_file = (
            validated_token_file
            if validated_token_file is not None
            else (
                auto_token_file
                if auto_token_file is not None
                else tokens.auto_token_path(
                    port=effective_port, media=media, versions=args.versions, covers=covers,
                )
            )
        )
        carried_bound_port: int | None = None
        if effective_port in (None, 0) and not args.versions:
            carried_bound_port = _carried_bound_port(
                stopped_kept_specs,
                media=media,
                versions=args.versions,
                token_file_str=token_file_str,
            )
        saved = keep.install(
            command,
            media=media,
            versions=args.versions,
            covers=covers,
            port=effective_port,
            token_file=effective_token_file,
            json_output=args.json,
            bound_port=carried_bound_port,
        )
        if saved is None:
            _restore(stopped, stopped_kept=stopped_kept_specs, json_output=args.json)
            return 2
        return _show(saved, args)

    spawn_env = _child_env_for_token(auto_token_file)
    try:
        if spawn_env is not None:
            child, record, log = background.spawn_record(command, kind="review", env=spawn_env)
        else:
            child, record, log = background.spawn_record(command, kind="review")
    except OSError as exc:
        background.error(f"could not start review: {exc}", "review_start_failed",
                         json_output=args.json)
        _restore(stopped, stopped_kept=stopped_kept_specs, json_output=args.json)
        return 2
    saved = background.ready(child, record, log, kind="review", label="review",
                             json_output=args.json)
    if saved is None:
        _restore(stopped, stopped_kept=stopped_kept_specs, json_output=args.json)
        return 2
    document = saved["document"]
    for line in background.log_lines(log):
        try:
            printed_document = json.loads(line)
        except ValueError:
            printed_document = None
        if line and printed_document != document:
            background.relay_child_line(line, json_output=args.json)
    return _show(saved, args)


def _show(saved: dict, args: argparse.Namespace) -> int:
    document = saved["document"]
    keep_info = saved.get("keep")
    if args.json:
        detached_meta: dict[str, object] = {
            "pid": saved["pid"], "stop": "yap-studio review --stop",
        }
        if isinstance(keep_info, dict):
            detached_meta.update({
                "kept": True,
                "label": keep_info["label"],
                "plist": keep_info["plist"],
                "token_file": keep_info["token_file"],
            })
        print(json.dumps({**document, "detached": detached_meta}, ensure_ascii=False))
    else:
        phone = document.get("phone")
        url = _url(saved)
        if phone:
            print(f"Open on your phone: {link_label(phone['via'])}: {url}")
        elif document["list"] is None:
            print(f"Reviewing {document['videos'][0]['name']} at {url}")
        else:
            print(f"Review list at {url}")
            for item in document["videos"]:
                print(f"{item['name']}  {item['url']}")
        if isinstance(keep_info, dict):
            print("Kept running across reboots via launchd. Stop it with: yap-studio review --stop")
        else:
            print("Running in the background. Stop it with: yap-studio review --stop")
    if not args.no_open:
        webbrowser.open(_url(saved))
    return 0


def posix_supported() -> bool:
    return background.posix_supported()


def write_record(path: Path, media: list[str], versions: bool, document: dict) -> None:
    """Publish the ready link atomically for the waiting parent."""
    background.write_record(path, document, media=media, versions=versions)
