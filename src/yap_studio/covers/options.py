"""Automatic three-option cover generation and clip-to-PNG manifest verification."""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from yap_studio import paths, receipt
from yap_studio.covers.command import make_cover
from yap_studio.covers.layout import validate_text
from yap_studio.errors import ValidationError
from yap_studio.project.model import TextHook, parse_document
from yap_studio.style.library import _config, _save_lock, config_root
from yap_studio.taste.covers import check_covers
from yap_studio.taste.model import TasteError
from yap_studio.taste.store import load_taste

SCHEMA = "yap-studio/cover-options@1"
OPTION_COUNT = 3
MIN_FRAME_GAP = 30
_VERSION_ID = re.compile(r"v[1-9][0-9]*\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_NO_HOOK_MESSAGE = "no chosen text hook to use as the cover headline"
_FATAL_PARAMETERS = frozenset({"accent", "project", "project.json", "cut", "final receipt"})


def setting(value: bool) -> None:
    """Save the auto-covers preference without replacing other creator choices."""
    with _save_lock(), paths.operation():
        config = _config()
        config["auto_covers"] = value
        paths.atomic_write_text(config_root() / "config.json", json.dumps(config) + "\n")


def enabled() -> bool:
    """Return whether cover options should be made after each finished video."""
    return (os.environ.get("YAP_STUDIO_NO_AUTO_COVERS") != "1"
            and _config().get("auto_covers") is not False)


def _command(args: argparse.Namespace) -> int:
    setting(args.value == "on")
    print(f"Auto covers {args.value}.")
    return 0


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the auto-covers on/off preference command."""
    parser = subparsers.add_parser(
        "auto-covers", help="covers made after each finished video on/off",
    )
    parser.add_argument("value", choices=("on", "off"))
    parser.set_defaults(func=_command)


def _one_line(message: object) -> str:
    text = " ".join(str(message).split())
    return text or "cover generation failed"


def _failed(message: object) -> dict[str, Any]:
    return {"status": "failed", "paths": [], "manifest": None, "message": _one_line(message)}


def _load_headlines(root: Path) -> tuple[list[str], str | None]:
    hook_path = root / "plans/text-hook.json"
    if not hook_path.is_file():
        return [], _NO_HOOK_MESSAGE
    raw = json.loads(hook_path.read_bytes())
    hook = parse_document("text-hook", raw, filename="plans/text-hook.json")
    assert isinstance(hook, TextHook)
    if not hook.chosen or not hook.chosen.strip():
        return [], _NO_HOOK_MESSAGE
    candidates = list(dict.fromkeys([hook.chosen, *hook.ideas]))
    valid: list[str] = []
    first_error: str | None = None
    for line in candidates:
        try:
            validate_text("photo", {"headline": line}, measure=False)
        except ValidationError as exc:
            if first_error is None:
                first_error = exc.message
            continue
        valid.append(line)
    if not valid:
        return [], first_error or _NO_HOOK_MESSAGE
    return valid, None


def _video_info(root: Path, version_id: str) -> dict[str, str]:
    manifest_file = root / "versions" / version_id / "manifest.json"
    if manifest_file.is_file():
        from yap_studio.feedback.versions import load_version

        saved = load_version(root, version_id)
        return {
            "version": saved.id,
            "sha256": saved.media["sha256"],
            "path": saved.media["source"],
        }
    project_data = json.loads((root / "project.json").read_text(encoding="utf-8"))
    final_rel = f"final/{project_data['name']}.mp4"
    final_path = root / final_rel
    if not final_path.is_file():
        raise FileNotFoundError(f"{final_rel} is missing")
    return {
        "version": version_id,
        "sha256": receipt.sha256_file(final_path),
        "path": final_rel,
    }


def _option_entry(root: Path, option_name: str, report: dict, headline: str) -> dict[str, Any]:
    outputs = report.get("outputs") if isinstance(report, dict) else None
    if (isinstance(outputs, list) and outputs and isinstance(outputs[0], dict)
            and isinstance(outputs[0].get("path"), str)):
        png = Path(outputs[0]["path"]).resolve()
    else:
        png = (root / "covers" / f"{option_name}-photo.png").resolve()
    if not png.is_relative_to(root) or not png.is_file():
        raise FileNotFoundError(f"cover output missing: covers/{option_name}-photo.png")
    frame = report.get("frame")
    if type(frame) is not int:
        raise ValueError("cover receipt missing frame number")
    return {
        "path": png.relative_to(root).as_posix(),
        "sha256": receipt.sha256_file(png),
        "headline": headline,
        "frame": frame,
    }


def _ranked_candidates(report: dict) -> list[int]:
    pick = report.get("pick") if isinstance(report, dict) else None
    rows = pick.get("candidates") if isinstance(pick, dict) else None
    if not isinstance(rows, list):
        return []
    good = [
        row for row in rows
        if isinstance(row, dict)
        and type(row.get("frame")) is int
        and not row.get("motion_blur")
        and row.get("eyes_open") is not False
    ]
    def _score(row: dict[str, Any]) -> float:
        value = row.get("score")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return 0.0

    good.sort(key=lambda row: (-_score(row), row["frame"]))
    return list(dict.fromkeys(row["frame"] for row in good))


def _repeat_shot_rules() -> list[dict[str, Any]]:
    try:
        rules = load_taste().rules
    except (TasteError, OSError):
        return []
    return [
        rule for rule in rules
        if rule["scope"] == "covers"
        and rule["status"] == "approved"
        and rule["condition"] is None
        and rule["machine"] == {"kind": "cover_check", "rule": "no_repeated_shot"}
    ]


def _repeat_shot_error(
    root: Path,
    made: list[dict[str, Any]],
    entry: dict[str, Any],
    rules: list[dict[str, Any]],
) -> str | None:
    if not rules:
        return None
    new_path = root / entry["path"]
    result = check_covers([*(root / item["path"] for item in made), new_path], rules=rules)
    new_str = str(new_path)
    for finding in result.get("findings") or ():
        if new_str in [str(path) for path in (finding.get("paths") or ())]:
            return _one_line(finding.get("message") or "repeated shot")
    return None


def make_options(root: str | Path, version_id: str) -> dict[str, Any]:
    """Generate three cover options for a saved final and write their manifest."""
    try:
        if not enabled():
            return {"status": "off", "paths": [], "manifest": None, "message": None}
        if not isinstance(version_id, str) or _VERSION_ID.fullmatch(version_id) is None:
            return _failed("invalid version id")
        project_root = Path(root).expanduser().resolve()
        headlines, error = _load_headlines(project_root)
        if error is not None:
            return _failed(error)
        video_info = _video_info(project_root, version_id)

        # Option 1 uses the chosen headline (first accepted) and the generator's own frame pick.
        option1_name = f"{version_id}-option-1"
        report1: dict | None = None
        primary_headline: str | None = None
        remaining_headlines: list[str] = []
        last_error: str | None = None
        for index, line in enumerate(headlines):
            try:
                report1 = make_cover(
                    project_root, look="photo", values={"headline": line},
                    frame=None, name=option1_name,
                )
            except ValidationError as exc:
                last_error = exc.message
                if exc.parameter == "headline":
                    continue
                return _failed(exc.message)
            primary_headline = line
            remaining_headlines = headlines[index + 1:]
            break
        if report1 is None or primary_headline is None:
            return _failed(last_error or "could not render option 1")

        made = [_option_entry(project_root, option1_name, report1, primary_headline)]
        used_frames = [made[0]["frame"]]
        candidates = _ranked_candidates(report1)
        refused_frames: set[int] = set()
        repeat_rules = _repeat_shot_rules()

        for number in range(2, OPTION_COUNT + 1):
            option_name = f"{version_id}-option-{number}"
            created: dict[str, Any] | None = None
            last_error = None
            for candidate in candidates:
                if candidate in refused_frames:
                    continue
                if any(abs(candidate - used) < MIN_FRAME_GAP for used in used_frames):
                    continue
                while True:
                    use_remaining = bool(remaining_headlines)
                    headline = remaining_headlines[0] if use_remaining else primary_headline
                    try:
                        report = make_cover(
                            project_root, look="photo", values={"headline": headline},
                            frame=candidate, name=option_name,
                        )
                    except ValidationError as exc:
                        last_error = exc.message
                        if exc.parameter == "headline" and use_remaining:
                            remaining_headlines.pop(0)
                            continue
                        if exc.parameter in _FATAL_PARAMETERS:
                            return _failed(exc.message)
                        refused_frames.add(candidate)
                        break
                    entry = _option_entry(project_root, option_name, report, headline)
                    repeat_error = _repeat_shot_error(project_root, made, entry, repeat_rules)
                    if repeat_error is not None:
                        last_error = repeat_error
                        refused_frames.add(candidate)
                        break
                    if use_remaining:
                        remaining_headlines.pop(0)
                    created = entry
                    break
                if created is not None:
                    break
            if created is None:
                detail = last_error or "not enough distinct candidate frames"
                return _failed(f"only {len(made)} of {OPTION_COUNT} cover options made: {detail}")
            made.append(created)
            used_frames.append(created["frame"])

        manifest_rel = f"covers/{version_id}-options.json"
        manifest_path = project_root / manifest_rel
        manifest_data = {
            "schema": SCHEMA,
            "video": video_info,
            "options": made,
            "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with paths.operation():
            paths.validate_output_dir(manifest_path.parent)
            paths.atomic_write_text(
                manifest_path,
                json.dumps(manifest_data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            )
        return {
            "status": "made",
            "paths": [item["path"] for item in made],
            "manifest": manifest_rel,
            "message": None,
        }
    except Exception as exc:
        return _failed(exc)


def _safe_project_file(root: Path, relative: object) -> Path | None:
    if not isinstance(relative, str) or not relative or "\x00" in relative or "\\" in relative:
        return None
    rel_path = Path(relative)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        return None
    candidate = root / rel_path
    current = candidate
    while current != root and current != current.parent:
        if current.is_symlink():
            return None
        current = current.parent
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        return None
    if not resolved.is_relative_to(root) or not resolved.is_file():
        return None
    return resolved


def review_options(
    project_dir: str | Path, version_id: str | None, video_sha256: str,
) -> list[dict[str, Any]]:
    """Return verified cover options for the newest version, or [] if missing or stale."""
    from yap_studio.taste.covers import is_cover

    if (not isinstance(version_id, str) or _VERSION_ID.fullmatch(version_id) is None
            or not isinstance(video_sha256, str) or _SHA256.fullmatch(video_sha256) is None):
        return []
    try:
        root = Path(project_dir).resolve()
    except (OSError, RuntimeError):
        return []
    manifest_path = _safe_project_file(root, f"covers/{version_id}-options.json")
    if manifest_path is None:
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, RecursionError):
        return []
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return []
    video = data.get("video")
    if (not isinstance(video, dict) or video.get("version") != version_id
            or video.get("sha256") != video_sha256):
        return []
    options = data.get("options")
    if not isinstance(options, list) or len(options) != OPTION_COUNT:
        return []
    verified: list[dict[str, Any]] = []
    seen_shas = {video_sha256}
    for item in options:
        if not isinstance(item, dict):
            return []
        expected_sha = item.get("sha256")
        if not isinstance(expected_sha, str) or _SHA256.fullmatch(expected_sha) is None:
            return []
        if expected_sha in seen_shas:
            return []
        resolved = _safe_project_file(root, item.get("path"))
        if resolved is None or not is_cover(resolved):
            return []
        try:
            if receipt.sha256_file(resolved) != expected_sha:
                return []
        except OSError:
            return []
        seen_shas.add(expected_sha)
        verified.append({
            "path": resolved,
            "relative_path": item["path"],
            "sha256": expected_sha,
            "headline": item.get("headline"),
            "frame": item.get("frame"),
        })
    return verified
