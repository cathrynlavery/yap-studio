"""Record and query which cataloged source media saved project versions used."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import stat
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.media.catalog import add_paths, catalog_path, load_catalog, update_catalog
from yap_studio.receipt import sha256_file
from yap_studio.review.media import stat_identity

if TYPE_CHECKING:
    from yap_studio.feedback.versions import LayerWindow, VersionManifest

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_DATE_FIND = re.compile(r"([0-9]{4})[-:]([0-9]{2})[-:]([0-9]{2})")
_VERSION_DIR = re.compile(r"v[1-9][0-9]*\Z")
_BROLL_KINDS = frozenset({"insert", "overlay", "background"})
_MEDIA_TYPES = frozenset({"clip", "photo", "screenshot", "screen_recording"})
_USED_SCHEMA = "yap-studio/media-used@1"
_UNUSED_SCHEMA = "yap-studio/media-unused@1"
_WHERE_SCHEMA = "yap-studio/media-where@1"
_BACKFILL_SCHEMA = "yap-studio/media-backfill@1"


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _nonneg_number(value: object) -> float | None:
    if type(value) in {int, float} and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def _positive_number(value: object) -> float | None:
    if type(value) in {int, float} and math.isfinite(value) and value > 0:
        return float(value)
    return None


def _merge_ranges(ranges: list[tuple[float, float | None]]) -> list[list[float | None]]:
    if not ranges:
        return []
    rounded = [
        (round(float(start), 3) + 0.0, None if end is None else round(float(end), 3) + 0.0)
        for start, end in ranges
    ]
    rounded.sort(key=lambda span: (span[0], float("inf") if span[1] is None else span[1]))
    merged: list[list[float | None]] = [[rounded[0][0], rounded[0][1]]]
    for start, end in rounded[1:]:
        current = merged[-1]
        if current[1] is None:
            continue
        if start <= current[1]:
            current[1] = None if end is None else max(current[1], end)
        else:
            merged.append([start, end])
    return merged


def _take_candidates(root: Path) -> dict[str, list[Path]]:
    candidates: dict[str, list[Path]] = {}
    try:
        ingest = json.loads((root / "ingest" / "ingest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        ingest = None
    if isinstance(ingest, dict) and isinstance(ingest.get("takes"), list):
        for item in ingest["takes"]:
            if not isinstance(item, dict):
                continue
            take_id = item.get("id")
            copy_path = item.get("copy")
            if isinstance(take_id, str) and isinstance(copy_path, str) and copy_path:
                candidates.setdefault(take_id, []).append(root / copy_path)
    try:
        from yap_studio.project import load_project

        project = load_project(root / "project.json")
    except (YapError, OSError, UnicodeError, ValueError):
        project = None
    if project is not None:
        for take in project.takes:
            candidates.setdefault(take.id, []).append(root / take.path)
    return candidates


def _broll_range(media: dict, window: LayerWindow) -> tuple[float, float | None] | None:
    in_s = _nonneg_number(media.get("in_s", 0))
    if in_s is None:
        return None
    speed = media.get("speed", 1)
    if speed == "fit":
        return (in_s, None)
    factor = _positive_number(speed)
    if factor is None:
        return None
    duration = window.end - window.start
    if not math.isfinite(duration) or duration < 0:
        return None
    end = in_s + duration * factor
    return (in_s, end) if math.isfinite(end) else None


def _collect_sources(
    root: Path, manifest: VersionManifest,
) -> tuple[dict[tuple[str, str], list[tuple[float, float | None]]], dict[str, list[Path]]]:
    from yap_studio.feedback.versions import version_layers, version_pieces

    sources: dict[tuple[str, str], list[tuple[float, float | None]]] = {}
    candidates: dict[str, list[Path]] = {}

    pieces_doc = version_pieces(manifest)
    inputs = pieces_doc.get("inputs") or {}
    take_paths: dict[str, list[Path]] | None = None
    for piece in pieces_doc.get("pieces", []):
        take_id = piece["take"]
        sha = inputs.get(f"take:{take_id}")
        if not _is_digest(sha):
            continue
        if take_paths is None:
            take_paths = _take_candidates(root)
        start = float(Fraction(piece["src_t0"]))
        end = float(Fraction(piece["src_t1"]))
        sources.setdefault((sha, "take"), []).append((start, end))
        if take_id in take_paths:
            candidates.setdefault(sha, []).extend(take_paths[take_id])

    if manifest.media["source"] == "cut/cut.mp4":
        return sources, candidates

    timeline = manifest.snapshots.get("timeline")
    lanes = timeline.get("lanes") if isinstance(timeline, dict) else None
    if isinstance(lanes, dict):
        layers = version_layers(manifest)
        windows = {window.id: window for window in layers} if layers else {}
        for entry in lanes.values():
            if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
                continue
            try:
                lane_data = json.loads((manifest.path / entry["file"]).read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError):
                continue
            if not isinstance(lane_data, dict) or not isinstance(lane_data.get("elements"), list):
                continue
            for element in lane_data["elements"]:
                if not isinstance(element, dict):
                    continue
                kind = element.get("kind")
                if kind not in _BROLL_KINDS:
                    continue
                media = element.get("media")
                if not isinstance(media, dict):
                    continue
                sha = media.get("sha256")
                if not _is_digest(sha):
                    continue
                ranges = sources.setdefault((sha, kind), [])
                media_path = media.get("path")
                if isinstance(media_path, str) and media_path:
                    candidates.setdefault(sha, []).append(root / media_path)
                element_id = element.get("id")
                window = windows.get(element_id) if isinstance(element_id, str) else None
                if window is not None:
                    span = _broll_range(media, window)
                    if span is not None:
                        ranges.append(span)

    return sources, candidates


def _first_file(paths: list[Path]) -> Path | None:
    for candidate in paths:
        try:
            if candidate.is_file():
                return candidate
        except (OSError, ValueError):
            continue
    return None


def _record_version(project_dir: Path, manifest: VersionManifest) -> dict:
    root = Path(project_dir).resolve()
    sources, candidates = _collect_sources(root, manifest)
    if not sources:
        return {
            "version": manifest.id,
            "project": manifest.project,
            "recorded": [],
            "missing": [],
        }

    document = load_catalog()
    existing_hashes = {item["sha256"] for item in document["items"]}
    source_shas = sorted({sha for sha, _ in sources})
    to_add: list[Path] = []
    seen_paths: set[Path] = set()
    for sha in source_shas:
        if sha in existing_hashes:
            continue
        found = _first_file(candidates.get(sha, []))
        if found is None:
            continue
        resolved = found.resolve()
        if resolved not in seen_paths:
            seen_paths.add(resolved)
            to_add.append(found)
    if to_add:
        add_paths(to_add)

    if not to_add and not catalog_path().exists():
        return {
            "version": manifest.id,
            "project": manifest.project,
            "recorded": [],
            "missing": source_shas,
        }

    version_sha256 = manifest.media["sha256"]
    project_dir_str = str(root)

    def mutate(doc: dict) -> tuple[list[dict[str, str]], list[str]]:
        for item in doc["items"]:
            if "used" in item:
                item["used"] = [
                    entry for entry in item["used"]
                    if (entry["project_dir"], entry["version"]) != (project_dir_str, manifest.id)
                ]
        by_hash = {item["sha256"]: item for item in doc["items"]}
        recorded: list[dict[str, str]] = []
        missing: set[str] = set()
        for (sha, role), raw_ranges in sources.items():
            item = by_hash.get(sha)
            if item is None:
                missing.add(sha)
                continue
            ranges = [] if item["kind"] == "image" else _merge_ranges(raw_ranges)
            item.setdefault("used", []).append({
                "project": manifest.project,
                "project_dir": project_dir_str,
                "version": manifest.id,
                "version_sha256": version_sha256,
                "saved_at": manifest.created_at,
                "as": role,
                "ranges": ranges,
            })
            recorded.append({"id": item["id"], "as": role})
        for item in doc["items"]:
            if "used" not in item:
                continue
            if not item["used"]:
                del item["used"]
            else:
                item["used"].sort(
                    key=lambda entry: (
                        entry["saved_at"], entry["project_dir"], entry["version"], entry["as"],
                    )
                )
        recorded.sort(key=lambda row: (int(row["id"][1:]), row["as"]))
        return recorded, sorted(missing)

    recorded, missing = update_catalog(mutate)
    return {
        "version": manifest.id,
        "project": manifest.project,
        "recorded": recorded,
        "missing": missing,
    }


def record_version_usage(project_dir: Path, manifest: VersionManifest) -> dict | None:
    """Record a saved version's sources in the media catalog; never raises."""
    try:
        result = _record_version(project_dir, manifest)
    except Exception as exc:
        logging.getLogger("yap_studio").warning(
            "footage library not updated for %s %s: %s", manifest.project, manifest.id, exc,
        )
        return None
    missing = result["missing"]
    if missing:
        logging.getLogger("yap_studio").warning(
            "footage library: %d source(s) for %s %s could not be recorded "
            "(file not found or not readable as media)",
            len(missing), manifest.project, manifest.id,
        )
    return result


def _parse_date(value: str | None, param: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or _ISO_DATE.fullmatch(value) is None:
        raise ValidationError(param, "use a date like 2026-12-11")
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValidationError(param, "use a date like 2026-12-11") from exc
    return value


def _latest_path(item: dict) -> str | None:
    locations = item.get("locations") or []
    if not locations:
        return None
    latest = max(enumerate(locations), key=lambda pair: (pair[1]["seen_at"], pair[0]))[1]
    return latest["path"]


def _extract_date(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    for match in _DATE_FIND.finditer(value):
        candidate = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
        except ValueError:
            continue
        return candidate
    return None


def _item_date(item: dict) -> str:
    camera = item.get("camera")
    if isinstance(camera, dict):
        for key in ("captured_at", "container_time"):
            found = _extract_date(camera.get(key))
            if found is not None:
                return found
    found = _extract_date(item.get("added_at"))
    if found is not None:
        return found
    return str(item.get("added_at", ""))[:10]


def _newest_uses(uses: list[dict]) -> list[dict]:
    ordered = [copy.deepcopy(entry) for entry in uses]
    ordered.sort(key=lambda entry: (entry["project_dir"], entry["as"]))
    ordered.sort(
        key=lambda entry: (entry["saved_at"], int(entry["version"][1:])),
        reverse=True,
    )
    return ordered


def media_used(since: str | None = None) -> dict:
    """List cataloged media used in saved project versions.

    Args:
        since: Only count uses in versions saved on or after this date (YYYY-MM-DD).
    """
    since_date = _parse_date(since, "since")
    rows: list[dict] = []
    for item in load_catalog()["items"]:
        used = item.get("used") or []
        if since_date is not None:
            used = [entry for entry in used if entry["saved_at"][:10] >= since_date]
        if not used:
            continue
        rows.append({
            "id": item["id"],
            "media_type": item["media_type"],
            "kind": item["kind"],
            "path": _latest_path(item),
            "uses": _newest_uses(used),
        })
    rows.sort(key=lambda row: int(row["id"][1:]))
    rows.sort(key=lambda row: row["uses"][0]["saved_at"], reverse=True)
    return {"schema": _USED_SCHEMA, "items": rows}


def media_unused(
    folder: str | None = None,
    since: str | None = None,
    until: str | None = None,
    media_type: Literal["clip", "photo", "screenshot", "screen_recording"] | None = None,
) -> dict:
    """List cataloged media not yet used in any saved project version.

    Args:
        folder: Only media with a location inside this folder (an exported album is a folder).
        since: Only media shot (or, when unknown, added) on or after this date (YYYY-MM-DD).
        until: Only media shot (or, when unknown, added) on or before this date (YYYY-MM-DD).
        media_type: Only this media type.
    """
    since_date = _parse_date(since, "since")
    until_date = _parse_date(until, "until")
    if media_type is not None and media_type not in _MEDIA_TYPES:
        raise ValidationError("media_type", "choose clip, photo, screenshot, or screen_recording")
    folder_root: Path | None = None
    if folder is not None:
        if not isinstance(folder, str) or not folder.strip():
            raise ValidationError("folder", "folder path must not be empty")
        folder_root = Path(folder).expanduser().resolve()

    rows: list[dict] = []
    for item in load_catalog()["items"]:
        if item.get("used"):
            continue
        if media_type is not None and item["media_type"] != media_type:
            continue
        if folder_root is not None and not any(
            Path(location["path"]).is_relative_to(folder_root)
            for location in item["locations"]
        ):
            continue
        item_date = _item_date(item)
        if since_date is not None and item_date[:10] < since_date:
            continue
        if until_date is not None and item_date[:10] > until_date:
            continue
        rows.append({
            "id": item["id"],
            "media_type": item["media_type"],
            "kind": item["kind"],
            "duration_s": item["duration_s"],
            "date": item_date,
            "path": _latest_path(item),
        })
    rows.sort(key=lambda row: int(row["id"][1:]))
    return {"schema": _UNUSED_SCHEMA, "items": rows}


def media_where(file: str) -> dict:
    """Find a local media file in the catalog and list where it has been used.

    Args:
        file: Path to a clip or still on this computer.
    """
    target = Path(file).expanduser()
    try:
        resolved = target.resolve(strict=True)
        file_stat = resolved.stat()
    except FileNotFoundError as exc:
        raise InputError(file, "file not found") from exc
    except OSError as exc:
        raise InputError(file, f"cannot read file: {exc}") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise InputError(file, "file not found")

    document = load_catalog()
    resolved_str = str(resolved)
    entry = document["index"].get(resolved_str)
    identity = stat_identity(file_stat)
    if (
        os.name == "posix"
        and entry is not None
        and identity == (
            entry["dev"], entry["ino"], entry["size"], entry["mtime_ns"], entry["ctime_ns"],
        )
    ):
        digest = entry["sha256"]
    else:
        try:
            digest = sha256_file(resolved)
        except OSError as exc:
            raise InputError(file, f"cannot read file: {exc}") from exc

    item = next((row for row in document["items"] if row["sha256"] == digest), None)
    uses = _newest_uses(item.get("used") or []) if item is not None else []
    return {
        "schema": _WHERE_SCHEMA,
        "file": resolved_str,
        "sha256": digest,
        "id": item["id"] if item is not None else None,
        "catalogued": item is not None,
        "uses": uses,
    }


def _discover_projects() -> list[Path]:
    from yap_studio.review.store import ReviewStore, data_dir

    try:
        index = ReviewStore(data_dir())._index()
    except (YapError, OSError):
        return []
    discovered: set[Path] = set()
    for raw_path in index:
        media_path = Path(raw_path)
        if not media_path.name.startswith("media.") or len(media_path.name) <= len("media."):
            continue
        version_dir = media_path.parent
        versions_dir = version_dir.parent
        if (
            _VERSION_DIR.fullmatch(version_dir.name) is None
            or versions_dir.name != "versions"
        ):
            continue
        project_root = versions_dir.parent
        if project_root == versions_dir:
            continue
        try:
            if not (project_root / "project.json").is_file():
                continue
            discovered.add(project_root.resolve())
        except OSError:
            continue
    return sorted(discovered, key=str)


def _resolve_projects(projects: list[str] | None) -> list[Path]:
    if projects is None:
        return _discover_projects()
    roots: list[Path] = []
    seen: set[Path] = set()
    for raw in projects:
        candidate = Path(raw).expanduser()
        try:
            has_project = (candidate / "project.json").is_file()
        except OSError:
            has_project = False
        if not has_project:
            raise InputError(raw, "not a project folder")
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)
    return roots


def media_backfill(projects: list[str] | None = None) -> dict:
    """Scan saved project versions and record their source media in the catalog.

    Args:
        projects: Project folders to scan; omit to scan every project the review page knows.
    """
    from yap_studio.feedback.versions import load_versions

    roots = _resolve_projects(projects)
    versions_scanned = 0
    recorded_versions = 0
    missing_shas: set[str] = set()
    errors: list[dict[str, str | None]] = []

    for root in roots:
        try:
            manifests = load_versions(root)
        except (YapError, OSError, ValueError) as exc:
            errors.append({"project": str(root), "version": None, "error": str(exc)})
            continue
        for manifest in manifests:
            versions_scanned += 1
            try:
                result = _record_version(root, manifest)
            except (YapError, OSError, ValueError) as exc:
                errors.append({"project": str(root), "version": manifest.id, "error": str(exc)})
                continue
            if result["recorded"]:
                recorded_versions += 1
            missing_shas.update(result["missing"])

    return {
        "schema": _BACKFILL_SCHEMA,
        "projects": [str(root) for root in roots],
        "versions": versions_scanned,
        "recorded": recorded_versions,
        "missing": sorted(missing_shas),
        "errors": errors,
    }
