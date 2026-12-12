"""Record which cataloged source media a saved project version used."""

from __future__ import annotations

import json
import logging
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from yap_studio.errors import YapError
from yap_studio.media.catalog import add_paths, catalog_path, load_catalog, update_catalog

if TYPE_CHECKING:
    from yap_studio.feedback.versions import LayerWindow, VersionManifest

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_BROLL_KINDS = frozenset({"insert", "overlay", "background"})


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
                    if entry["version_sha256"] != version_sha256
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
        return _record_version(project_dir, manifest)
    except Exception as exc:
        logging.getLogger("yap_studio").warning(
            "footage library not updated for %s %s: %s", manifest.project, manifest.id, exc,
        )
        return None
