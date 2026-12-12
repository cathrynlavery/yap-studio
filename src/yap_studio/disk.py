"""Report project and shared-cache disk usage and remove rebuildable outputs."""

from __future__ import annotations

import os
import shlex
import stat
from pathlib import Path
from typing import Any

from yap_studio import background, cache, paths, receipt
from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.project.lock import pid_alive, project_lock
from yap_studio.project.model import load_project
from yap_studio.project.receipts import IdentityCache, read_receipt, receipt_output_paths
from yap_studio.project.status import STAGES
from yap_studio.review.store import data_dir
from yap_studio.stages import run_detach

_SCHEMA = "yap-studio/disk@1"
_REBUILDABLE_STAGES = ("cut", "music", "captions", "graphics")
_SCRATCH_DIRS: tuple[tuple[str, ...], ...] = (("pilot",), ("stills",), (".yap", "work"))


def _protected_digests() -> set[str]:
    """Collect media SHA-256 digests referenced by saved reviews or decisions."""
    base = data_dir()
    digests: set[str] = set()
    for folder_name in ("reviews", "decisions"):
        folder = base / folder_name
        if not folder.is_dir():
            continue
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.name.endswith(".json") and entry.is_file():
                        digests.add(entry.name[:-5])
        except OSError:
            continue
    return digests


def _dir_bytes(path: Path) -> int:
    """Measure regular non-symlink files under a directory using lstat sizes."""
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
        base = Path(dirpath)
        for name in filenames:
            try:
                st = os.lstat(base / name)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
    return total


def _measure_caches() -> list[dict[str, Any]]:
    """Measure children of the shared cache root without creating it."""
    root = cache.cache_root()
    if not root.is_dir():
        return []
    try:
        entries = sorted(os.scandir(root), key=lambda item: item.name)
    except OSError:
        return []
    result: list[dict[str, Any]] = []
    for entry in entries:
        entry_path = Path(entry.path)
        try:
            st = os.lstat(entry_path)
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode):
            size = 0
            display_path = str(entry_path)
        elif stat.S_ISREG(st.st_mode):
            size = st.st_size
            display_path = str(entry_path.resolve())
        elif stat.S_ISDIR(st.st_mode):
            size = _dir_bytes(entry_path)
            display_path = str(entry_path.resolve())
        else:
            continue
        result.append({"name": entry.name, "path": display_path, "bytes": size})
    return result


def _check_busy(root: Path) -> None:
    """Refuse cleaning while any stage or background run is live."""
    for spec in STAGES:
        progress = background.read_record(root / spec.folder / "progress.json")
        if progress and pid_alive(progress.get("pid")):
            raise YapError(
                f"{spec.name} is running (pid {progress['pid']}); "
                "wait for it to finish before cleaning.",
                error_type="project_conflict",
                code="project_busy",
                suggested_action=f"Wait for {spec.name} to finish or stop it, then retry.",
            )
    state = background.read_record(run_detach.state_path(root))
    if run_detach.live(state, allow_unchecked=True):
        raise run_detach.running_error(root, state)


def _safe_regular_size(root: Path, target: Path) -> int | None:
    """Return lstat size if target is a regular non-symlink file strictly inside root."""
    try:
        rel = target.relative_to(root)
    except ValueError:
        return None
    current = root
    for part in rel.parts[:-1]:
        current = current / part
        try:
            if stat.S_ISLNK(os.lstat(current).st_mode):
                return None
        except OSError:
            return None
    try:
        st = os.lstat(target)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    if not target.resolve().is_relative_to(root):
        return None
    return st.st_size


def _prune_empty_dirs(root: Path, relative: tuple[str, ...]) -> None:
    """Remove directories left empty under one scratch subtree."""
    current = root
    for part in relative:
        current = current / part
        try:
            st = os.lstat(current)
        except OSError:
            return
        if not stat.S_ISDIR(st.st_mode):
            return
    for dirpath, _dirnames, _filenames in os.walk(current, topdown=False, followlinks=False):
        folder = Path(dirpath)
        try:
            if not any(folder.iterdir()):
                folder.rmdir()
        except OSError:
            continue


def _resolve_project_dir(raw: str | os.PathLike[str]) -> Path:
    root = Path(raw).expanduser().resolve()
    if not root.is_dir() or not (root / "project.json").is_file():
        raise InputError(str(raw), "no project.json here; run yap-studio init first")
    return root


def _scan_project(root: Path, protected_digests: set[str]) -> dict[str, Any]:
    """Classify regular files in a project by kind and apply review protection."""
    project = load_project(root / "project.json")
    take_paths = {(root / take.path).resolve() for take in project.takes}

    final_receipt = read_receipt(root / "final")
    final_outputs = (
        set(receipt_output_paths(root, final_receipt)) if final_receipt is not None else set()
    )

    path_to_stage: dict[Path, str] = {}
    for folder in _REBUILDABLE_STAGES:
        rec = read_receipt(root / folder)
        if rec is None:
            continue
        for target in receipt_output_paths(root, rec):
            path_to_stage.setdefault(target, folder)

    by_kind = {"decisions": 0, "rebuildable": 0, "versions": 0, "takes": 0}
    candidates: list[tuple[Path, str, int, str | None]] = []

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        base = Path(dirpath)
        for name in filenames:
            full = base / name
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            size = st.st_size
            rel_path = full.relative_to(root)
            rel = rel_path.as_posix()
            parts = rel_path.parts
            if (
                full in take_paths
                or parts[:2] == ("ingest", "takes")
                or parts[:2] == (".yap", "voiceover")
            ):
                by_kind["takes"] += size
            elif parts[0] == "versions" or full in final_outputs:
                by_kind["versions"] += size
            elif full in path_to_stage:
                candidates.append((full, rel, size, path_to_stage[full]))
            elif parts[0] in {"pilot", "stills"} or parts[:2] == (".yap", "work"):
                candidates.append((full, rel, size, None))
            else:
                by_kind["decisions"] += size

    direct_reasons: dict[str, str] = {}
    stage_reasons: dict[str, str] = {}
    if protected_digests and candidates:
        identity = IdentityCache(root)
        for full, rel, _size, stage in candidates:
            digest = identity.known_sha256(full)
            if digest is None:
                digest = receipt.sha256_file(full)
            if digest in protected_digests:
                reason = f"a review points at {rel}"
                direct_reasons[rel] = reason
                if stage is not None and stage not in stage_reasons:
                    stage_reasons[stage] = reason

    rebuildable: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    for _full, rel, size, stage in sorted(candidates, key=lambda item: item[1]):
        reason = direct_reasons.get(rel) or (
            stage_reasons.get(stage) if stage is not None else None
        )
        if reason is not None:
            by_kind["versions"] += size
            kept.append({"path": rel, "bytes": size, "reason": reason})
        else:
            by_kind["rebuildable"] += size
            rebuildable.append({"path": rel, "bytes": size})

    by_kind["total"] = sum(by_kind.values())
    return {
        "dir": str(root),
        "name": project.name,
        "bytes": by_kind,
        "rebuildable": rebuildable,
        "kept": kept,
        "removed_bytes": 0,
    }


def _clean_project(root: Path, report: dict[str, Any]) -> int:
    """Remove rebuildable files for one project under its lock."""
    removed_bytes = 0
    with paths.operation(), project_lock(root):
        _check_busy(root)
        for item in report["rebuildable"]:
            target = root / item["path"]
            size = _safe_regular_size(root, target)
            if size is None:
                continue
            target.unlink()
            removed_bytes += size
        for scratch in _SCRATCH_DIRS:
            _prune_empty_dirs(root, scratch)
    report["removed_bytes"] = removed_bytes
    report["bytes"]["rebuildable"] = max(0, report["bytes"]["rebuildable"] - removed_bytes)
    report["bytes"]["total"] = (
        report["bytes"]["decisions"]
        + report["bytes"]["rebuildable"]
        + report["bytes"]["versions"]
        + report["bytes"]["takes"]
    )
    return removed_bytes


def disk(
    projects: list[str] | None = None,
    clean: bool = False,
    yes: bool = False,
) -> dict:
    """Report disk usage for projects and shared caches, or clean rebuildable outputs.

    Args:
        projects: Project folders to inspect or clean; omit to report shared caches only.
        clean: Plan removal of rebuildable outputs; dry run unless yes is also true.
        yes: Confirm removal of rebuildable outputs when clean is true.
    """
    if yes and not clean:
        raise ValidationError("yes", "needs clean")

    mode = "cleaned" if (clean and yes) else "dry_run" if clean else "report"

    roots: list[Path] = []
    seen: set[Path] = set()
    for raw in projects or ():
        root = _resolve_project_dir(raw)
        if root not in seen:
            seen.add(root)
            roots.append(root)

    if mode == "cleaned":
        for root in roots:
            _check_busy(root)

    protected_digests = _protected_digests() if roots else set()
    project_reports = [_scan_project(root, protected_digests) for root in roots]

    if mode == "cleaned":
        freed_bytes = sum(
            _clean_project(root, report)
            for root, report in zip(roots, project_reports, strict=True)
        )
    elif mode == "dry_run":
        freed_bytes = sum(report["bytes"]["rebuildable"] for report in project_reports)
    else:
        freed_bytes = 0

    caches = _measure_caches()

    next_command: str | None = None
    if project_reports:
        quoted = " ".join(shlex.quote(report["dir"]) for report in project_reports)
        if mode == "report":
            if any(report["rebuildable"] for report in project_reports):
                next_command = f"yap-studio disk {quoted} --clean"
        elif mode == "dry_run":
            if freed_bytes > 0 or any(report["rebuildable"] for report in project_reports):
                next_command = f"yap-studio disk {quoted} --clean --yes"
        else:
            next_command = "; ".join(
                f"yap-studio status {shlex.quote(report['dir'])}" for report in project_reports
            )

    return {
        "schema": _SCHEMA,
        "mode": mode,
        "projects": project_reports,
        "caches": caches,
        "freed_bytes": freed_bytes,
        "next": next_command,
    }
