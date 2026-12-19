"""Report disk usage, clean rebuildable outputs, and archive or restore projects."""

from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from yap_studio import background, cache, paths, receipt
from yap_studio.errors import InputError, OutputPathError, ValidationError, YapError
from yap_studio.project.lock import pid_alive, project_lock, timestamp, write_json_cas
from yap_studio.project.model import load_project, parse_document
from yap_studio.project.receipts import IdentityCache, read_receipt
from yap_studio.review.store import data_dir
from yap_studio.stages import run_detach

_SCHEMA = "yap-studio/disk@1"
_ARCHIVE_SCHEMA = "yap-studio/archive@1"
_ARCHIVE_RESULT_SCHEMA = "yap-studio/archive-result@1"
_RESTORE_SCHEMA = "yap-studio/restore@1"
_MAX_ARCHIVE_JSON_BYTES = 16 * 1024 * 1024
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_REBUILDABLE_STAGES = ("cut", "music", "captions", "graphics")
_PROTECTED_STAGE_FILES = frozenset({"receipt.json", "receipt.pending.json", "progress.json"})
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
    """Measure children of the cache and tools roots without creating them."""
    entries = []
    for root in dict.fromkeys((cache.cache_root(), cache.tools_root())):
        try:
            with os.scandir(root) as children:
                entries.extend(sorted(children, key=lambda item: item.name))
        except OSError:
            continue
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
    try:
        with os.scandir(root) as it:
            entries = sorted(it, key=lambda item: item.name)
    except OSError:
        entries = []
    for entry in entries:
        if not entry.is_dir(follow_symlinks=False):
            continue
        progress_path = Path(entry.path) / "progress.json"
        if progress_path.is_symlink():
            continue
        progress = background.read_record(progress_path)
        if progress and pid_alive(progress.get("pid")):
            raise YapError(
                f"{entry.name} is running (pid {progress['pid']}); "
                "wait for it to finish before cleaning.",
                error_type="project_conflict",
                code="project_busy",
                suggested_action=f"Wait for {entry.name} to finish or stop it, then retry.",
            )
    state = background.read_record(run_detach.state_path(root))
    if run_detach.live(state, allow_unchecked=True):
        raise run_detach.running_error(root, state)


def _safe_regular_stat(root: Path, target: Path) -> os.stat_result | None:
    """Return lstat result if target is a regular non-symlink file strictly inside root."""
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
    return st


def _safe_regular_size(root: Path, target: Path) -> int | None:
    """Return lstat size if target is a regular non-symlink file strictly inside root."""
    st = _safe_regular_stat(root, target)
    return None if st is None else st.st_size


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


def _receipt_outputs(
    root: Path, data: dict[str, Any] | None,
) -> list[tuple[Path, tuple[str, ...]]]:
    """Collect receipt output paths joined to root without following symlinks."""
    if data is None:
        return []
    targets: list[tuple[Path, tuple[str, ...]]] = []
    for output in data.get("outputs") or []:
        if not isinstance(output, dict):
            continue
        raw = output.get("path")
        if not isinstance(raw, str) or not raw or "\x00" in raw:
            continue
        if (
            raw.startswith(("/", "\\"))
            or "\\" in raw
            or PurePosixPath(raw).is_absolute()
            or PureWindowsPath(raw).is_absolute()
            or bool(PureWindowsPath(raw).drive)
        ):
            continue
        parts = PurePosixPath(raw).parts
        if not parts or ".." in parts:
            continue
        current = root
        valid = True
        for index, part in enumerate(parts):
            current = current / part
            try:
                st = os.lstat(current)
            except OSError:
                valid = False
                break
            if stat.S_ISLNK(st.st_mode):
                valid = False
                break
            if index < len(parts) - 1 and not stat.S_ISDIR(st.st_mode):
                valid = False
                break
        if valid and stat.S_ISREG(st.st_mode):
            targets.append((current, parts))
    return targets


def _is_rebuildable_stage_output(parts: tuple[str, ...], stage: str) -> bool:
    """Allow rebuildable receipt outputs only inside their own stage folder."""
    if len(parts) < 2 or parts[0] != stage:
        return False
    if parts[-1] in _PROTECTED_STAGE_FILES:
        return False
    return parts != ("music", "plan.json")


def _classify_project(
    root: Path, protected_digests: set[str],
) -> tuple[dict[str, Any], list[str], list[str], dict[str, int]]:
    """Classify regular files in a project and collect decision and version JSON paths."""
    project = load_project(root / "project.json")
    take_paths = {(root / take.path).resolve() for take in project.takes}

    final_receipt = read_receipt(root / "final")
    final_outputs = {
        target
        for target, parts in _receipt_outputs(root, final_receipt)
        if len(parts) >= 2 and parts[0] == "final" and parts[-1] not in _PROTECTED_STAGE_FILES
    }

    path_to_stage: dict[Path, str] = {}
    for folder in _REBUILDABLE_STAGES:
        rec = read_receipt(root / folder)
        for target, parts in _receipt_outputs(root, rec):
            if _is_rebuildable_stage_output(parts, folder):
                path_to_stage.setdefault(target, folder)

    by_kind = {"decisions": 0, "rebuildable": 0, "versions": 0, "takes": 0}
    candidates: list[tuple[Path, str, int, int, str | None]] = []
    decision_paths: list[str] = []
    version_json_paths: list[str] = []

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
                if (
                    parts[0] == "versions"
                    and name.endswith(".json")
                    and not any(part.startswith(".") for part in parts[1:])
                ):
                    version_json_paths.append(rel)
            elif full in path_to_stage:
                candidates.append((full, rel, size, st.st_mtime_ns, path_to_stage[full]))
            elif parts[0] in {"pilot", "stills"} or parts[:2] == (".yap", "work"):
                candidates.append((full, rel, size, st.st_mtime_ns, None))
            else:
                by_kind["decisions"] += size
                decision_paths.append(rel)

    for take_path in take_paths:
        if take_path.is_relative_to(root):
            continue
        try:
            st = os.lstat(take_path)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            by_kind["takes"] += st.st_size

    direct_reasons: dict[str, str] = {}
    stage_reasons: dict[str, str] = {}
    if protected_digests and candidates:
        identity = IdentityCache(root)
        for full, rel, _size, _mtime_ns, stage in candidates:
            digest = identity.known_sha256(full)
            if digest is None:
                digest = receipt.sha256_file(full)
            if digest in protected_digests:
                reason = f"a review points at {rel}"
                direct_reasons[rel] = reason
                if stage is not None and stage not in stage_reasons:
                    stage_reasons[stage] = reason

    rebuildable: list[dict[str, Any]] = []
    rebuildable_mtimes: dict[str, int] = {}
    kept: list[dict[str, Any]] = []
    for _full, rel, size, mtime_ns, stage in sorted(candidates, key=lambda item: item[1]):
        reason = direct_reasons.get(rel) or (
            stage_reasons.get(stage) if stage is not None else None
        )
        if reason is not None:
            by_kind["versions"] += size
            kept.append({"path": rel, "bytes": size, "reason": reason})
        else:
            by_kind["rebuildable"] += size
            rebuildable.append({"path": rel, "bytes": size})
            rebuildable_mtimes[rel] = mtime_ns

    by_kind["total"] = sum(by_kind.values())
    report = {
        "dir": str(root),
        "name": project.name,
        "bytes": by_kind,
        "rebuildable": rebuildable,
        "kept": kept,
        "removed_bytes": 0,
    }
    return report, decision_paths, version_json_paths, rebuildable_mtimes


def _scan_project(
    root: Path, protected_digests: set[str],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Classify regular files in a project by kind and apply review protection."""
    report, _, _, rebuildable_mtimes = _classify_project(root, protected_digests)
    return report, rebuildable_mtimes


def _clean_project(
    root: Path, report: dict[str, Any], original_mtimes: dict[str, int],
) -> int:
    """Remove rebuildable files for one project under its lock."""
    removed_bytes = 0
    removed_items: list[dict[str, Any]] = []
    extra_kept: list[dict[str, Any]] = []
    with paths.operation(), project_lock(root):
        _check_busy(root)
        rescan_report, _, _, rescan_mtimes = _classify_project(root, _protected_digests())
        rescan_rebuildable = {item["path"]: item for item in rescan_report["rebuildable"]}
        rescan_kept = {item["path"]: item for item in rescan_report["kept"]}
        for item in report["rebuildable"]:
            rel = item["path"]
            orig_size = item["bytes"]
            orig_mtime = original_mtimes.get(rel)
            fresh = rescan_rebuildable.get(rel)
            if fresh is None and rel in rescan_kept:
                extra_kept.append(rescan_kept[rel])
                continue
            target = root / rel
            st = _safe_regular_stat(root, target) if fresh is not None else None
            if (
                fresh is not None
                and st is not None
                and orig_mtime is not None
                and fresh["bytes"] == orig_size
                and rescan_mtimes.get(rel) == orig_mtime
                and st.st_size == orig_size
                and st.st_mtime_ns == orig_mtime
            ):
                try:
                    target.unlink()
                except FileNotFoundError:
                    continue
                removed_bytes += st.st_size
                removed_items.append(item)
                continue
            try:
                existing = os.lstat(target)
            except OSError:
                continue
            size = existing.st_size if stat.S_ISREG(existing.st_mode) else 0
            extra_kept.append({
                "path": rel,
                "bytes": size,
                "reason": "changed since it was listed",
            })
        for scratch in _SCRATCH_DIRS:
            _prune_empty_dirs(root, scratch)
    report["rebuildable"] = removed_items
    if extra_kept:
        report["kept"] = sorted(
            [*report["kept"], *extra_kept], key=lambda item: item["path"],
        )
    report["removed_bytes"] = removed_bytes
    bytes_after = dict(rescan_report["bytes"])
    bytes_after["rebuildable"] = max(0, bytes_after["rebuildable"] - removed_bytes)
    bytes_after["total"] = (
        bytes_after["decisions"]
        + bytes_after["rebuildable"]
        + bytes_after["versions"]
        + bytes_after["takes"]
    )
    report["bytes"] = bytes_after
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
    scans = [_scan_project(root, protected_digests) for root in roots]
    project_reports = [report for report, _ in scans]

    if mode == "cleaned":
        freed_bytes = sum(
            _clean_project(root, report, mtimes)
            for root, (report, mtimes) in zip(roots, scans, strict=True)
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


def _include_decision_in_archive(rel: str) -> bool:
    if rel == "archive.json":
        return False
    parts = PurePosixPath(rel).parts
    return (
        parts[0] != ".yap"
        or parts[:2] in {(".yap", "music"), (".yap", "voice")}
        or parts[:3] in {(".yap", "cache", "music"), (".yap", "cache", "voice")}
    )


def archive(
    project: str,
    to: str | None = None,
    with_final: bool = False,
) -> dict:
    """Pack a project's decisions and take manifest into a zip file.

    Args:
        project: Project folder to archive.
        to: Directory where the archive zip is written; defaults to the project's parent folder.
        with_final: Include the approved version's rendered final video in the archive.
    """
    root = _resolve_project_dir(project)
    if to is not None:
        dest_dir = Path(to).expanduser().resolve()
        if dest_dir.exists() and not dest_dir.is_dir():
            err = OutputPathError(f"Archive destination is not a directory: {dest_dir}")
            err.suggested_action = "Choose a directory path for --to."
            raise err
    else:
        dest_dir = root.parent

    with paths.operation(), project_lock(root):
        proj = load_project(root / "project.json")

        archive_path = dest_dir / f"{proj.name}-archive.zip"
        if archive_path.exists() or archive_path.is_symlink():
            err = OutputPathError(
                f"Archive already exists: {archive_path}", code="archive_exists",
            )
            err.suggested_action = (
                "Choose another --to directory or remove the existing archive."
            )
            raise err

        final_entry: dict[str, Any] | None = None
        final_rel: str | None = None
        if with_final:
            from yap_studio.feedback import release  # lazy: keeps the CLI parser light

            approved = release.approved_version(root)
            if approved is None:
                raise YapError(
                    "No approved version to include in the archive.",
                    error_type="project_refusal",
                    code="no_approved_final",
                    suggested_action=(
                        "Approve a version with yap-studio versions approve, "
                        "or drop --with-final."
                    ),
                )
            final_rel = f"versions/{approved.id}/{approved.media['file']}"
            if _safe_regular_size(root, root / final_rel) is None:
                raise InputError(
                    str(root / final_rel), "approved final media is missing or unsafe",
                )
            final_entry = {
                "version": approved.id,
                "path": final_rel,
                "sha256": approved.media["sha256"],
            }

        identity = IdentityCache(root, lock_held=True)
        takes_manifest: list[dict[str, Any]] = []
        warnings: list[str] = []
        for take in proj.takes:
            take_path = (root / take.path).resolve()
            if not take_path.is_file():
                raise InputError(str(take_path), f"take {take.id} is missing")
            size = take_path.stat().st_size
            digest = identity.sha256(take_path)
            takes_manifest.append({
                "id": take.id,
                "path": str(take_path),
                "bytes": size,
                "sha256": digest,
            })
            if take_path.is_relative_to(root):
                warnings.append(
                    f"take {take.id} is inside the project folder; "
                    f"keep {take_path} if you delete the project"
                )

        _, decision_paths, version_json_paths, _ = _classify_project(root, set())
        member_set = {rel for rel in decision_paths if _include_decision_in_archive(rel)}
        member_set.update(version_json_paths)
        if final_rel is not None:
            member_set.add(final_rel)
        members = sorted(member_set)

        manifest = {
            "schema": _ARCHIVE_SCHEMA,
            "project": proj.name,
            "created": timestamp(),
            "takes": takes_manifest,
            "final": final_entry,
        }
        manifest_text = (
            json.dumps(
                manifest, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False,
            )
            + "\n"
        )

        with paths.atomic_output(
            archive_path, allowed_existing_suffixes=frozenset(),
        ) as temporary:
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for rel in members:
                    zf.write(root / rel, rel)
                zf.writestr("archive.json", manifest_text)

    archive_bytes = archive_path.stat().st_size
    return {
        "schema": _ARCHIVE_RESULT_SCHEMA,
        "archive": str(archive_path),
        "bytes": archive_bytes,
        "files": len(members) + 1,
        "takes": takes_manifest,
        "final": final_entry,
        "warnings": warnings,
        "next": f"yap-studio restore {shlex.quote(str(archive_path))} DIR",
    }


def _read_archive_json(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    archive_path: Path,
    member: str,
) -> Any:
    """Read and JSON-decode a bounded metadata member from an open zip archive."""
    cap = _MAX_ARCHIVE_JSON_BYTES
    if info.file_size > cap:
        raise InputError(
            str(archive_path),
            f"{member} exceeds maximum size of {cap} bytes",
        )
    limit = min(cap, max(0, info.file_size))
    try:
        with zf.open(info, "r") as stream:
            raw = stream.read(limit + 1)
    except (OSError, zipfile.BadZipFile) as exc:
        raise InputError(str(archive_path), f"{member} is not valid JSON: {exc}") from exc
    if len(raw) > cap:
        raise InputError(
            str(archive_path),
            f"{member} exceeds maximum size of {cap} bytes",
        )
    if len(raw) > info.file_size:
        raise InputError(
            str(archive_path),
            f"{member} exceeds declared zip size of {info.file_size} bytes",
        )
    try:
        return json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise InputError(str(archive_path), f"{member} is not valid JSON: {exc}") from exc


def _read_archive_manifest(zf: zipfile.ZipFile, archive_path: Path) -> dict[str, Any]:
    """Read and validate archive.json from an open zip archive."""
    try:
        info = zf.getinfo("archive.json")
    except KeyError as exc:
        raise InputError(str(archive_path), "archive.json is missing") from exc
    mode = info.external_attr >> 16
    if info.is_dir() or stat.S_ISLNK(mode):
        raise InputError(str(archive_path), "archive.json is not a regular file")
    data = _read_archive_json(zf, info, archive_path, "archive.json")
    if not isinstance(data, dict) or data.get("schema") != _ARCHIVE_SCHEMA:
        raise InputError(
            str(archive_path), "archive.json does not have schema yap-studio/archive@1",
        )
    if not isinstance(data.get("project"), str) or not data["project"]:
        raise InputError(str(archive_path), "archive.json has an invalid project name")
    if not isinstance(data.get("created"), str) or not data["created"]:
        raise InputError(str(archive_path), "archive.json has an invalid created timestamp")
    takes = data.get("takes")
    if not isinstance(takes, list):
        raise InputError(str(archive_path), "archive.json takes must be a list")
    validated_takes: list[dict[str, Any]] = []
    for index, item in enumerate(takes):
        if not isinstance(item, dict):
            raise InputError(str(archive_path), f"archive.json takes[{index}] must be an object")
        take_id = item.get("id")
        take_path = item.get("path")
        take_bytes = item.get("bytes")
        take_sha = item.get("sha256")
        if not isinstance(take_id, str) or not take_id:
            raise InputError(str(archive_path), f"archive.json takes[{index}].id is invalid")
        if not isinstance(take_path, str) or not take_path or not Path(take_path).is_absolute():
            raise InputError(
                str(archive_path), f"archive.json takes[{index}].path must be an absolute path",
            )
        if type(take_bytes) is not int or take_bytes < 0:
            raise InputError(str(archive_path), f"archive.json takes[{index}].bytes is invalid")
        if not isinstance(take_sha, str) or _HEX64.fullmatch(take_sha) is None:
            raise InputError(str(archive_path), f"archive.json takes[{index}].sha256 is invalid")
        validated_takes.append({
            "id": take_id,
            "path": take_path,
            "bytes": take_bytes,
            "sha256": take_sha,
        })
    final = data.get("final")
    validated_final: dict[str, Any] | None = None
    if final is not None:
        if not isinstance(final, dict):
            raise InputError(str(archive_path), "archive.json final must be null or an object")
        version = final.get("version")
        rel_path = final.get("path")
        final_sha = final.get("sha256")
        if (
            not isinstance(version, str)
            or not version
            or not isinstance(rel_path, str)
            or not rel_path
            or not isinstance(final_sha, str)
            or _HEX64.fullmatch(final_sha) is None
        ):
            raise InputError(str(archive_path), "archive.json final entry is invalid")
        validated_final = {"version": version, "path": rel_path, "sha256": final_sha}
    return {
        "schema": _ARCHIVE_SCHEMA,
        "project": data["project"],
        "created": data["created"],
        "takes": validated_takes,
        "final": validated_final,
    }


def _verify_archive_takes(takes: list[dict[str, Any]]) -> None:
    """Ensure every recorded take still exists with matching size and SHA-256."""
    failures: list[str] = []
    for entry in takes:
        take_id = entry["id"]
        take_path_str = entry["path"]
        take_path = Path(take_path_str)
        if not take_path.is_file():
            failures.append(f"{take_id} ({take_path_str}): missing")
            continue
        try:
            actual_size = take_path.stat().st_size
            if actual_size != entry["bytes"] or receipt.sha256_file(take_path) != entry["sha256"]:
                failures.append(f"{take_id} ({take_path_str}): changed")
        except FileNotFoundError:
            failures.append(f"{take_id} ({take_path_str}): missing")
        except OSError:
            failures.append(f"{take_id} ({take_path_str}): changed")
    if failures:
        raise YapError(
            "Cannot restore because original takes are missing or changed: "
            + "; ".join(failures),
            error_type="input_error",
            code="takes_changed",
            suggested_action="Put the original take back at that path, then restore again.",
        )


def _validate_restore_dir(directory: str) -> Path:
    """Validate that the restore target is safe and either absent or empty."""
    raw_dest = Path(directory).expanduser()
    if raw_dest.is_symlink():
        err = OutputPathError(f"Restore directory is a symlink: {raw_dest}", code="unsafe_path")
        err.suggested_action = "Choose a real directory path that does not exist or is empty."
        raise err
    dest = raw_dest.resolve()
    paths._guard_write(dest)
    if dest.exists():
        if not dest.is_dir():
            err = OutputPathError(f"Restore target exists and is not a directory: {dest}")
            err.suggested_action = "Choose a new or empty directory."
            raise err
        if any(dest.iterdir()):
            err = OutputPathError(f"Restore directory is not empty: {dest}")
            err.suggested_action = "Choose a new or empty directory."
            raise err
    return dest


def _validate_zip_members(
    zf: zipfile.ZipFile,
    archive_path: Path,
    dest: Path,
    final_entry: dict[str, Any] | None,
) -> list[tuple[zipfile.ZipInfo, PurePosixPath]]:
    """Refuse unsafe, symlink, colliding, or escaping archive entries before writing anything."""
    extractable: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
    seen_files: set[str] = set()
    seen_dirs: set[str] = set()
    parent_dirs: set[str] = set()
    for info in zf.infolist():
        name = info.filename
        if "\x00" in name:
            raise InputError(str(archive_path), "archive entry name contains a NUL byte")
        mode = info.external_attr >> 16
        file_type = stat.S_IFMT(mode)
        if file_type == stat.S_IFLNK:
            raise InputError(str(archive_path), f"archive entry is a symlink: {name}")
        if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise InputError(str(archive_path), f"archive entry is not a regular file: {name}")
        if file_type == stat.S_IFDIR and not info.is_dir():
            raise InputError(str(archive_path), f"archive entry is a directory: {name}")
        if (
            name.startswith(("/", "\\"))
            or "\\" in name
            or PurePosixPath(name).is_absolute()
            or PureWindowsPath(name).is_absolute()
            or bool(PureWindowsPath(name).drive)
        ):
            raise InputError(str(archive_path), f"archive entry has an absolute path: {name}")
        if ".." in PurePosixPath(name).parts:
            raise InputError(str(archive_path), f"archive entry uses '..': {name}")
        norm = posixpath.normpath(name) if name else ""
        norm_path = PurePosixPath(norm)
        if not norm or norm == "." or norm_path.is_absolute() or ".." in norm_path.parts:
            raise InputError(str(archive_path), f"invalid archive entry: {name}")
        target = (dest / norm_path).resolve()
        if not target.is_relative_to(dest) or target == dest:
            raise InputError(str(archive_path), f"archive entry escapes target directory: {name}")
        if norm in seen_files or norm in seen_dirs:
            raise InputError(str(archive_path), f"duplicate archive entry: {name}")
        parents = [
            parent.as_posix()
            for parent in norm_path.parents
            if parent != PurePosixPath(".")
        ]
        if any(parent in seen_files for parent in parents):
            raise InputError(str(archive_path), f"conflicting archive entry: {name}")
        if info.is_dir():
            seen_dirs.add(norm)
            parent_dirs.update(parents)
            continue
        if norm in parent_dirs:
            raise InputError(str(archive_path), f"conflicting archive entry: {name}")
        seen_files.add(norm)
        parent_dirs.update(parents)
        if norm == "archive.json":
            continue
        extractable.append((info, norm_path))
    if "project.json" not in seen_files:
        raise InputError(str(archive_path), "archive is missing project.json")
    extracted_files = seen_files - {"archive.json"}
    if final_entry is not None and final_entry["path"] not in extracted_files:
        raise InputError(
            str(archive_path), f"archive is missing final media: {final_entry['path']}",
        )
    return extractable


def _read_archived_project(zf: zipfile.ZipFile, archive_path: Path) -> dict[str, Any]:
    """Read and validate project.json from an open zip archive before extraction."""
    try:
        info = zf.getinfo("project.json")
    except KeyError as exc:
        raise InputError(str(archive_path), "archive is missing project.json") from exc
    mode = info.external_attr >> 16
    file_type = stat.S_IFMT(mode)
    if info.is_dir() or file_type not in (0, stat.S_IFREG):
        raise InputError(str(archive_path), "project.json is not a regular file")
    project_data = _read_archive_json(zf, info, archive_path, "project.json")
    parse_document("project", project_data)
    return project_data


def _validate_manifest_takes(
    archive_path: Path,
    project_data: dict[str, Any],
    manifest_takes: list[dict[str, Any]],
) -> None:
    """Require a one-to-one match between project.json takes and archive.json takes."""
    project_ids = [take["id"] for take in project_data["takes"]]
    project_id_set = set(project_ids)
    seen: set[str] = set()
    duplicates: list[str] = []
    extras: list[str] = []
    for entry in manifest_takes:
        take_id = entry["id"]
        if take_id in seen:
            if take_id not in duplicates:
                duplicates.append(take_id)
        else:
            seen.add(take_id)
            if take_id not in project_id_set:
                extras.append(take_id)
    missing = [take_id for take_id in project_ids if take_id not in seen]
    problems: list[str] = []
    if missing:
        problems.append(f"missing takes: {', '.join(missing)}")
    if duplicates:
        problems.append(f"duplicate takes: {', '.join(duplicates)}")
    if extras:
        problems.append(f"unexpected takes: {', '.join(extras)}")
    if problems:
        raise InputError(
            str(archive_path),
            "archive.json takes do not match project.json (" + "; ".join(problems) + ")",
        )


def restore(archive: str, directory: str) -> dict:
    """Restore an archived project into a new or empty directory after verifying raw takes.

    Args:
        archive: Path to the archive zip created by yap-studio archive.
        directory: Target directory to extract into; must not exist or must be empty.
    """
    archive_path = paths.validate_input(Path(archive).expanduser())
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            manifest = _read_archive_manifest(zf, archive_path)
            project_data = _read_archived_project(zf, archive_path)
            _validate_manifest_takes(archive_path, project_data, manifest["takes"])
            _verify_archive_takes(manifest["takes"])
            dest = _validate_restore_dir(directory)
            members = _validate_zip_members(zf, archive_path, dest, manifest["final"])

            dest.mkdir(parents=True, exist_ok=True)
            for info, rel_path in members:
                target = dest / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as source_stream, target.open("wb") as target_stream:
                    shutil.copyfileobj(source_stream, target_stream)
    except zipfile.BadZipFile as exc:
        raise InputError(str(archive_path), "not a valid zip archive") from exc

    project_file = dest / "project.json"
    recorded_by_id = {entry["id"]: entry["path"] for entry in manifest["takes"]}
    changed = False
    for take_entry in project_data["takes"]:
        recorded = recorded_by_id[take_entry["id"]]
        if (dest / take_entry["path"]).resolve() != Path(recorded).resolve():
            take_entry["path"] = recorded
            changed = True

    if changed:
        parse_document("project", project_data)
        with paths.operation(), project_lock(dest):
            write_json_cas(
                project_file,
                project_data,
                base_sha256=receipt.sha256_file(project_file),
            )

    return {
        "schema": _RESTORE_SCHEMA,
        "dir": str(dest),
        "takes": manifest["takes"],
        "final": manifest["final"],
        "next": f"yap-studio run {shlex.quote(str(dest))}",
    }
