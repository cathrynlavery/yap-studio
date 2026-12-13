"""Restore saved project inputs and approve immutable version downloads."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import cast

from yap_studio import paths
from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.feedback.versions import (
    _VERSION_ID,
    VersionError,
    VersionManifest,
    _digest,
    _fields,
    _read_json,
    _snapshot_json,
    current_version,
    load_version,
    verify_cut,
    version_cut_words,
    version_report,
)
from yap_studio.project.lock import project_lock, write_json_cas
from yap_studio.project.model import (
    CutWords,
    Edit,
    ProjectFileError,
    TimelineLane,
    Words,
    parse_document,
)
from yap_studio.project.receipts import read_receipt
from yap_studio.receipt import sha256_file

APPROVAL_SCHEMA = "yap-studio/version-approval@1"
MIX_SCHEMA = "yap-studio/mix@1"
POINTER_SCHEMA = "yap-studio/version-pointer@1"
ROLLBACK_SCHEMA = "yap-studio/rollback-journal@1"
PARTS = ("cut", "captions", "graphics", "style", "text_hook", "music", "grade")
_LANE_NAME = re.compile(r"[a-zA-Z0-9_-]+\Z")
_FIXED_TARGETS = frozenset({
    "edit.json",
    "removals.json",
    "project.json",
    "plans/text-hook.json",
    "versions/mix.json",
})
_POINTER_BACKUP = "versions/.rollback/current.json.backup"


def _timestamp(now: Callable[[], datetime] | None) -> str:
    value = now() if now is not None else datetime.now(UTC)
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hash(path: Path) -> str | None:
    return sha256_file(path) if path.exists() else None


def _verify_media(manifest: VersionManifest) -> None:
    if _hash(manifest.media_path) != manifest.media["sha256"]:
        raise InputError(str(manifest.media_path), "media changed after it was saved")


def _clear_rollback(root: Path) -> None:
    (root / "versions" / ".rollback.json").unlink(missing_ok=True)
    shutil.rmtree(root / "versions" / ".rollback", ignore_errors=True)


def _json_payload(data: dict) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def _write_rollback_copy(path: Path, payload: bytes) -> None:
    paths._guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _valid_target(name: object) -> bool:
    if not isinstance(name, str) or not name or "\x00" in name or "\\" in name:
        return False
    if name in _FIXED_TARGETS:
        return True
    if name.startswith("/") or Path(name).is_absolute():
        return False
    parts = name.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return False
    if parts[0] == "versions":
        return False
    if parts[0] == "timeline":
        return (
            len(parts) == 2
            and parts[1].endswith(".json")
            and _LANE_NAME.fullmatch(parts[1].removesuffix(".json")) is not None
        )
    return True


def _snapshot_bytes(manifest: VersionManifest, entry: dict) -> bytes:
    path = manifest.path / entry["file"]
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise InputError(str(path), "snapshot changed after it was saved") from exc
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise InputError(str(path), "snapshot changed after it was saved")
    return data


def _caption_brand(doc: dict) -> tuple[str | None, str | None]:
    brand = doc.get("brand")
    if not isinstance(brand, dict):
        return None, None
    return brand.get("captions_font") or None, brand.get("accent_color") or None


def _style_target(ref: str, source_label: str) -> str:
    if "\\" in ref:
        raise VersionError(f"Invalid style path in {source_label}: {ref}.")
    target = PurePosixPath(ref).as_posix()
    if not _valid_target(target):
        raise VersionError(f"Invalid style path in {source_label}: {ref}.")
    return target


def _same_content(before: bytes | None, planned: dict | bytes) -> bool:
    if before is None:
        return False
    if isinstance(planned, bytes):
        if before == planned:
            return True
        try:
            return json.loads(before) == json.loads(planned)
        except (ValueError, UnicodeError):
            return False
    try:
        return json.loads(before) == planned
    except (ValueError, UnicodeError):
        return False


def _ideas_fit_text_hook(ideas: list) -> bool:
    from yap_studio.text_hook import fit_text_hook

    for text in ideas:
        if not isinstance(text, str) or not text.strip():
            return False
        try:
            fit_text_hook(text)
        except ValidationError:
            return False
    return True


def _apply_hook_flags(doc: dict, kind: str, whole_video: bool) -> None:
    if kind == "text_hook":
        doc.pop("kind", None)
    else:
        doc["kind"] = kind
    if whole_video:
        doc["whole_video"] = True
    else:
        doc.pop("whole_video", None)


def _plan_text_hook(
    root: Path, manifest: VersionManifest, notes: list[str],
) -> tuple[bool, object]:
    if "text_hook" not in manifest.snapshots:
        notes.append(f"text hook: {manifest.id} saved none")
        return False, None
    snap = manifest.snapshots["text_hook"]
    hook_path = root / "plans" / "text-hook.json"
    exists = hook_path.exists()
    if snap is None:
        if not exists:
            return False, None
        current = _read_json(hook_path)
        if (isinstance(current, dict) and isinstance(current.get("ideas"), list)
                and len(current["ideas"]) == 3):
            if current.get("kind") == "opening" and not _ideas_fit_text_hook(current["ideas"]):
                return True, None
            doc = copy.deepcopy(current)
            doc["chosen"] = None
            doc.pop("kind", None)
            doc.pop("whole_video", None)
            parse_document("text-hook", doc, filename="plans/text-hook.json")
            return True, doc
        return True, None
    chosen = snap["chosen"]
    kind = snap["kind"]
    whole_video = snap["whole_video"]
    if chosen is None:
        if not exists:
            return False, None
        current = _read_json(hook_path)
        if (isinstance(current, dict) and isinstance(current.get("ideas"), list)
                and len(current["ideas"]) == 3):
            if (kind == "text_hook" and current.get("kind") == "opening"
                    and not _ideas_fit_text_hook(current["ideas"])):
                return True, None
            doc = copy.deepcopy(current)
            doc["chosen"] = None
            _apply_hook_flags(doc, kind, whole_video)
            parse_document("text-hook", doc, filename="plans/text-hook.json")
            return True, doc
        return True, None
    if exists:
        current = _read_json(hook_path)
        if not isinstance(current, dict):
            raise InputError(str(hook_path), "expected a JSON object")
        doc = copy.deepcopy(current)
        if (kind == "text_hook" and current.get("kind") == "opening"
                and isinstance(doc.get("ideas"), list)
                and not _ideas_fit_text_hook(doc["ideas"])):
            doc["ideas"] = []
        doc["chosen"] = chosen
        if doc.get("source") == "idea" and chosen not in (doc.get("ideas") or []):
            doc["source"] = "typed"
    else:
        doc = {
            "schema": "yap-studio/text-hook@1",
            "ideas": [],
            "chosen": chosen,
            "source": "typed",
        }
    _apply_hook_flags(doc, kind, whole_video)
    parse_document("text-hook", doc, filename="plans/text-hook.json")
    return True, doc


def _plan_restore(
    root: Path, sources: dict[str, VersionManifest],
) -> tuple[dict[str, object], list[str]]:
    """Read and hash-check snapshots for each requested part and return (plan, notes)."""
    unknown = sorted(set(sources) - set(PARTS))
    if unknown:
        raise VersionError(f"Unknown restore part: {', '.join(unknown)}.")

    plan: dict[str, object] = {}
    notes: list[str] = []

    if "cut" in sources:
        cut_manifest = sources["cut"]
        edit = _snapshot_json(cut_manifest, "edit")
        parse_document("edit", cast(dict, edit))
        plan["edit.json"] = edit
        if cut_manifest.snapshots["removals"] is not None:
            removals = _snapshot_json(cut_manifest, "removals")
            parse_document("removals", cast(dict, removals))
            plan["removals.json"] = removals
        elif (root / "removals.json").exists():
            empty_removals = {"schema": "yap-studio/removals@1", "removals": []}
            parse_document("removals", empty_removals)
            plan["removals.json"] = empty_removals

    if "graphics" in sources:
        gfx_manifest = sources["graphics"]
        timeline = gfx_manifest.snapshots["timeline"]
        lanes = timeline["lanes"] if timeline else {}
        current_lanes = {
            path.stem for path in (root / "timeline").glob("*.json")
            if _LANE_NAME.fullmatch(path.stem) is not None
        }
        for lane in sorted(current_lanes | lanes.keys()):
            entry = lanes.get(lane)
            plan[f"timeline/{lane}.json"] = (
                _snapshot_bytes(gfx_manifest, entry) if entry is not None else None
            )

    project_data: dict | None = None
    project_touched = False

    def _project_data() -> dict:
        nonlocal project_data
        if project_data is None:
            raw = _read_json(root / "project.json")
            if not isinstance(raw, dict):
                raise InputError(str(root / "project.json"), "expected a JSON object")
            project_data = copy.deepcopy(raw)
        return project_data

    style_source = sources.get("style")
    style_file_target: str | None = None
    style_file_content: object = None
    if style_source is not None:
        style_entry = style_source.snapshots["style"]
        data = _project_data()
        project_touched = True
        if style_entry is None:
            data.pop("style", None)
        else:
            style_ref = style_entry["ref"]
            data["style"] = style_ref
            if style_entry["file"] is not None:
                style_file_target = _style_target(style_ref, style_source.id)
                style_file_content = _snapshot_bytes(style_source, style_entry)

    captions_source = sources.get("captions")
    if captions_source is not None and (
        style_source is None or captions_source.id != style_source.id
    ):
        cap_entry = captions_source.snapshots["style"]
        if cap_entry is None or cap_entry["file"] is None:
            raise VersionError(
                f"{captions_source.id} has no saved style file; "
                "captions can only be mixed between versions that saved a style file.",
                suggested_action="Pick a version that saved a style file for captions.",
            )
        if style_source is not None:
            target_entry = style_source.snapshots["style"]
            if target_entry is None or target_entry["file"] is None:
                raise VersionError(
                    f"{style_source.id} has no saved style file; "
                    "captions can only be mixed between versions that saved a style file.",
                    suggested_action="Pick versions that saved a style file for style and "
                                     "captions.",
                )
            try:
                target_doc = json.loads(cast(bytes, style_file_content))
            except (UnicodeError, ValueError) as exc:
                raise InputError(
                    str(style_source.path / target_entry["file"]),
                    "cannot read valid JSON snapshot",
                ) from exc
            if not isinstance(target_doc, dict):
                raise InputError(
                    str(style_source.path / target_entry["file"]),
                    "style snapshot must be a JSON object",
                )
        else:
            current_ref = _project_data().get("style")
            if (not isinstance(current_ref, str) or not current_ref.strip()
                    or current_ref.startswith("preset:")):
                raise VersionError(
                    f"Cannot mix captions from {captions_source.id} because the current "
                    "project has no style file; captions can only be mixed between versions "
                    "that saved a style file.",
                    suggested_action="Use a style file in project.json before mixing captions.",
                )
            style_file_target = _style_target(current_ref, "project.json")
            target_path = root / style_file_target
            target_doc = _read_json(target_path)
            if not isinstance(target_doc, dict):
                raise InputError(str(target_path), "style must be a JSON object")
        cap_doc = _snapshot_json(captions_source, "style")
        if not isinstance(cap_doc, dict):
            raise InputError(
                str(captions_source.path / cap_entry["file"]),
                "style snapshot must be a JSON object",
            )
        cap_brand = _caption_brand(cap_doc)
        target_brand = _caption_brand(target_doc)
        if cap_brand != target_brand:
            cap_font, cap_accent = (value or "none" for value in cap_brand)
            target_font, target_accent = (value or "none" for value in target_brand)
            raise VersionError(
                f"Captions from {captions_source.id} use brand caption font {cap_font} "
                f"and accent {cap_accent}, but the style they would go into uses "
                f"{target_font} and {target_accent}; the brand would change them.",
                suggested_action=(
                    f"Mix the whole style from {captions_source.id} with "
                    f"--style {captions_source.id}, or match the brand first."
                ),
            )
        merged_style = copy.deepcopy(target_doc)
        if "captions" in cap_doc:
            merged_style["captions"] = copy.deepcopy(cap_doc["captions"])
        else:
            merged_style.pop("captions", None)
        style_file_content = merged_style

    text_hook_planned = False
    text_hook_value: object = None
    if "text_hook" in sources:
        text_hook_planned, text_hook_value = _plan_text_hook(root, sources["text_hook"], notes)

    if "music" in sources:
        music_manifest = sources["music"]
        if "music" not in music_manifest.snapshots:
            notes.append(f"music: {music_manifest.id} saved none")
        else:
            snap = music_manifest.snapshots["music"]
            data = _project_data()
            project_touched = True
            current_music = data.get("music")
            music = copy.deepcopy(current_music) if isinstance(current_music, dict) else {}
            music["mode"] = snap["mode"]
            music["file"] = snap["file"]
            music["description"] = snap["description"]
            data["music"] = music
            if snap["sha256"] is not None:
                music_file = snap["file"]
                music_path = root / music_file if music_file else None
                current_hash = (
                    sha256_file(music_path)
                    if music_path is not None and music_path.is_file()
                    else None
                )
                if current_hash != snap["sha256"]:
                    notes.append(f"music file {music_file} changed since {music_manifest.id}")

    if "grade" in sources:
        grade_manifest = sources["grade"]
        if "grade" not in grade_manifest.snapshots:
            notes.append(f"grade: {grade_manifest.id} saved none")
        else:
            data = _project_data()
            project_touched = True
            grade_snap = grade_manifest.snapshots["grade"]
            if grade_snap is None:
                data.pop("grade", None)
            else:
                data["grade"] = copy.deepcopy(grade_snap)

    if project_touched:
        assert project_data is not None
        parse_document("project", project_data, filename="project.json")
        plan["project.json"] = project_data
    if style_file_target is not None:
        plan[style_file_target] = style_file_content
    if text_hook_planned:
        plan["plans/text-hook.json"] = text_hook_value

    return plan, notes


def _restore_rollback(root: Path, journal: dict) -> None:
    """Undo our replacements while preserving any later edits by another writer."""
    entries = dict(journal["files"])
    if journal.get("pointer_after_sha256") is not None:
        entries["versions/current.json"] = {
            "before_sha256": journal["pointer_before_sha256"],
            "after_sha256": journal["pointer_after_sha256"],
            "backup": journal["pointer_backup"],
        }
    for name, entry in entries.items():
        target = root / name
        if _hash(target) == entry["after_sha256"] and (
            entry["before_sha256"] != entry["after_sha256"]
        ):
            paths._guard_write(target)
            if entry["before_sha256"] is None:
                target.unlink()
            else:
                backup = root / entry["backup"]
                if _hash(backup) != entry["before_sha256"]:
                    raise VersionError(f"Rollback backup changed: {name}.")
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(backup, target)


def _complete_pending_rollback(root: Path) -> dict | None:
    """Finish a journal while the caller holds the project lock."""
    journal_path = root / "versions" / ".rollback.json"
    if not journal_path.exists():
        # A crash before publishing a journal leaves only disposable staged copies.
        _clear_rollback(root)
        return None
    journal = _read_json(journal_path)
    rollback_dir = (root / "versions" / ".rollback").resolve()
    try:
        if (not isinstance(journal, dict) or journal.get("schema") != ROLLBACK_SCHEMA
                or not isinstance(journal.get("files"), dict)
                or (not journal["files"] and journal.get("pointer") is None)
                or "result" not in journal):
            raise ValueError("invalid rollback journal")
        if journal.get("version") is not None:
            load_version(root, journal["version"])
        if journal.get("pointer") is not None:
            if not isinstance(journal["pointer"], dict):
                raise ValueError("invalid rollback pointer")
            if journal.get("version") is None:
                load_version(root, journal["pointer"]["current"])
        if (journal.get("pointer_before_sha256") is not None
                and not _digest(journal["pointer_before_sha256"])):
            raise ValueError("invalid rollback pointer hash")
        if (journal.get("pointer_after_sha256") is not None
                and not _digest(journal["pointer_after_sha256"])):
            raise ValueError("invalid rollback pointer hash")
        pointer_backup_path = root / _POINTER_BACKUP
        if (journal.get("pointer_backup") != _POINTER_BACKUP
                or pointer_backup_path.is_symlink()
                or not pointer_backup_path.resolve().is_relative_to(rollback_dir)):
            raise ValueError("invalid rollback copy path")
        for name, entry in journal["files"].items():
            if not _valid_target(name) or not isinstance(entry, dict):
                raise ValueError("invalid rollback target")
            if (entry["before_sha256"] is not None and not _digest(entry["before_sha256"])
                    or entry["after_sha256"] is not None and not _digest(entry["after_sha256"])):
                raise ValueError("invalid rollback hashes")
            for key in ("staged", "backup"):
                expected = f"versions/.rollback/{name}.{key}"
                copy_path = root / expected
                if (entry[key] != expected or copy_path.is_symlink()
                        or not copy_path.resolve().is_relative_to(rollback_dir)):
                    raise ValueError("invalid rollback copy path")
    except (KeyError, TypeError, ValueError) as exc:
        raise VersionError("Cannot read a valid rollback journal.") from exc
    try:
        conflicts = [name for name, entry in journal["files"].items()
                     if _hash(root / name) not in (entry["before_sha256"], entry["after_sha256"])]
        if conflicts:
            raise VersionError(f"Rollback conflicts: {', '.join(conflicts)}.")
        for name, entry in journal["files"].items():
            target = root / name
            current_hash = _hash(target)
            if current_hash == entry["after_sha256"]:
                continue
            if current_hash != entry["before_sha256"]:
                raise VersionError(f"Rollback conflicts: {name}.")
            paths._guard_write(target)
            if entry["after_sha256"] is None:
                target.unlink()
            else:
                staged = root / entry["staged"]
                if _hash(staged) != entry["after_sha256"]:
                    raise VersionError(f"Rollback staged copy changed: {name}.")
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged, target)
        if journal["pointer"] is not None:
            pointer = root / "versions" / "current.json"
            # A pointer already published before a crash needs no second write.
            if not pointer.exists() or _read_json(pointer) != journal["pointer"]:
                write_json_cas(pointer, journal["pointer"],
                               base_sha256=journal["pointer_before_sha256"])
        _clear_rollback(root)
        return journal["result"]
    except Exception:
        _restore_rollback(root, journal)
        _clear_rollback(root)
        raise


def complete_pending_rollback(project_dir: Path) -> dict | None:
    """Complete an interrupted rollback forward, or undo it on a content conflict."""
    root = Path(project_dir).resolve()
    with project_lock(root):
        return _complete_pending_rollback(root)


def _write_restore(
    root: Path,
    plan: dict[str, object],
    *,
    pointer: dict | None,
    result: dict,
) -> dict:
    """Stage, journal, and atomically apply a restore plan under the caller's project lock."""
    for name, value in plan.items():
        if not _valid_target(name):
            raise VersionError(f"Invalid rollback target: {name}.")
        if value is not None and not isinstance(value, (dict, bytes)):
            raise TypeError(f"Unsupported restore payload for {name}.")
    if not plan and pointer is None:
        return result
    targets = {name: root / name for name in plan}
    bases = {name: _hash(path) for name, path in targets.items()}
    folder = root / "versions" / ".rollback"
    version = result.get("version") if isinstance(result, dict) else None
    if version is None and pointer is not None:
        version = pointer.get("current")
    journal: dict[str, object] = {
        "schema": ROLLBACK_SCHEMA,
        "version": version,
        "files": {},
        "pointer": None,
        "result": result,
    }
    pointer_path = root / "versions" / "current.json"
    journal["pointer_before_sha256"] = _hash(pointer_path) if pointer is not None else None
    journal["pointer_backup"] = _POINTER_BACKUP
    try:
        paths._guard_write(folder)
        folder.mkdir(parents=True)
        if pointer is not None and journal["pointer_before_sha256"] is not None:
            try:
                pointer_bytes = pointer_path.read_bytes()
            except FileNotFoundError as exc:
                raise VersionError("Rollback targets changed: versions/current.json.") from exc
            _write_rollback_copy(root / _POINTER_BACKUP, pointer_bytes)
            if _hash(root / _POINTER_BACKUP) != journal["pointer_before_sha256"]:
                raise VersionError("Rollback targets changed: versions/current.json.")
        changed = False
        files = cast(dict[str, dict], journal["files"])
        for name, value in plan.items():
            target = targets[name]
            paths._guard_write(target)
            try:
                before = target.read_bytes() if bases[name] is not None else None
            except FileNotFoundError as exc:
                raise VersionError(f"Rollback targets changed: {name}.") from exc
            backup = folder / f"{name}.backup"
            if before is not None:
                _write_rollback_copy(backup, before)
                if _hash(backup) != bases[name]:
                    raise VersionError(f"Rollback targets changed: {name}.")
            staged = folder / f"{name}.staged"
            if value is None:
                after: str | None = None
            else:
                same = _same_content(before, value)
                payload = before if same else (
                    value if isinstance(value, bytes) else _json_payload(value)
                )
                assert payload is not None
                _write_rollback_copy(staged, payload)
                after = _hash(staged)
            changed |= after != bases[name]
            files[name] = {
                "before_sha256": bases[name],
                "after_sha256": after,
                "staged": staged.relative_to(root).as_posix(),
                "backup": backup.relative_to(root).as_posix(),
            }
        conflicts = [name for name in plan if _hash(targets[name]) != bases[name]]
        if conflicts:
            raise VersionError(f"Rollback targets changed: {', '.join(conflicts)}.")
        if pointer is not None:
            if _hash(pointer_path) != journal["pointer_before_sha256"]:
                raise VersionError("Rollback targets changed: versions/current.json.")
            current = current_version(root)
            if changed or current is None or current.id != pointer["current"]:
                journal["pointer"] = pointer
        if not files and journal["pointer"] is None:
            _clear_rollback(root)
            return result
        journal["pointer_after_sha256"] = hashlib.sha256(
            _json_payload(cast(dict, journal["pointer"])),
        ).hexdigest() if journal["pointer"] is not None else None
        write_json_cas(root / "versions" / ".rollback.json", journal, base_sha256=None)
    except Exception:
        _clear_rollback(root)
        raise
    return _complete_pending_rollback(root)


def rollback(
    project_dir: Path, version_id: str, *, now: Callable[[], datetime] | None = None,
) -> dict:
    """Restore every saved decision snapshot, then publish the current pointer."""
    root = Path(project_dir).resolve()
    with project_lock(root):
        _complete_pending_rollback(root)
        manifest = load_version(root, version_id)
        _verify_media(manifest)
        version_report(manifest)
        parts = (
            tuple(part for part in PARTS if part not in {"text_hook", "music", "grade"})
            if manifest.media["source"] == "cut/cut.mp4"
            else PARTS
        )
        plan, notes = _plan_restore(root, {part: manifest for part in parts})
        restored = list(plan)
        if (root / "versions" / "mix.json").exists():
            plan["versions/mix.json"] = None
        result = {
            "version": manifest.id,
            "restored": restored,
            "not_restored": notes,
            "cut_stale": True,
        }
        pointer = {
            "schema": POINTER_SCHEMA,
            "current": manifest.id,
            "set_at": _timestamp(now),
            "reason": "rollback",
        }
        return _write_restore(root, plan, pointer=pointer, result=result)


def _existing_mix_parts(root: Path) -> dict[str, str]:
    path = root / "versions" / "mix.json"
    if not path.is_file():
        return {}
    try:
        data = _read_json(path)
    except InputError:
        return {}
    if (not isinstance(data, dict) or set(data) != {"schema", "parts"}
            or data["schema"] != MIX_SCHEMA or not isinstance(data["parts"], dict)):
        return {}
    if any(
        not isinstance(key, str) or key not in PARTS
        or not isinstance(value, str) or _VERSION_ID.fullmatch(value) is None
        for key, value in data["parts"].items()
    ):
        return {}
    return dict(data["parts"])


def _check_graphics_anchors(
    root: Path,
    sources: dict[str, VersionManifest],
    plan: dict[str, object],
    notes: list[str],
    *,
    allow_dropped: bool,
    project_dir: Path | str | None = None,
) -> list[str]:
    if "graphics" in sources:
        lane_sources: list[tuple[str, str, bytes | Path]] = [
            (name.removeprefix("timeline/").removesuffix(".json"), name, cast(bytes, value))
            for name, value in plan.items()
            if name.startswith("timeline/") and value is not None
        ]
    else:
        lane_sources = [
            (path.stem, f"timeline/{path.stem}.json", path)
            for path in sorted((root / "timeline").glob("*.json"))
            if _LANE_NAME.fullmatch(path.stem) is not None
        ]
    if not lane_sources:
        return []

    if "cut" not in sources:
        try:
            verify_cut(root, read_receipt(root / "cut"))
        except (OSError, YapError) as exc:
            display_dir = root if project_dir is None else project_dir
            raise VersionError(
                f"Cannot check graphics against the cut: {exc}",
                suggested_action=f"Run yap-studio cut {display_dir} first, then mix again.",
            ) from exc

    try:
        if "cut" in sources:
            cut_words = version_cut_words(sources["cut"])
            edit = cast(
                Edit,
                parse_document("edit", cast(dict, plan["edit.json"]), filename="edit.json"),
            )
        else:
            raw_cut_words = _read_json(root / "cut" / "cut-words.json")
            if not isinstance(raw_cut_words, dict):
                raise InputError(str(root / "cut" / "cut-words.json"), "expected a JSON object")
            cut_words = cast(
                CutWords,
                parse_document("cut-words", raw_cut_words, filename="cut/cut-words.json"),
            )
            raw_edit = _read_json(root / "edit.json")
            if not isinstance(raw_edit, dict):
                raise InputError(str(root / "edit.json"), "expected a JSON object")
            edit = cast(Edit, parse_document("edit", raw_edit, filename="edit.json"))
    except (OSError, ValueError, YapError) as exc:
        notes.append(f"graphics not checked against the cut: {exc}")
        return []

    parsed_lanes: list[tuple[str, str, dict, TimelineLane]] = []
    for lane, target, source in lane_sources:
        try:
            raw_bytes = source.read_bytes() if isinstance(source, Path) else source
            raw_doc = json.loads(raw_bytes)
            if not isinstance(raw_doc, dict):
                raise ValueError("expected a JSON object")
            parsed = cast(
                TimelineLane,
                parse_document("timeline", raw_doc, filename=target, lane=lane),
            )
        except (OSError, UnicodeError, ValueError, YapError) as exc:
            reason = str(exc) if isinstance(exc, YapError) else f"{target}: {exc}"
            notes.append(f"graphics not checked against the cut: {reason}")
            continue
        parsed_lanes.append((lane, target, raw_doc, parsed))

    if not parsed_lanes:
        return []

    takes: set[str] = set(cut_words.words_sha256)
    for segment in edit.segments:
        takes.add(segment.take)
    for _, _, _, parsed in parsed_lanes:
        for element in parsed.elements:
            for anchor in (element.start, element.end):
                if anchor is not None and anchor.word is not None:
                    takes.add(anchor.word.split(":")[0])

    source_words: dict[str, Words] = {}
    for take in sorted(takes):
        words_path = root / "ingest" / take / "words.json"
        try:
            raw_words = _read_json(words_path)
            if not isinstance(raw_words, dict):
                raise InputError(str(words_path), "expected a JSON object")
            source_words[take] = cast(
                Words,
                parse_document("words", raw_words, filename=f"ingest/{take}/words.json"),
            )
        except (OSError, ValueError, YapError) as exc:
            notes.append(f"graphics not checked against the cut: {exc}")
            return []

    from yap_studio.project.anchors import resolve_anchor

    dropped: list[str] = []
    updated_lanes: dict[str, dict] = {}
    for lane, target, raw_doc, parsed in parsed_lanes:
        dropped_ids: set[str] = set()
        for element in parsed.elements:
            anchors = (element.start,) if element.end is None else (element.start, element.end)
            for anchor in anchors:
                try:
                    resolve_anchor(anchor, cut_words, source_words, edit)
                except ProjectFileError:
                    dropped_ids.add(element.id)
                    dropped.append(f"{lane}/{element.id}")
                    break
        if dropped_ids:
            updated = copy.deepcopy(raw_doc)
            updated["elements"] = [
                item for item in updated["elements"] if item["id"] not in dropped_ids
            ]
            updated_lanes[target] = updated

    if dropped and not allow_dropped:
        raise VersionError(
            f"Graphics anchored to words the chosen cut removed: {', '.join(dropped)}.",
            suggested_action=(
                "Take graphics from the same version as the cut, "
                "or pass --allow-dropped to leave them out."
            ),
        )
    for target, updated in updated_lanes.items():
        plan[target] = updated
    return dropped


def mix(
    project_dir: Path | str,
    parts: Mapping[str, str],
    *,
    allow_dropped: bool = False,
) -> dict:
    """Restore chosen parts from saved versions into the project without rendering."""
    if not isinstance(parts, Mapping) or not parts:
        raise ValidationError("parts", "choose at least one part to mix")
    unknown = sorted(str(key) for key in parts if not isinstance(key, str) or key not in PARTS)
    if unknown:
        raise ValidationError(
            "parts",
            f"unknown part(s): {', '.join(unknown)}; valid parts: {', '.join(PARTS)}",
        )
    root = Path(project_dir).resolve()
    with project_lock(root):
        _complete_pending_rollback(root)
        manifests: dict[str, VersionManifest] = {}
        sources: dict[str, VersionManifest] = {}
        for part in PARTS:
            if part not in parts:
                continue
            version_id = parts[part]
            manifest = manifests.get(version_id) if isinstance(version_id, str) else None
            if manifest is None:
                manifest = load_version(root, version_id)
                _verify_media(manifest)
                manifests[version_id] = manifest
            sources[part] = manifest
        plan, notes = _plan_restore(root, sources)
        dropped: list[str] = []
        if ("cut" in sources or "graphics" in sources) and not (
            "cut" in sources and "graphics" in sources
            and sources["cut"].id == sources["graphics"].id
        ):
            dropped = _check_graphics_anchors(
                root, sources, plan, notes, allow_dropped=allow_dropped,
                project_dir=project_dir,
            )
        ordered_parts = {part: sources[part].id for part in PARTS if part in sources}
        restored = list(plan)
        existing = _existing_mix_parts(root)
        if "style" in ordered_parts and "captions" not in ordered_parts:
            existing.pop("captions", None)
        merged = {**existing, **ordered_parts}
        mix_doc = {
            "schema": MIX_SCHEMA,
            "parts": {part: merged[part] for part in PARTS if part in merged},
        }
        plan["versions/mix.json"] = (
            json.dumps(mix_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode("utf-8")
        result = {
            "parts": ordered_parts,
            "restored": restored,
            "not_restored": notes,
            "dropped": dropped,
            "cut_stale": True,
            "next": f"yap-studio run {project_dir}",
        }
        written = _write_restore(root, plan, pointer=None, result=result)
        return {
            **written,
            "parts": {part: written["parts"][part] for part in PARTS if part in written["parts"]},
        }


def approve(
    project_dir: Path, version_id: str, *, now: Callable[[], datetime] | None = None,
) -> dict:
    """Approve a hash-checked version with a report that has not failed."""
    root = Path(project_dir).resolve()
    with project_lock(root):
        _complete_pending_rollback(root)
        manifest = load_version(root, version_id)
        _verify_media(manifest)
        report = version_report(manifest)
        action = "Run the checks before approving this version."
        if report is None:
            raise VersionError("This version has no check report; run the checks before approving.",
                               suggested_action=action)
        if manifest.media["source"].startswith("final/") and report["subject"] != "final":
            raise VersionError("This version has no checks for the final video.",
                               suggested_action="Verify the final and save a new version.")
        if any(status is None for status in report["statuses"].values()):
            raise VersionError("This version's check report has no valid status; "
                               "run the checks before approving.", suggested_action=action)
        if report["status"] == "fail":
            source = next(report[name] for name, status in report["statuses"].items()
                          if status == "fail")
            findings = source.get("findings", [])
            details = "; ".join(str(item["message"]) for item in findings
                                if isinstance(item, dict) and item.get("message")
                                and item.get("severity", "fail") == "fail") if (
                isinstance(findings, list)
            ) else ""
            raise VersionError(f"This version failed its checks: {details or manifest.id}.",
                               suggested_action="Fix the failed checks and save a new version.")
        approval = {"schema": APPROVAL_SCHEMA, "version": manifest.id,
                    "media_sha256": manifest.media["sha256"], "approved_at": _timestamp(now),
                    "report_status": report["status"]}
        path = root / "versions" / "approval.json"
        write_json_cas(path, approval, base_sha256=_hash(path))
        return approval


def clear_approval(project_dir: Path) -> None:
    """Clear the project's approval under its writer lock."""
    root = Path(project_dir).resolve()
    with project_lock(root):
        (root / "versions" / "approval.json").unlink(missing_ok=True)


def approval_record(project_dir: Path, *, verify_media: bool = True) -> dict | None:
    """Match approval to the manifest and optionally verify the saved media file."""
    path = Path(project_dir) / "versions" / "approval.json"
    if not path.exists():
        return None
    try:
        data = _fields(_read_json(path), {
            "schema", "version", "media_sha256", "approved_at", "report_status",
        })
        if data["schema"] != APPROVAL_SCHEMA or not _digest(data["media_sha256"]):
            raise ValueError("invalid version approval")
        datetime.strptime(data["approved_at"], "%Y-%m-%dT%H:%M:%SZ")
        if data["report_status"] is not None and not isinstance(data["report_status"], str):
            raise ValueError("report_status must be a string or null")
    except (TypeError, ValueError) as exc:
        raise InputError(str(path), str(exc)) from exc
    manifest = load_version(project_dir, data["version"])
    if data["media_sha256"] != manifest.media["sha256"] or (
        verify_media and _hash(manifest.media_path) != manifest.media["sha256"]
    ):
        return None
    return data


def approved_version(project_dir: Path, *, verify_media: bool = True) -> VersionManifest | None:
    """Return the approved version, optionally verifying its saved media file."""
    record = approval_record(project_dir, verify_media=verify_media)
    return load_version(project_dir, record["version"]) if record else None


def version_rollback(project: str, version: str) -> dict:
    """Go back to a saved version: restore its cut, graphics, style, captions, text hook, \
music and grade.

    Args:
        project: Path to the Yap Studio project folder.
        version: Saved version id to restore (for example "v1").
    """
    return rollback(Path(project), version)


def version_mix(
    project: str,
    cut: str | None = None,
    captions: str | None = None,
    graphics: str | None = None,
    style: str | None = None,
    text_hook: str | None = None,
    music: str | None = None,
    grade: str | None = None,
    allow_dropped: bool = False,
) -> dict:
    """Mix parts of saved versions into the project, for example one version's cut \
with another's captions.

    Args:
        project: Path to the Yap Studio project folder.
        cut: Saved version id for the words and cuts (for example "v1"). Defaults to the
            project's current one.
        captions: Saved version id for the caption look from the style (for example "v2").
            Defaults to the project's current one.
        graphics: Saved version id for the timeline layers such as cards, B-roll, zooms and
            sounds. Defaults to the project's current one.
        style: Saved version id for the style. Defaults to the project's current one.
        text_hook: Saved version id for the text hook. Defaults to the project's current one.
        music: Saved version id for the music. Defaults to the project's current one.
        grade: Saved version id for the colour grade. Defaults to the project's current one.
        allow_dropped: Leave out graphics anchored to words removed by the chosen cut instead of
            failing.
    """
    candidates = {
        "cut": cut,
        "captions": captions,
        "graphics": graphics,
        "style": style,
        "text_hook": text_hook,
        "music": music,
        "grade": grade,
    }
    parts = {name: version for name, version in candidates.items() if version is not None}
    return mix(Path(project), parts, allow_dropped=allow_dropped)
