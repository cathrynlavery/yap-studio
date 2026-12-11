"""Command line cover generation for a finished project."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from yap_studio import paths, receipt
from yap_studio.covers.layout import plan_blocks, validate_text
from yap_studio.covers.pick import TimelineSnapshot, pick_frame
from yap_studio.covers.render import prepare_assets, render_cover
from yap_studio.errors import OutputPathError, ValidationError, YapError
from yap_studio.faces.project import cut_faces
from yap_studio.project.status import ProjectContext
from yap_studio.taste.covers import is_coral_hex
from yap_studio.taste.model import TasteError
from yap_studio.taste.store import load_taste

SCHEMA = "yap-studio/cover@1"


def check_cover_taste(blocks, rules=None) -> list[str]:
    """Gate planned text colours and return the approved cover rule identities."""
    if rules is None:
        try:
            rules = load_taste().rules
        except (TasteError, OSError):
            rules = ()
    approved = [r for r in rules if r["scope"] == "covers" and r["status"] == "approved"]
    for rule in approved:
        if rule["condition"] is not None:
            continue
        if rule["machine"] == {"kind": "cover_check", "rule": "no_coral_text"} and any(
            is_coral_hex(block.get(key)) for block in blocks for key in ("color", "accent_color")
        ):
            error = ValidationError(
                "accent", f"coral text is blocked by your cover taste rule {rule['id']}")
            error.suggested_action = "Set a non-coral brand accent on the style page."
            raise error
    return [r["id"] for r in approved]


def require_finished(project_dir: Path, name: str | None = None) -> tuple[Path, Path]:
    """Require assembled picture and its successful stage receipt."""
    project_name = name or project_dir.name
    final = project_dir / "final" / f"{project_name}.mp4"
    document = project_dir / "final/receipt.json"
    if not final.is_file() or not document.is_file():
        error = ValidationError("project", "finished video or final receipt missing; "
                                "run yap-studio assemble DIR")
        error.suggested_action = f"yap-studio assemble {project_dir}"
        raise error
    try:
        record = json.loads(document.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, RecursionError):
        record = None
    if not isinstance(record, dict) or (
        record.get("schema"), record.get("stage"), record.get("status")
    ) != ("yap-studio/stage-receipt@1", "assemble", "verified"):
        error = ValidationError("project", "final receipt is not a verified assembly")
        error.suggested_action = f"yap-studio assemble {project_dir}"
        raise error
    return final, document


def finished_snapshot(document: Path, cut: Path, project_dir: Path) -> TimelineSnapshot:
    """Bind cover frames to the cut and timeline recorded by assembly."""
    try:
        record = json.loads(document.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise ValidationError("final receipt", "readable assembly receipt required") from exc
    inputs = record.get("inputs") if isinstance(record, dict) else None
    expected = inputs.get("media:cut/cut.mp4") if isinstance(inputs, dict) else None
    if not isinstance(expected, str) or receipt.sha256_file(cut) != expected:
        error = ValidationError("cut", "the cut changed after the final was assembled")
        error.suggested_action = f"yap-studio assemble {project_dir}"
        raise error
    try:
        return TimelineSnapshot.from_document(record.get("timeline"))
    except ValidationError as exc:
        exc.suggested_action = f"yap-studio assemble {project_dir}"
        raise


def check_owned_output(png: Path, document: Path) -> None:
    """Refuse replacement unless a cover receipt owns this PNG."""
    pending = document.with_name(f"{document.stem}.pending.json")
    if not png.exists() and not document.exists() and not pending.exists():
        return

    def read(path: Path) -> dict | None:
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError, RecursionError):
            return None
        return saved if isinstance(saved, dict) and saved.get("schema") == SCHEMA else None

    saved = read(document)
    staged = read(pending)
    if staged is not None and staged.get("status") != "pending":
        staged = None
    if png.exists():
        digest = receipt.sha256_file(png)
        for record in (saved, staged):
            if record is not None and isinstance(record.get("outputs"), list) and any(
                item.get("path") == str(png) and item.get("sha256") == digest
                for item in record["outputs"] if isinstance(item, dict)
            ):
                return
        if saved is not None or staged is not None:
            raise OutputPathError("Existing cover PNG differs from its cover receipt.")
    elif saved is not None or staged is not None:
        return
    raise OutputPathError("Cover output exists without a readable cover receipt.")


def make_cover(
    root: str | Path,
    *,
    look: str = "photo",
    values: dict[str, str | None],
    frame: int | None = None,
    name: str | None = None,
    inset: str | Path | None = None,
) -> dict:
    """Build one checked cover PNG and its receipt for a finished project."""
    with paths.operation():
        started = datetime.now(UTC)
        project_root = Path(root).expanduser().resolve()
        if name is not None and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name) is None:
            raise ValidationError("name", "use 1..80 letters, digits, hyphens or underscores")
        # Flag errors do not depend on the presence of a project.
        full_values = dict(values)
        if inset is not None:
            full_values["inset"] = str(inset)
        validate_text(look, full_values, measure=False)
        project_name = project_root.name
        shape = "vertical"
        project_file = project_root / "project.json"
        if project_file.is_file():
            try:
                project_data = json.loads(project_file.read_text(encoding="utf-8"))
                project_name = project_data["name"]
                shape = project_data.get("shape", "vertical")
            except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
                raise ValidationError("project.json", "readable project name required") from exc
        final, final_receipt = require_finished(project_root, project_name)
        if not project_file.is_file():
            raise ValidationError("project", "project.json is missing")
        cut = paths.validate_input(project_root / "cut/cut.mp4")
        final = paths.validate_input(final)
        final_receipt = paths.validate_input(final_receipt)
        timeline = finished_snapshot(final_receipt, cut, project_root)
        context = ProjectContext(project_root)
        style = context.render_style()
        inset_value = inset if inset is not None else full_values.get("inset")
        inset_path = paths.validate_input(Path(inset_value).expanduser()) if inset_value else None
        output_name = name or context.project.name
        png = project_root / "covers" / f"{output_name}-{look}.png"
        document = png.with_suffix(".json")
        pending = png.with_name(f"{png.stem}.pending.json")
        check_owned_output(png, document)
        faces = cut_faces(project_root, cut)
        chosen = pick_frame(cut, faces, timeline, frame=frame, shape=shape,
                            layout=(lambda box, **kwargs: plan_blocks(
                                look, full_values, style.data,
                                face_box=box, shape=shape, **kwargs)) if shape == 'horizontal'
                            else None)
        work_root = paths.validate_output_dir(project_root / ".yap/work")
        with tempfile.TemporaryDirectory(prefix="cover-", dir=work_root) as folder:
            work = Path(folder)
            box = chosen.face_box
            if shape != 'horizontal':
                face = (max(faces.frames[chosen.frame],
                            key=lambda item: item.box.w * item.box.h).box
                        if chosen.frame < len(faces.frames) and faces.frames[chosen.frame]
                        else None)
                box = (face.x, face.y, face.w, face.h) if face else None
            assets = prepare_assets(cut, chosen.frame, work, look,
                                    inset=inset_path, face_box=box, shape=shape,
                                    face_boxes=tuple((f.box.x, f.box.y, f.box.w, f.box.h)
                                                     for f in faces.frames[chosen.frame])
                                    if shape == 'horizontal' else ())
            given = {key: value for key, value in full_values.items() if value is not None}
            plan = plan_blocks(look, given, style.data, face_box=assets.face_box,
                               shape=assets.shape, face_boxes=assets.face_boxes)
            taste_rules = check_cover_taste(plan.blocks)
            rendered = render_cover(work, assets, style, look, given)
            matte_hash = receipt.sha256_file(assets.matte) if assets.matte else None
            paths.validate_output_dir(png.parent)
            outputs = ([{"path": str(png), "sha256": receipt.sha256_file(png)}]
                       if png.exists() else [])
            outputs.append({"path": str(png),
                            "sha256": receipt.sha256_file(rendered.png)})
            paths.atomic_write_text(pending, json.dumps({
                "schema": SCHEMA, "status": "pending", "outputs": outputs,
            }, indent=2) + "\n")
            with paths.atomic_output(png, allowed_existing_suffixes=frozenset(),
                                     owner_receipts=(document, pending)) as temporary:
                shutil.copyfile(rendered.png, temporary)
        ended = datetime.now(UTC)
        extra = {
            "schema": SCHEMA, "look": look, "frame": chosen.frame,
            "time_s": round(chosen.frame / 30, 6),
            "pick": {"reason": chosen.reason, "candidates": chosen.candidates},
            "text": {key: value for key, value in full_values.items() if value is not None},
            "style": {"name": style.name, "sha256": style.sha256()},
            "face_box": ({"source": "faces" if box is not None else "matte",
                          "box": list(assets.face_box)} if assets.face_box else None),
            "hashes": {"cut": receipt.sha256_file(cut),
                       "final": receipt.sha256_file(final),
                       "inset": receipt.sha256_file(inset_path) if inset_path else None,
                       "matte": matte_hash},
            "renderer_version": rendered.renderer_version,
            "taste_rules": taste_rules,
            "checks": rendered.checks,
        }
        report = receipt.build_receipt(
            [cut, final, final_receipt, *([inset_path] if inset_path else [])], [png],
            started, ended, extra=extra)
        paths.atomic_write_text(document, json.dumps(report, indent=2,
                                                     ensure_ascii=False) + "\n")
        pending.unlink()
        return report


def _run(args: argparse.Namespace) -> int:
    try:
        values = {key: getattr(args, key) for key in (
            "headline", "kicker", "number", "label", "before", "after", "inset")}
        report = make_cover(
            args.project_dir, look=args.look, values=values,
            frame=args.frame, name=args.name, inset=args.inset,
        )
    except YapError as exc:
        if args.json:
            print(json.dumps({"error": exc.to_dict()}), file=sys.stderr)
        else:
            print(f"error: {exc.message}", file=sys.stderr)
            if exc.suggested_action:
                print(f"fix: {exc.suggested_action}", file=sys.stderr)
        return 3 if isinstance(exc, OutputPathError) else 2
    png = Path(report["outputs"][0]["path"])
    document = png.with_suffix(".json")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    else:
        print(f"Wrote covers/{png.name}")
        print(f"Wrote covers/{document.name}")
    return 0


def add_cover_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register a single still-cover command."""
    parser = subparsers.add_parser("cover", help="make a checked cover for a finished project")
    parser.add_argument("project_dir", metavar="DIR")
    parser.add_argument("--look", choices=("photo", "number", "hook", "before-after"),
                        default="photo")
    parser.add_argument("--frame", type=int, metavar="N")
    parser.add_argument("--name")
    for flag in ("headline", "kicker", "number", "label", "before", "after", "inset"):
        parser.add_argument(f"--{flag}")
    parser.add_argument("--json", action="store_true")
    parser.set_defaults(func=_run)
