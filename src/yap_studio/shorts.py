"""Propose and build sentence-aligned vertical shorts from a project's cut."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shlex
import shutil
import statistics
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from yap_studio import ffmpeg, paths, receipt
from yap_studio.canvas import canvas
from yap_studio.errors import OutputPathError, ValidationError, YapError
from yap_studio.faces.clearance import head_box
from yap_studio.faces.model import Box, FacesData
from yap_studio.faces.project import cut_faces
from yap_studio.grade import resolve_grade
from yap_studio.project import _slug
from yap_studio.project.anchors import nominal_edge
from yap_studio.project.lock import project_lock, write_json_cas
from yap_studio.project.model import (
    CutWord,
    CutWords,
    Edit,
    ProjectFileError,
    Segment,
    Words,
    load_project,
    parse_anchor,
    parse_document,
)
from yap_studio.project.receipts import StageRun, read_receipt, receipt_output_paths
from yap_studio.project.status import STAGES, ProjectContext, _stage_state, ingest_inputs
from yap_studio.style.loader import resolve_style_data
from yap_studio.text_hook import fit_text_hook
from yap_studio.transcript.words import norm_words
from yap_studio.voice import model as voice_model
from yap_studio.voice import store as voice_store

MIN_S = 30.0
MAX_S = 60.0
PROPOSALS = "shorts/proposals.json"
SCHEMA = "yap-studio/shorts-proposals@1"
SHORT_SCHEMA = "yap-studio/short@1"
UNMEASURED_FACES_WARNING = "faces not measured; the short is centred"
_MOMENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}\Z")
_PROJECT_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}\Z")


def _ending(text: str) -> str:
    """Ignore closing quotes and brackets when inspecting sentence punctuation."""
    return text.rstrip().rstrip("\"'\u201d\u2019\u00bb\u203a)]}")


def _sentence_end(word: CutWord) -> bool:
    """Recognize sentence punctuation before any closing quote or bracket."""
    return _ending(word.text).endswith((".", "!", "?"))


def _refusal(message: str, *, code: str, suggested_action: str) -> YapError:
    return YapError(
        message,
        error_type="shorts_refusal",
        code=code,
        suggested_action=suggested_action,
    )


def _sentence_groups(cut_words: CutWords) -> list[list[CutWord]]:
    """Partition cut words into contiguous sentence word groups."""
    words = cut_words.words
    if not words:
        return []
    groups: list[list[CutWord]] = []
    current: list[CutWord] = []
    last_index = len(words) - 1
    for index, word in enumerate(words):
        current.append(word)
        if _sentence_end(word) or index == last_index:
            groups.append(current)
            current = []
    return groups


def sentences(cut_words: CutWords) -> list[dict[str, Any]]:
    """Group cut words into sentences and list valid MIN_S..MAX_S window ends."""
    groups = _sentence_groups(cut_words)
    if not groups:
        return []
    min_s, max_s = MIN_S, MAX_S

    items: list[dict[str, Any]] = []
    spans: list[tuple[float, float]] = []
    previous_end: float | None = None
    for index, group in enumerate(groups, start=1):
        start = group[0].start
        end = group[-1].end
        duration = end - start
        confs = [word.conf for word in group if word.conf is not None]
        pause_before = max(0.0, start - previous_end) if previous_end is not None else 0.0
        items.append({
            "id": f"s{index}",
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "text": " ".join(word.text for word in group),
            "words": len(group),
            "words_per_s": round(len(group) / duration, 2) if duration > 0 else 0.0,
            "pause_before_s": round(pause_before, 3),
            "conf": round(sum(confs) / len(confs), 3) if confs else None,
            "first_word": group[0].id,
            "last_word": group[-1].id,
            "ends": [],
        })
        spans.append((start, end))
        previous_end = end

    for i, (start_i, _) in enumerate(spans):
        ends = [
            items[j]["id"]
            for j in range(i, len(spans))
            if min_s <= round(spans[j][1] - start_i, 6) <= max_s
        ]
        items[i]["ends"] = ends
    return items


def _instructions(count: int, quoted_dir: str) -> str:
    noun = "moment" if count == 1 else "moments"
    return (
        f"Pick {count} {noun} and add them to moments. Each must start on a strong first line "
        "and end on a complete thought: set from to a sentence id and to to one of that "
        "sentence's ends. Write hook as a curiosity line copied from words spoken inside the "
        "moment that fits two short lines, explain in reason why it works for a stranger "
        "scrolling, and set accepted to true for the ones to build. "
        f"Then run: yap-studio shorts {quoted_dir} --make"
    )


def _check_fresh_cut(root: Path, cut_words: CutWords, quoted_dir: str) -> None:
    takes = sorted(set(cut_words.words_sha256) | {
        word.id.split(":", 1)[0] for word in cut_words.words
    })
    for take in takes:
        words_path = root / f"ingest/{take}/words.json"
        try:
            payload = words_path.read_bytes()
        except OSError as exc:
            raise _refusal(
                f"Cut words reference missing ingest/{take}/words.json.",
                code="stale_cut",
                suggested_action=f"Re-run cut for this project: yap-studio cut {quoted_dir}.",
            ) from exc
        actual = hashlib.sha256(payload).hexdigest()
        if actual != cut_words.words_sha256.get(take):
            raise _refusal(
                f"Cut words do not match current ingest/{take}/words.json.",
                code="stale_cut",
                suggested_action=f"Re-run cut for this project: yap-studio cut {quoted_dir}.",
            )


def propose(project_dir: Path, *, count: int = 3, force: bool = False) -> dict[str, Any]:
    """Write shorts/proposals.json with sentence-aligned short windows."""
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 10:
        raise ValidationError("count", "choose an integer from 1 to 10")
    root = Path(project_dir).expanduser().resolve()
    quoted = shlex.quote(str(root))
    project_path = root / "project.json"
    if not project_path.is_file():
        raise _refusal(
            f"No project.json found in {root}.",
            code="cut_needed",
            suggested_action=f"Initialize and cut the project first: yap-studio cut {quoted}.",
        )
    project = load_project(paths.validate_input(project_path))
    cut_words_path = root / "cut/cut-words.json"
    if not cut_words_path.is_file():
        raise _refusal(
            f"No cut/cut-words.json found in {root}.",
            code="cut_needed",
            suggested_action=f"Run the cut stage first: yap-studio cut {quoted}.",
        )
    try:
        cut_bytes = paths.validate_input(cut_words_path).read_bytes()
        cut_data = json.loads(cut_bytes)
    except (OSError, ValueError, UnicodeError) as exc:
        raise ProjectFileError("cut/cut-words.json", "$", f"cannot read JSON: {exc}") from exc
    cut_words = cast(
        CutWords, parse_document("cut-words", cut_data, filename="cut/cut-words.json")
    )
    _check_fresh_cut(root, cut_words, quoted)
    items = sentences(cut_words)
    windows = sum(len(item["ends"]) for item in items)
    if windows == 0:
        raise _refusal(
            f"No sentence-aligned windows fit between {MIN_S:g} s and {MAX_S:g} s.",
            code="no_short_moments",
            suggested_action="Use a longer cut with at least one sentence window in range.",
        )
    proposals_path = root / PROPOSALS
    if (proposals_path.exists() or proposals_path.is_symlink()) and not force:
        error = OutputPathError(
            f"{PROPOSALS} already exists in {root}.",
            code="shorts_proposals_exist",
        )
        error.suggested_action = (
            f"Edit moments in {proposals_path} and run yap-studio shorts {quoted} --make, "
            "or pass --force to overwrite it."
        )
        raise error
    paths.validate_output_dir(proposals_path.parent)
    document = {
        "schema": SCHEMA,
        "parent": {
            "name": project.name,
            "shape": project.shape,
            "cut_words_sha256": hashlib.sha256(cut_bytes).hexdigest(),
        },
        "count": count,
        "limits": {"min_s": MIN_S, "max_s": MAX_S},
        "instructions": _instructions(count, quoted),
        "sentences": items,
        "moments": [],
    }
    paths.atomic_write_text(
        proposals_path,
        json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )
    return {
        "proposals": str(proposals_path),
        "count": count,
        "sentences": len(items),
        "windows": windows,
        "next": f"Edit moments in {proposals_path}, then run: yap-studio shorts {quoted} --make",
    }


def _json_dumps(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _is_contiguous_sublist(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    return any(
        haystack[index : index + width] == needle
        for index in range(len(haystack) - width + 1)
    )


def crop_x_from_faces(
    faces: FacesData | None,
    *,
    intervals: Sequence[tuple[float, float]],
    parent_shape: str,
    parent_crop_x: float,
    source_size: tuple[int, int] | None,
) -> tuple[float, str | None]:
    """Map parent cut face boxes in the given cut intervals to a vertical child crop_x."""
    if faces is None or faces.status != "measured":
        return 0.5, UNMEASURED_FACES_WARNING

    boxes: list[Box] = []
    for frame_index, frame_faces in enumerate(faces.frames):
        if not frame_faces:
            continue
        t = faces.time_at(frame_index)
        if any((t0 <= t < t1) if t1 > t0 else (t == t0) for t0, t1 in intervals):
            largest = max(frame_faces, key=lambda face: face.box.w * face.box.h)
            boxes.append(largest.box)

    if not boxes:
        return 0.5, UNMEASURED_FACES_WARNING
    if source_size is None or source_size[0] <= 0 or source_size[1] <= 0:
        return 0.5, UNMEASURED_FACES_WARNING

    parent_canvas = canvas(parent_shape)
    child_canvas = canvas("vertical")
    sw, sh = source_size
    scale = max(parent_canvas.width / sw, parent_canvas.height / sh)
    scaled_w = sw * scale
    offset = (scaled_w - parent_canvas.width) * parent_crop_x

    child_w = sw * max(child_canvas.width / sw, child_canvas.height / sh)
    if child_w <= child_canvas.width:
        return 0.5, None

    def to_child_x(cut_x: float) -> float:
        return ((offset + cut_x) / scaled_w) * child_w

    heads = [head_box(box) for box in boxes]
    union_left = min(to_child_x(head.x) for head in heads)
    union_right = max(to_child_x(head.x1) for head in heads)
    if union_right - union_left <= child_canvas.width:
        centre = (union_left + union_right) / 2.0
    else:
        centres = [to_child_x(box.x + box.w / 2.0) for box in boxes]
        centre = float(statistics.median(centres))

    raw_crop = (centre - child_canvas.width / 2.0) / (child_w - child_canvas.width)
    return round(max(0.0, min(1.0, raw_crop)), 4), None


@dataclass(frozen=True)
class _Moment:
    id: str
    from_id: str
    to_id: str
    from_idx: int
    to_idx: int
    raw_start: float
    raw_end: float
    start_s: float
    end_s: float
    hook: str
    reason: str
    accepted: bool
    words: tuple[CutWord, ...]


def _validate_moments(
    raw_moments: Any,
    *,
    cut_words: CutWords,
    parent_name: str,
    proposals_path: Path,
) -> list[_Moment]:
    if not isinstance(raw_moments, list):
        raise _refusal(
            f"{PROPOSALS}: moments must be a JSON array.",
            code="shorts_bad_moment",
            suggested_action=f"Fix moments in {proposals_path} and retry.",
        )

    groups = _sentence_groups(cut_words)
    sentence_items = sentences(cut_words)
    sentence_index = {item["id"]: idx for idx, item in enumerate(sentence_items)}
    min_s, max_s = MIN_S, MAX_S

    seen_ids: set[str] = set()
    validated: list[_Moment] = []
    for index, item in enumerate(raw_moments):
        if not isinstance(item, dict):
            raise _refusal(
                f"Moment #{index + 1} must be a JSON object.",
                code="shorts_bad_moment",
                suggested_action=f"Fix moment #{index + 1} in {proposals_path} and retry.",
            )
        mid = item.get("id")
        if not isinstance(mid, str) or _MOMENT_ID_RE.fullmatch(mid) is None:
            raise _refusal(
                f"Moment #{index + 1} ({mid!r}): id must match ^[a-z0-9][a-z0-9-]{{0,39}}$.",
                code="shorts_bad_moment",
                suggested_action=(
                    f"Give moment #{index + 1} a lowercase slug id in {proposals_path}."
                ),
            )
        if mid in seen_ids:
            raise _refusal(
                f"Moment {mid!r}: duplicate moment id.",
                code="shorts_bad_moment",
                suggested_action=f"Give each moment a unique id in {proposals_path}.",
            )
        seen_ids.add(mid)

        child_name = f"{parent_name}-{mid}"[:80]
        if _PROJECT_NAME_RE.fullmatch(child_name) is None:
            raise _refusal(
                f"Moment {mid!r}: child project name {child_name!r} is invalid.",
                code="shorts_bad_moment",
                suggested_action=f"Use a valid slug id for moment {mid!r} in {proposals_path}.",
            )

        accepted = item.get("accepted")
        if not isinstance(accepted, bool):
            raise _refusal(
                f"Moment {mid!r}: accepted must be true or false.",
                code="shorts_bad_moment",
                suggested_action=(
                    f"Set accepted to true or false for moment {mid!r} in {proposals_path}."
                ),
            )

        from_id = item.get("from")
        to_id = item.get("to")
        if not isinstance(from_id, str) or not isinstance(to_id, str):
            raise _refusal(
                f"Moment {mid!r}: from and to must be sentence ids.",
                code="shorts_bad_moment",
                suggested_action=f"Set valid sentence ids for from and to on moment {mid!r}.",
            )
        if from_id not in sentence_index:
            raise _refusal(
                f"Moment {mid!r}: unknown from sentence id {from_id!r}.",
                code="shorts_bad_moment",
                suggested_action=(
                    f"Pick from from sentences in {proposals_path} for moment {mid!r}."
                ),
            )
        if to_id not in sentence_index:
            raise _refusal(
                f"Moment {mid!r}: unknown to sentence id {to_id!r}.",
                code="shorts_bad_moment",
                suggested_action=f"Pick to from sentences in {proposals_path} for moment {mid!r}.",
            )
        from_idx = sentence_index[from_id]
        to_idx = sentence_index[to_id]
        if to_idx < from_idx:
            raise _refusal(
                f"Moment {mid!r}: to ({to_id}) is before from ({from_id}).",
                code="shorts_bad_moment",
                suggested_action=f"Choose a to sentence at or after {from_id} for moment {mid!r}.",
            )

        raw_start = groups[from_idx][0].start
        raw_end = groups[to_idx][-1].end
        duration = round(raw_end - raw_start, 6)
        if not (min_s <= duration <= max_s):
            raise _refusal(
                f"Moment {mid!r}: duration {duration:.1f} s is outside {min_s:g}..{max_s:g} s.",
                code="shorts_bad_moment",
                suggested_action=(
                    f"Set to to one of {from_id}'s ends in {proposals_path} for moment {mid!r}."
                ),
            )

        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise _refusal(
                f"Moment {mid!r}: reason must be a non-empty string.",
                code="shorts_bad_moment",
                suggested_action=f"Explain why moment {mid!r} works in {proposals_path}.",
            )

        raw_hook = item.get("hook")
        if not isinstance(raw_hook, str):
            raise _refusal(
                f"Moment {mid!r}: hook must be a string.",
                code="shorts_bad_moment",
                suggested_action=(
                    f"Write a short spoken hook for moment {mid!r} in {proposals_path}."
                ),
            )
        hook = raw_hook.strip()
        moment_words = tuple(word for group in groups[from_idx : to_idx + 1] for word in group)
        hook_norm = norm_words(hook)
        spoken_norm = norm_words(" ".join(word.text for word in moment_words))
        if not hook_norm or not _is_contiguous_sublist(hook_norm, spoken_norm):
            raise _refusal(
                f"Moment {mid!r}: hook must be a contiguous run of words spoken inside the moment.",
                code="shorts_bad_moment",
                suggested_action=(
                    f"Copy a short spoken phrase from sentences {from_id}..{to_id} "
                    f"into moment {mid!r}'s hook."
                ),
            )
        fit_text_hook(hook)

        validated.append(
            _Moment(
                id=mid,
                from_id=from_id,
                to_id=to_id,
                from_idx=from_idx,
                to_idx=to_idx,
                raw_start=raw_start,
                raw_end=raw_end,
                start_s=sentence_items[from_idx]["start_s"],
                end_s=sentence_items[to_idx]["end_s"],
                hook=hook,
                reason=reason.strip(),
                accepted=accepted,
                words=moment_words,
            )
        )

    accepted_moments = [moment for moment in validated if moment.accepted]
    if not accepted_moments:
        raise _refusal(
            f"No accepted moments in {PROPOSALS}.",
            code="shorts_no_moments",
            suggested_action=(
                f"Set accepted to true on at least one moment in {proposals_path}, then retry."
            ),
        )

    ordered = sorted(accepted_moments, key=lambda moment: (moment.from_idx, moment.raw_start))
    for left, right in zip(ordered, ordered[1:], strict=False):
        if left.to_idx >= right.from_idx or right.raw_start < left.raw_end:
            raise _refusal(
                f"Accepted moments {left.id!r} and {right.id!r} overlap.",
                code="shorts_bad_moment",
                suggested_action=(
                    f"Use non-overlapping sentence ranges or accept only one of "
                    f"{left.id!r} and {right.id!r} in {proposals_path}."
                ),
            )

    return accepted_moments


def _take_cut_intervals(
    cut_receipt: dict[str, Any] | None,
    moment_words: Sequence[CutWord],
    window: tuple[float, float],
) -> dict[str, list[tuple[float, float]]]:
    """Return each take's parent cut time intervals clipped to the moment window."""
    intervals: dict[str, list[tuple[float, float]]] = {}
    plan = cut_receipt.get("plan") if isinstance(cut_receipt, dict) else None
    pieces = plan.get("pieces") if isinstance(plan, dict) else None
    if isinstance(pieces, list) and pieces:
        try:
            fps = Fraction(str(plan.get("fps", "30/1")))
            for piece in pieces:
                take = piece["take"]
                p0 = float(Fraction(int(piece["out_f0"]), 1) / fps)
                p1 = float(Fraction(int(piece["out_f0"]) + int(piece["n_frames"]), 1) / fps)
                lo, hi = max(p0, window[0]), min(p1, window[1])
                if hi > lo:
                    intervals.setdefault(take, []).append((lo, hi))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            intervals = {}

    runs: list[tuple[str, list[CutWord]]] = []
    for word in moment_words:
        take = word.id.split(":", 1)[0]
        if runs and runs[-1][0] == take:
            runs[-1][1].append(word)
        else:
            runs.append((take, [word]))

    needed = {take for take, _ in runs}
    if needed <= set(intervals):
        return intervals

    fallback: dict[str, list[tuple[float, float]]] = {}
    if len(runs) == 1:
        fallback[runs[0][0]] = [window]
    else:
        for idx, (take, run) in enumerate(runs):
            lo = window[0] if idx == 0 else run[0].start
            hi = window[1] if idx == len(runs) - 1 else run[-1].end
            fallback.setdefault(take, []).append((lo, hi))
    for take in needed:
        if take not in intervals:
            intervals[take] = fallback[take]
    return intervals


def _build_child_segments(
    moment: _Moment,
    *,
    parent_edit_segs: dict[str, dict[str, Any]],
    seg_first_word: dict[str, CutWord],
    seg_last_word: dict[str, CutWord],
) -> list[dict[str, Any]]:
    """Group moment words by consecutive parent segment and trim only internal edges."""
    groups: list[tuple[str, list[CutWord]]] = []
    for word in moment.words:
        if groups and groups[-1][0] == word.segment:
            groups[-1][1].append(word)
        else:
            groups.append((word.segment, [word]))

    segments: list[dict[str, Any]] = []
    for seg_id, words in groups:
        raw_seg = parent_edit_segs[seg_id]
        from_anchor = (
            copy.deepcopy(raw_seg["from"])
            if words[0] == seg_first_word[seg_id]
            else {"word": words[0].id}
        )
        to_anchor = (
            copy.deepcopy(raw_seg["to"])
            if words[-1] == seg_last_word[seg_id]
            else {"word": words[-1].id}
        )
        segments.append({
            "id": raw_seg["id"],
            "take": raw_seg["take"],
            "from": from_anchor,
            "to": to_anchor,
        })
    return segments


def _segment_source_ranges(
    child_segments: Sequence[dict[str, Any]],
    source_words_by_take: dict[str, Words],
) -> dict[str, list[tuple[Fraction, Fraction]]]:
    """Compute each child segment's nominal source range, grouped by take."""
    ranges: dict[str, list[tuple[Fraction, Fraction]]] = {}
    for raw_seg in child_segments:
        take = raw_seg["take"]
        words = source_words_by_take[take]
        segment = Segment(
            id=raw_seg["id"],
            take=take,
            from_=parse_anchor(raw_seg["from"], edge="start"),
            to=parse_anchor(raw_seg["to"], edge="end"),
        )
        lo = nominal_edge(segment, segment.from_, words, start=True)
        hi = nominal_edge(segment, segment.to, words, start=False)
        if hi > lo:
            ranges.setdefault(take, []).append((lo, hi))
    return ranges


def _filter_removals(
    parent_removals_raw: dict[str, Any] | None,
    segment_ranges: dict[str, list[tuple[Fraction, Fraction]]],
) -> list[dict[str, Any]]:
    """Keep parent applied removals that intersect a child segment's source range."""
    if parent_removals_raw is None:
        return []
    kept: list[dict[str, Any]] = []
    for item in parent_removals_raw.get("removals", []):
        if item.get("status") != "applied":
            continue
        take_ranges = segment_ranges.get(item.get("take", ""))
        if not take_ranges:
            continue
        start = Fraction(str(item["start"]))
        end = Fraction(str(item["end"]))
        if any(start < hi and end > lo for lo, hi in take_ranges):
            kept.append(copy.deepcopy(item))
    return kept


def _select_voice_fixes(
    parent_fixes: Sequence[dict[str, Any]],
    segment_ranges: dict[str, list[tuple[Fraction, Fraction]]],
) -> list[dict[str, Any]]:
    """Select parent approved voice fixes whose source range intersects a child segment."""
    selected: list[dict[str, Any]] = []
    for fix in parent_fixes:
        take_ranges = segment_ranges.get(fix["take"])
        if not take_ranges:
            continue
        start = Fraction(str(fix["source"]["start_s"]))
        end = Fraction(str(fix["source"]["end_s"]))
        if any(start < hi and end > lo for lo, hi in take_ranges):
            selected.append(copy.deepcopy(fix))
    return selected


def _copy_voice_fixes(
    root: Path,
    child_dir: Path,
    selected_fixes: Sequence[dict[str, Any]],
    parent_consent: dict[str, Any] | None,
    quoted: str,
) -> None:
    """Carry selected approved voice fixes, audio files, and consent into a child project."""
    for fix in selected_fixes:
        for row in (fix["patch"], fix["clips"]["before"], fix["clips"]["after"]):
            # approved_fixes only checks patch; verify clip files before copying too.
            src = paths.validate_input(voice_model.checked_file(root, row))
            dst = voice_model.local_path(child_dir, row["path"])
            paths.validate_output_dir(dst.parent)
            with paths.atomic_output(dst) as staged:
                shutil.copyfile(src, staged)
    with project_lock(child_dir):
        if parent_consent is not None:
            voice_model.write(child_dir, "consent", copy.deepcopy(parent_consent))
        voice_model.write(
            child_dir,
            "fixes",
            {
                "schema": "yap-studio/voice-fixes@1",
                "fixes": [copy.deepcopy(fix) for fix in selected_fixes],
            },
        )
    expected_ids = [fix["id"] for fix in selected_fixes]
    try:
        actual_ids = [fix["id"] for fix in voice_store.approved_fixes(child_dir)]
    except voice_model.VoiceError as exc:
        ids = ", ".join(expected_ids)
        raise _refusal(
            f"Carried voice fixes ({ids}) failed verification in the short: {exc.message}",
            code="shorts_voice_fix",
            suggested_action=(
                f"Check voice/fixes.json and voice/consent.json in {quoted} and retry."
            ),
        ) from exc
    if actual_ids != expected_ids:
        ids = ", ".join(expected_ids)
        got = ", ".join(actual_ids) if actual_ids else "none"
        raise _refusal(
            f"Carried voice fixes ({ids}) did not stay approved in the short (got {got}).",
            code="shorts_voice_fix",
            suggested_action=(
                f"Check voice/fixes.json and voice/consent.json in {quoted} and retry."
            ),
        )


def _child_ingest_manifest(
    parent_manifest: dict[str, Any],
    used_takes: Sequence[str],
    child_take_paths: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Rewrite parent ingest/ingest.json for the child's used takes without media copies."""
    used_set = set(used_takes)
    manifest = copy.deepcopy(parent_manifest)
    manifest.pop("next", None)
    manifest["orphans"] = []
    takes_out: list[dict[str, Any]] = []
    for item in parent_manifest.get("takes", []):
        take_id = item.get("id")
        if take_id not in used_set:
            continue
        entry = copy.deepcopy(item)
        entry["path"] = child_take_paths[take_id]
        entry.pop("copy", None)
        takes_out.append(entry)
    manifest["takes"] = takes_out
    if "warnings" in parent_manifest:
        manifest["warnings"] = [
            warning
            for warning in parent_manifest.get("warnings", [])
            if isinstance(warning, str) and warning.split(":", 1)[0] in used_set
        ]
    untranscribed = [
        {"take": item["id"], **span}
        for item in takes_out
        for span in item.get("speech_check", {}).get("untranscribed", [])
    ]
    return manifest, untranscribed


def _abs_from_parent(root: Path, value: str) -> str:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return str(candidate.resolve())


def _parent_generated_music(root: Path, quoted: str) -> str:
    """Return the parent's verified cached ElevenLabs track or refuse before creating shorts."""
    music_receipt = read_receipt(root / "music")
    elevenlabs = (
        music_receipt.get("elevenlabs")
        if music_receipt is not None and music_receipt.get("status") == "verified"
        else None
    )
    request_sha = elevenlabs.get("request_sha256") if isinstance(elevenlabs, dict) else None
    output_sha = elevenlabs.get("output_sha256") if isinstance(elevenlabs, dict) else None
    if (
        isinstance(request_sha, str)
        and re.fullmatch(r"[0-9a-f]{64}", request_sha)
        and isinstance(output_sha, str)
        and re.fullmatch(r"[0-9a-f]{64}", output_sha)
    ):
        track = root / ".yap/cache/music" / f"{request_sha}.mp3"
        if track.is_file():
            resolved = paths.validate_input(track)
            if receipt.sha256_file(resolved) == output_sha:
                return str(resolved)
    raise _refusal(
        "The long video's generated music is not finished, so a short would buy a new track.",
        code="shorts_music_choice",
        suggested_action=(
            f"Run yap-studio music {quoted} on the long video first, or set music.mode to "
            f'"file" or "none" in its project.json, then run '
            f"yap-studio shorts {quoted} --make again."
        ),
    )


def _existing_crop_x(child_dir: Path) -> dict[str, float]:
    project_path = child_dir / "project.json"
    if not project_path.is_file():
        return {}
    try:
        project = load_project(project_path)
    except (OSError, ValueError, YapError):
        return {}
    return {take.id: take.crop_x for take in project.takes}


def make(project_dir: Path, *, detector: Any = None) -> dict[str, Any]:
    """Create vertical child projects under DIR/shorts/<id>/ for accepted proposals."""
    with paths.operation():
        root = Path(project_dir).expanduser().resolve()
        quoted = shlex.quote(str(root))
        proposals_path = root / PROPOSALS
        if not proposals_path.is_file():
            raise _refusal(
                f"No {PROPOSALS} found in {root}.",
                code="shorts_proposals_missing",
                suggested_action=f"Propose short windows first: yap-studio shorts {quoted}.",
            )
        try:
            proposals_doc = json.loads(paths.validate_input(proposals_path).read_bytes())
        except (OSError, ValueError, UnicodeError) as exc:
            raise ProjectFileError(PROPOSALS, "$", f"cannot read JSON: {exc}") from exc
        if not isinstance(proposals_doc, dict) or proposals_doc.get("schema") != SCHEMA:
            raise _refusal(
                f"{PROPOSALS} is not a valid {SCHEMA} document.",
                code="shorts_bad_moment",
                suggested_action=f"Regenerate proposals: yap-studio shorts {quoted} --force.",
            )

        project_path = root / "project.json"
        if not project_path.is_file():
            raise _refusal(
                f"No project.json found in {root}.",
                code="shorts_parent_changed",
                suggested_action=(
                    f"Restore project.json, re-cut, and run yap-studio shorts {quoted} --force."
                ),
            )
        paths.validate_input(project_path)
        parent_context = ProjectContext(root)
        parent_project = parent_context.project
        parent_raw = parent_context.json("project.json")

        cut_words_path = root / "cut/cut-words.json"
        if not cut_words_path.is_file():
            raise _refusal(
                f"No cut/cut-words.json found in {root}.",
                code="shorts_parent_changed",
                suggested_action=(
                    f"Re-run cut and regenerate proposals: yap-studio shorts {quoted} --force."
                ),
            )
        try:
            cut_bytes = paths.validate_input(cut_words_path).read_bytes()
            cut_data = json.loads(cut_bytes)
        except (OSError, ValueError, UnicodeError) as exc:
            raise ProjectFileError("cut/cut-words.json", "$", f"cannot read JSON: {exc}") from exc

        actual_cut_sha = hashlib.sha256(cut_bytes).hexdigest()
        parent_meta = proposals_doc.get("parent")
        if (
            not isinstance(parent_meta, dict)
            or parent_meta.get("cut_words_sha256") != actual_cut_sha
        ):
            raise _refusal(
                "Parent cut/cut-words.json changed since proposals were written.",
                code="shorts_parent_changed",
                suggested_action=f"Regenerate proposals: yap-studio shorts {quoted} --force.",
            )
        cut_words = cast(
            CutWords, parse_document("cut-words", cut_data, filename="cut/cut-words.json")
        )
        try:
            _check_fresh_cut(root, cut_words, quoted)
        except YapError as exc:
            if exc.code == "stale_cut":
                raise _refusal(
                    exc.message,
                    code="shorts_parent_changed",
                    suggested_action=(
                        f"Re-run cut if needed, then regenerate proposals: "
                        f"yap-studio shorts {quoted} --force."
                    ),
                ) from exc
            raise

        cut_spec = next(spec for spec in STAGES if spec.name == "cut")
        cut_state = _stage_state(ProjectContext(root), cut_spec, {"ingest": "done"})
        if cut_state["state"] != "done":
            raise _refusal(
                f"Parent cut is {cut_state['state']}: {cut_state['reason']}.",
                code="shorts_parent_changed",
                suggested_action=(
                    f"Re-run cut, then regenerate proposals: "
                    f"yap-studio cut {quoted}, then yap-studio shorts {quoted} --force."
                ),
            )

        accepted_moments = _validate_moments(
            proposals_doc.get("moments"),
            cut_words=cut_words,
            parent_name=parent_project.name,
            proposals_path=proposals_path,
        )

        # Determine which children need to be built before loading build-only parent assets.
        pending_moments = [
            moment
            for moment in accepted_moments
            if not ((root / "shorts" / moment.id).is_dir()
                    and not (root / "shorts" / moment.id).is_symlink())
        ]

        parent_edit_segs: dict[str, dict[str, Any]] = {}
        seg_first_word: dict[str, CutWord] = {}
        seg_last_word: dict[str, CutWord] = {}
        parent_ingest_outputs: dict[str, list[str]] = {}
        parent_manifest: dict[str, Any] | None = None
        parent_removals_raw: dict[str, Any] | None = None
        parent_voice_fixes: list[dict[str, Any]] = []
        parent_voice_consent: dict[str, Any] | None = None
        parent_cut_receipt: dict[str, Any] | None = None
        child_style_doc: dict[str, Any] = {}
        style_rel = ""
        resolved_grade_color: str | None = None
        parent_faces: FacesData | None = None
        source_words_by_take: dict[str, Words] = {}
        probed_sizes: dict[str, tuple[int, int]] = {}
        parent_takes_by_id = {take.id: take for take in parent_project.takes}
        generated_music_file: str | None = None

        if pending_moments:
            edit_path = root / "edit.json"
            if not edit_path.is_file():
                raise _refusal(
                    f"No edit.json found in {root}.",
                    code="shorts_parent_changed",
                    suggested_action=(
                        f"Restore edit.json, re-run cut, and run "
                        f"yap-studio shorts {quoted} --force."
                    ),
                )
            try:
                parent_edit_raw = json.loads(paths.validate_input(edit_path).read_bytes())
            except (OSError, ValueError, UnicodeError) as exc:
                raise ProjectFileError("edit.json", "$", f"cannot read JSON: {exc}") from exc
            cast(Edit, parse_document("edit", parent_edit_raw, filename="edit.json"))
            parent_edit_segs = {seg["id"]: seg for seg in parent_edit_raw["segments"]}

            for word in cut_words.words:
                if word.segment not in seg_first_word:
                    seg_first_word[word.segment] = word
                seg_last_word[word.segment] = word

            all_needed_takes: set[str] = set()
            for moment in pending_moments:
                for word in moment.words:
                    if word.segment not in parent_edit_segs:
                        raise _refusal(
                            f"Parent edit.json no longer contains segment {word.segment!r}.",
                            code="shorts_parent_changed",
                            suggested_action=(
                                f"Re-run cut and regenerate proposals: "
                                f"yap-studio shorts {quoted} --force."
                            ),
                        )
                    all_needed_takes.add(parent_edit_segs[word.segment]["take"])

            parent_ingest_receipt = read_receipt(root / "ingest")
            if parent_ingest_receipt is None:
                raise _refusal(
                    f"No verified ingest/receipt.json found in {root}.",
                    code="shorts_parent_changed",
                    suggested_action=(
                        f"Run ingest and cut on {quoted}, then run "
                        f"yap-studio shorts {quoted} --force."
                    ),
                )
            receipt_output_paths(root, parent_ingest_receipt)
            for take_id in sorted(all_needed_takes):
                prefix = f"ingest/{take_id}/"
                prev_prefix = f"ingest/{take_id}/previous/"
                rels = [
                    output["path"]
                    for output in parent_ingest_receipt.get("outputs", [])
                    if isinstance(output, dict)
                    and isinstance(output.get("path"), str)
                    and output["path"].startswith(prefix)
                    and not output["path"].startswith(prev_prefix)
                ]
                words_rel = f"ingest/{take_id}/words.json"
                if words_rel not in rels or not (root / words_rel).is_file():
                    raise _refusal(
                        f"Parent ingest receipt is missing {words_rel}.",
                        code="shorts_parent_changed",
                        suggested_action=(
                            f"Re-run ingest and cut on {quoted}, then run "
                            f"yap-studio shorts {quoted} --force."
                        ),
                    )
                parent_ingest_outputs[take_id] = rels
                words_doc = cast(
                    Words,
                    parse_document(
                        "words",
                        json.loads(paths.validate_input(root / words_rel).read_bytes()),
                        filename=words_rel,
                    ),
                )
                source_words_by_take[take_id] = words_doc

            manifest_path = root / "ingest/ingest.json"
            if manifest_path.is_file():
                parent_manifest = json.loads(paths.validate_input(manifest_path).read_bytes())

            removals_path = root / "removals.json"
            if removals_path.is_file():
                parent_removals_raw = json.loads(paths.validate_input(removals_path).read_bytes())
                parse_document("removals", parent_removals_raw, filename="removals.json")

            parent_voice_fixes = voice_store.approved_fixes(root)
            if parent_voice_fixes:
                parent_voice_consent = voice_model.read(root, "consent", optional=True)

            if (root / "cut/receipt.json").is_file():
                parent_cut_receipt = read_receipt(root / "cut")

            parent_music = parent_raw.get("music")
            if isinstance(parent_music, dict) and parent_music.get("mode") == "elevenlabs":
                generated_music_file = _parent_generated_music(root, quoted)

            parent_resolved_style = parent_context.render_style()
            assert parent_context._style_path is not None
            base_style_path = parent_context._style_path
            raw_style = json.loads(base_style_path.read_bytes())
            existing_hook = raw_style.get("hook") if isinstance(raw_style.get("hook"), dict) else {}
            child_style_doc = {
                **raw_style,
                "hook": {**existing_hook, "style": "text_hook", "answered": True},
            }
            resolve_style_data(child_style_doc)
            style_rel = f"styles/{_slug(base_style_path.stem, limit=64)}.json"

            raw_grade = parent_raw.get("grade")
            if isinstance(raw_grade, dict) and "sample" in raw_grade:
                grade_spec = resolve_grade(
                    parent_resolved_style.data,
                    parent_project.grade,
                    cut=root / "cut/cut.mp4",
                )
                resolved_grade_color = grade_spec.color

            if parent_project.shape == "horizontal":
                cut_video = root / "cut/cut.mp4"
                if cut_video.is_file():
                    parent_faces = cut_faces(root, cut_video, detector=detector)
                else:
                    parent_faces = None

        children: list[dict[str, Any]] = []
        for moment in accepted_moments:
            child_dir = root / "shorts" / moment.id
            if child_dir.is_dir() and not child_dir.is_symlink():
                children.append({
                    "id": moment.id,
                    "dir": str(child_dir),
                    "state": "exists",
                    "start_s": moment.start_s,
                    "end_s": moment.end_s,
                    "crop_x": _existing_crop_x(child_dir),
                    "warnings": [],
                })
                continue

            child_segments = _build_child_segments(
                moment,
                parent_edit_segs=parent_edit_segs,
                seg_first_word=seg_first_word,
                seg_last_word=seg_last_word,
            )
            used_take_set = {seg["take"] for seg in child_segments}
            used_takes = [take.id for take in parent_project.takes if take.id in used_take_set]

            child_take_paths: dict[str, str] = {}
            crop_x_map: dict[str, float] = {}
            warnings: list[str] = []
            take_intervals = _take_cut_intervals(
                parent_cut_receipt, moment.words, (moment.raw_start, moment.raw_end)
            )

            for take_id in used_takes:
                parent_take = parent_takes_by_id[take_id]
                resolved_take = paths.validate_input(parent_context.take_path(take_id))
                child_take_paths[take_id] = str(resolved_take)
                if parent_project.shape == "vertical":
                    crop_x_map[take_id] = parent_take.crop_x
                else:
                    source_size: tuple[int, int] | None = None
                    if parent_faces is not None and parent_faces.status == "measured":
                        if take_id not in probed_sizes:
                            info = ffmpeg.probe(resolved_take)
                            assert info.width is not None and info.height is not None
                            probed_sizes[take_id] = (info.width, info.height)
                        source_size = probed_sizes[take_id]
                    value, warning = crop_x_from_faces(
                        parent_faces,
                        intervals=take_intervals.get(take_id, []),
                        parent_shape=parent_project.shape,
                        parent_crop_x=parent_take.crop_x,
                        source_size=source_size,
                    )
                    crop_x_map[take_id] = value
                    if warning and warning not in warnings:
                        warnings.append(warning)

            child_project_doc = copy.deepcopy(parent_raw)
            child_project_doc["name"] = f"{parent_project.name}-{moment.id}"[:80]
            child_project_doc["shape"] = "vertical"
            child_project_doc["style"] = style_rel
            # Text hook sits above the Shorts safe area; "none" keeps default TikTok/Reels checks.
            if child_project_doc.get("platform") == "youtube":
                child_project_doc["platform"] = "none"
            creator = child_project_doc.get("creator")
            if isinstance(creator, str) and creator:
                child_project_doc["creator"] = _abs_from_parent(root, creator)
            music = child_project_doc.get("music")
            if generated_music_file is not None and isinstance(music, dict):
                child_project_doc["music"] = {
                    **music,
                    "mode": "file",
                    "file": generated_music_file,
                }
            elif isinstance(music, dict) and isinstance(music.get("file"), str) and music["file"]:
                child_project_doc["music"] = {
                    **music,
                    "file": _abs_from_parent(root, music["file"]),
                }
            if (
                resolved_grade_color is not None
                and isinstance(child_project_doc.get("grade"), dict)
            ):
                child_grade = {
                    key: val for key, val in child_project_doc["grade"].items() if key != "sample"
                }
                child_grade["color"] = resolved_grade_color
                child_project_doc["grade"] = child_grade

            child_takes_entries: list[dict[str, Any]] = []
            for take_id in used_takes:
                parent_take = parent_takes_by_id[take_id]
                entry: dict[str, Any] = {
                    "id": take_id,
                    "path": child_take_paths[take_id],
                    "crop_x": crop_x_map[take_id],
                }
                if parent_take.audio_stream is not None:
                    entry["audio_stream"] = parent_take.audio_stream
                if parent_take.voiceover:
                    entry["voiceover"] = True
                child_takes_entries.append(entry)
            child_project_doc["takes"] = child_takes_entries
            parse_document("project", child_project_doc, filename="project.json")

            segment_ranges = _segment_source_ranges(child_segments, source_words_by_take)
            kept_removals = _filter_removals(parent_removals_raw, segment_ranges)
            selected_voice_fixes = _select_voice_fixes(parent_voice_fixes, segment_ranges)
            removals_doc = (
                {"schema": "yap-studio/removals@1", "removals": kept_removals}
                if kept_removals
                else None
            )
            if removals_doc is not None:
                parse_document("removals", removals_doc, filename="removals.json")

            text_hook_doc = {
                "schema": "yap-studio/text-hook@1",
                "ideas": [],
                "chosen": moment.hook,
                "source": "typed",
            }
            parse_document("text-hook", text_hook_doc, filename="plans/text-hook.json")

            short_doc = {
                "schema": SHORT_SCHEMA,
                "parent": "../..",
                "parent_name": parent_project.name,
                "moment": {
                    "id": moment.id,
                    "from": moment.from_id,
                    "to": moment.to_id,
                    "start_s": moment.start_s,
                    "end_s": moment.end_s,
                    "hook": moment.hook,
                    "reason": moment.reason,
                },
                "parent_cut_words_sha256": actual_cut_sha,
            }

            created_dir = False
            try:
                paths.validate_output_dir(root / "shorts")
                try:
                    child_dir.mkdir()
                except FileExistsError as exc:
                    paths.validate_output_dir(child_dir)
                    raise _refusal(
                        f"shorts/{moment.id} was created by another run while this one "
                        "was working.",
                        code="shorts_child_exists",
                        suggested_action=(
                            "Wait for the other run to finish, then run "
                            f"yap-studio shorts {quoted} --make again."
                        ),
                    ) from exc
                created_dir = True
                paths.validate_output_dir(child_dir)

                with project_lock(child_dir):
                    paths.atomic_write_text(child_dir / style_rel, _json_dumps(child_style_doc))
                    write_json_cas(child_dir / "project.json", child_project_doc, base_sha256=None)

                with StageRun(child_dir, "ingest") as stage_run:
                    work_root = paths.validate_output_dir(child_dir / ".yap/work")
                    with tempfile.TemporaryDirectory(prefix="shorts-ingest-", dir=work_root) as raw:
                        work = Path(raw)
                        staged_outputs: list[tuple[Path, Path]] = []
                        for take_id in used_takes:
                            for rel in parent_ingest_outputs[take_id]:
                                staged = work / rel
                                staged.parent.mkdir(parents=True, exist_ok=True)
                                staged.write_bytes((root / rel).read_bytes())
                                staged_outputs.append((child_dir / rel, staged))
                        untranscribed: list[dict[str, Any]] = []
                        if parent_manifest is not None:
                            child_manifest, untranscribed = _child_ingest_manifest(
                                parent_manifest, used_takes, child_take_paths
                            )
                            staged_manifest = work / "ingest/ingest.json"
                            staged_manifest.parent.mkdir(parents=True, exist_ok=True)
                            staged_manifest.write_text(
                                _json_dumps(child_manifest), encoding="utf-8"
                            )
                            staged_outputs.append(
                                (child_dir / "ingest/ingest.json", staged_manifest)
                            )
                        for target, staged in staged_outputs:
                            stage_run.replace_output(target, staged)
                    child_ingest_inputs = ingest_inputs(ProjectContext(child_dir))
                    for input_name, input_sha in child_ingest_inputs.items():
                        stage_run.record_inputs(input_name, input_sha)
                    stage_run.finish(
                        asserts=[
                            {"id": "take_hashes", "pass": True},
                            {"id": "source_clock", "pass": True},
                            {"id": "speech_covered", "pass": not untranscribed},
                        ],
                        extra={"orphans": [], "untranscribed": untranscribed},
                    )

                child_words_sha = {
                    take_id: hashlib.sha256(
                        (child_dir / f"ingest/{take_id}/words.json").read_bytes()
                    ).hexdigest()
                    for take_id in used_takes
                }
                child_edit_doc = {
                    "schema": "yap-studio/edit@1",
                    "words_sha256": child_words_sha,
                    "segments": child_segments,
                }
                parse_document("edit", child_edit_doc, filename="edit.json")
                paths.atomic_write_text(child_dir / "edit.json", _json_dumps(child_edit_doc))
                if removals_doc is not None:
                    paths.atomic_write_text(child_dir / "removals.json", _json_dumps(removals_doc))
                if selected_voice_fixes:
                    _copy_voice_fixes(
                        root,
                        child_dir,
                        selected_voice_fixes,
                        parent_voice_consent,
                        quoted,
                    )
                paths.atomic_write_text(
                    child_dir / "plans/text-hook.json", _json_dumps(text_hook_doc)
                )
                paths.atomic_write_text(child_dir / "short.json", _json_dumps(short_doc))
            except BaseException:
                if created_dir:
                    shutil.rmtree(child_dir, ignore_errors=True)
                raise

            children.append({
                "id": moment.id,
                "dir": str(child_dir),
                "state": "created",
                "start_s": moment.start_s,
                "end_s": moment.end_s,
                "crop_x": crop_x_map,
                "warnings": warnings,
            })

        return {
            "children": children,
            "next": [f"yap-studio run {shlex.quote(child['dir'])}" for child in children],
        }
