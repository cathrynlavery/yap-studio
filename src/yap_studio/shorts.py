"""Propose sentence-aligned vertical short windows from a project's cut words."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path
from typing import Any, cast

from yap_studio import paths
from yap_studio.errors import OutputPathError, ValidationError, YapError
from yap_studio.project.model import (
    CutWord,
    CutWords,
    ProjectFileError,
    load_project,
    parse_document,
)

MIN_S = 30.0
MAX_S = 60.0
PROPOSALS = "shorts/proposals.json"
SCHEMA = "yap-studio/shorts-proposals@1"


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


def sentences(cut_words: CutWords) -> list[dict[str, Any]]:
    """Group cut words into sentences and list valid MIN_S..MAX_S window ends."""
    words = cut_words.words
    if not words:
        return []
    min_s, max_s = MIN_S, MAX_S
    groups: list[list[CutWord]] = []
    current: list[CutWord] = []
    last_index = len(words) - 1
    for index, word in enumerate(words):
        current.append(word)
        if _sentence_end(word) or index == last_index:
            groups.append(current)
            current = []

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
