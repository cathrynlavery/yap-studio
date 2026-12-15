"""Compute deterministic plain-words change summaries between saved versions."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, cast

from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.feedback.moments import map_moment
from yap_studio.feedback.versions import (
    VersionManifest,
    _snapshot_json,
    load_versions,
    version_cut_words,
)
from yap_studio.project.model import CutWord, CutWords, Removal, Removals, parse_document
from yap_studio.review.model import frame_at
from yap_studio.text_hook import TEXT_HOOK_ID

if TYPE_CHECKING:
    from yap_studio.review.series import Series
    from yap_studio.review.store import ReviewStore

_WORD_CHANGE_KINDS = frozenset({"cut", "moved", "added", "replaced", "filler", "restored"})
_FILLER_KINDS = ("filler", "stutter", "restart")
_FILLER_LABELS = {
    "filler": ("filler", "fillers"),
    "stutter": ("stutter", "stutters"),
    "restart": ("restart", "restarts"),
}
_ELEMENT_KINDS = {
    "title": "title",
    "chapter": "chapter",
    "graphic": "card",
    "insert": "B-roll clip",
    "overlay": "overlay",
    "background": "background",
    "zoom": "zoom",
    "transition": "transition",
    "sound": "sound",
    "music_level": "music level",
    "caption_gap": "caption gap",
    "moment": "moment",
    "webcam": "webcam",
}
_TIMING_KEYS = frozenset({"start", "end", "hold_s"})
_STYLE_SECTIONS = {
    "captions": "Captions",
    "hook": "Text hook",
    "graphics": "Cards",
    "moves": "Zooms and cuts",
    "music": "Music",
    "grade": "Colour grade",
}
_MIX_LABELS = (
    ("cut", "cut"),
    ("captions", "captions"),
    ("graphics", "graphics"),
    ("style", "style"),
    ("text_hook", "text hook"),
    ("music", "music"),
    ("grade", "grade"),
)


@dataclass(frozen=True)
class _Block:
    words: tuple[CutWord, ...]
    old_start: int
    new_start: int

    @property
    def weight(self) -> int:
        return len(self.words)


def _change(
    kind: str,
    text: str,
    *,
    words: list[list[str | None]] | None = None,
    element: str | None = None,
    section: str | None = None,
) -> dict:
    return {
        "kind": kind,
        "text": text,
        "words": [] if words is None else words,
        "element": element,
        "section": section,
    }


def _checked_json(manifest: VersionManifest, entry: dict) -> object:
    path = manifest.path / entry["file"]
    try:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise InputError(str(path), "snapshot changed after it was saved")
        return json.loads(data)
    except (OSError, UnicodeError, ValueError) as exc:
        raise InputError(str(path), "cannot read valid JSON snapshot") from exc


def _removals(manifest: VersionManifest) -> tuple[Removal, ...]:
    if manifest.snapshots.get("removals") is None:
        return ()
    return cast(
        Removals,
        parse_document("removals", cast(dict, _snapshot_json(manifest, "removals"))),
    ).removals


def _word_key(word: CutWord) -> tuple[str, str]:
    return (word.id, word.segment)


def _word_pair(word: CutWord) -> list[str | None]:
    return [word.id, word.segment]


def _word_snippet(words: list[CutWord] | tuple[CutWord, ...], limit: int = 6) -> str:
    text = " ".join(word.text for word in words[:limit])
    return f"{text}…" if len(words) > limit else text


def _take_of(word_id: str) -> str:
    return word_id.split(":", 1)[0]


def _removal_kind_for(word: CutWord, removals: list[Removal]) -> str | None:
    take = _take_of(word.id)
    for removal in removals:
        if removal.take == take and word.id in removal.words:
            return removal.kind
    return None


def _runs(indices: list[int]) -> list[list[int]]:
    if not indices:
        return []
    groups = [[indices[0]]]
    for index in indices[1:]:
        if index == groups[-1][-1] + 1:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def _moved_changes(
    old_words: tuple[CutWord, ...], new_words: tuple[CutWord, ...],
) -> list[dict]:
    old_keys = {_word_key(word) for word in old_words}
    new_pos = {_word_key(word): index for index, word in enumerate(new_words)}
    common = old_keys & set(new_pos)
    if not common:
        return []
    old_common = [word for word in old_words if _word_key(word) in common]
    new_common = [word for word in new_words if _word_key(word) in common]
    old_rank = {_word_key(word): index for index, word in enumerate(old_common)}

    blocks: list[_Block] = []
    start = 0
    for index in range(1, len(new_common) + 1):
        contiguous = (
            index < len(new_common)
            and old_rank[_word_key(new_common[index])]
            == old_rank[_word_key(new_common[index - 1])] + 1
        )
        if not contiguous:
            chunk = tuple(new_common[start:index])
            blocks.append(_Block(chunk, old_rank[_word_key(chunk[0])], start))
            start = index

    if len(blocks) <= 1:
        return []

    # Heaviest order-preserving chain of blocks; ties prefer the chain starting earlier in parent.
    weights: list[int] = []
    first_old: list[int] = []
    previous: list[int] = []
    for i, block in enumerate(blocks):
        best_weight = block.weight
        best_first = block.old_start
        best_prev = -1
        for j in range(i):
            if blocks[j].old_start < block.old_start:
                cand_weight = weights[j] + block.weight
                if (cand_weight, -first_old[j]) > (best_weight, -best_first):
                    best_weight = cand_weight
                    best_first = first_old[j]
                    best_prev = j
        weights.append(best_weight)
        first_old.append(best_first)
        previous.append(best_prev)

    end_index = max(range(len(blocks)), key=lambda i: (weights[i], -first_old[i]))
    kept_indices: set[int] = set()
    cursor = end_index
    while cursor != -1:
        kept_indices.add(cursor)
        cursor = previous[cursor]
    kept_blocks = [blocks[i] for i in sorted(kept_indices)]

    changes = []
    for index, block in enumerate(blocks):
        if index in kept_indices:
            continue
        snippet = _word_snippet(block.words)
        if new_pos[_word_key(block.words[0])] == 0:
            direction = "to the start"
        elif block.new_start < block.old_start:
            direction = "earlier"
        elif block.new_start > block.old_start:
            direction = "later"
        else:
            old_before = sum(
                item.weight for item in kept_blocks if item.old_start < block.old_start
            )
            new_before = sum(
                item.weight for item in kept_blocks if item.new_start < block.new_start
            )
            direction = "earlier" if new_before < old_before else "later"
        changes.append(_change(
            "moved",
            f'Moved "{snippet}" {direction}',
            words=[_word_pair(word) for word in block.words],
        ))
    return changes


def _format_filler_line(prefix: str, kind: str, words: list[CutWord]) -> str:
    singular, plural = _FILLER_LABELS[kind]
    label = singular if len(words) == 1 else plural
    quoted = ", ".join(f'"{word.text}"' for word in words[:4])
    if len(words) > 4:
        quoted = f"{quoted}, …"
    return f"{prefix} {len(words)} {label}: {quoted}"


def _word_and_removal_changes(old: VersionManifest, new: VersionManifest) -> list[dict]:
    old_words = version_cut_words(old).words
    new_words = version_cut_words(new).words
    old_removals = _removals(old)
    new_removals = _removals(new)

    old_applied = {item.id: item for item in old_removals if item.status == "applied"}
    new_applied = {item.id: item for item in new_removals if item.status == "applied"}
    added_fillers = [
        item for item in new_removals
        if item.status == "applied"
        and item.id not in old_applied
        and item.kind in _FILLER_KINDS
    ]
    dropped_fillers = [
        item for item in old_removals
        if item.status == "applied"
        and item.id not in new_applied
        and item.kind in _FILLER_KINDS
    ]

    old_by_key = {_word_key(word): word for word in old_words}
    new_keys = {_word_key(word) for word in new_words}

    cut_indices: list[int] = []
    removed_by_kind: dict[str, list[CutWord]] = {kind: [] for kind in _FILLER_KINDS}
    for index, word in enumerate(old_words):
        if _word_key(word) in new_keys:
            continue
        matched = _removal_kind_for(word, added_fillers)
        if matched is not None:
            removed_by_kind[matched].append(word)
        else:
            cut_indices.append(index)

    added_indices: list[int] = []
    replaced_indices: list[int] = []
    restored_by_kind: dict[str, list[CutWord]] = {kind: [] for kind in _FILLER_KINDS}
    for index, word in enumerate(new_words):
        old_word = old_by_key.get(_word_key(word))
        if old_word is not None:
            if old_word.text != word.text:
                replaced_indices.append(index)
            continue
        matched = _removal_kind_for(word, dropped_fillers)
        if matched is not None:
            restored_by_kind[matched].append(word)
        else:
            added_indices.append(index)

    changes: list[dict] = []
    for group in _runs(cut_indices):
        chunk = [old_words[i] for i in group]
        changes.append(_change(
            "cut",
            f'Cut "{_word_snippet(chunk)}"',
            words=[_word_pair(word) for word in chunk],
        ))

    changes.extend(_moved_changes(old_words, new_words))

    for group in _runs(added_indices):
        chunk = [new_words[i] for i in group]
        lo = max(0, group[0] - 1)
        hi = min(len(new_words), group[-1] + 2)
        changes.append(_change(
            "added",
            f'Added "{_word_snippet(chunk)}"',
            words=[_word_pair(word) for word in new_words[lo:hi]],
        ))

    for group in _runs(replaced_indices):
        new_chunk = [new_words[i] for i in group]
        old_chunk = [old_by_key[_word_key(word)] for word in new_chunk]
        changes.append(_change(
            "replaced",
            f'Replaced "{_word_snippet(old_chunk)}" with "{_word_snippet(new_chunk)}"',
            words=[_word_pair(word) for word in new_chunk],
        ))

    for kind in _FILLER_KINDS:
        items = removed_by_kind[kind]
        if items:
            changes.append(_change(
                "filler",
                _format_filler_line("Removed", kind, items),
                words=[_word_pair(word) for word in items],
            ))

    for kind in _FILLER_KINDS:
        items = restored_by_kind[kind]
        if items:
            changes.append(_change(
                "restored",
                _format_filler_line("Put back", kind, items),
                words=[_word_pair(word) for word in items],
            ))

    old_silences = {
        item.id for item in old_removals if item.status == "applied" and item.kind == "silence"
    }
    new_silences = {
        item.id for item in new_removals if item.status == "applied" and item.kind == "silence"
    }
    tightened = len(new_silences - old_silences)
    if tightened:
        noun = "pause" if tightened == 1 else "pauses"
        changes.append(_change("pauses", f"Tightened {tightened} {noun}"))
    put_back = len(old_silences - new_silences)
    if put_back:
        noun = "pause" if put_back == 1 else "pauses"
        changes.append(_change("pauses", f"Put back {put_back} {noun}"))

    return changes


def _timeline_elements(manifest: VersionManifest) -> dict[tuple[str, str], dict]:
    timeline = manifest.snapshots.get("timeline")
    if timeline is None:
        return {}
    elements: dict[tuple[str, str], dict] = {}
    for lane in sorted(timeline["lanes"]):
        entry = timeline["lanes"][lane]
        data = _checked_json(manifest, entry)
        if not isinstance(data, dict) or not isinstance(data.get("elements"), list):
            raise InputError(str(manifest.path / entry["file"]), "invalid timeline snapshot")
        for item in data["elements"]:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                elements[(lane, item["id"])] = item
    return elements


def _element_kind_name(kind: str) -> str:
    return _ELEMENT_KINDS.get(kind, kind.replace("_", " "))


def _element_label(item: dict) -> str | None:
    kind = item.get("kind")
    if kind == "title":
        lines = item.get("lines")
        if isinstance(lines, list):
            text = " ".join(
                line.strip() for line in lines if isinstance(line, str) and line.strip()
            )
            return text or None
    elif kind == "chapter":
        title = item.get("title")
        if isinstance(title, str) and title.strip():
            return title.strip()
    elif kind == "sound":
        sound = item.get("sound")
        if isinstance(sound, str) and sound.strip():
            return sound.strip()
    elif kind in {"insert", "overlay", "background"}:
        media = item.get("media")
        raw = media if isinstance(media, str) else (
            media.get("path") or media.get("file") if isinstance(media, dict) else None
        )
        if isinstance(raw, str) and raw.strip():
            return Path(raw).name
    elif kind == "graphic":
        template = item.get("template")
        if isinstance(template, str) and template.strip():
            return template.strip()
    return None


def _element_desc(item: dict) -> str:
    kind_name = _element_kind_name(str(item.get("kind", "")))
    label = _element_label(item)
    return f'{kind_name} "{label}"' if label else kind_name


def _anchor_words(item: dict) -> list[list[str | None]]:
    start = item.get("start")
    if isinstance(start, dict) and isinstance(start.get("word"), str):
        segment = start.get("segment")
        return [[start["word"], segment if isinstance(segment, str) else None]]
    return []


def _element_changes(old: VersionManifest, new: VersionManifest) -> list[dict]:
    old_elements = _timeline_elements(old)
    new_elements = _timeline_elements(new)
    lanes = sorted({lane for lane, _ in old_elements} | {lane for lane, _ in new_elements})
    ordered_keys: list[tuple[str, str]] = []
    for lane in lanes:
        for key in new_elements:
            if key[0] == lane:
                ordered_keys.append(key)
        for key in old_elements:
            if key[0] == lane and key not in new_elements:
                ordered_keys.append(key)

    changes: list[dict] = []
    for key in ordered_keys:
        lane, elem_id = key
        ref = f"{lane}/{elem_id}"
        old_item = old_elements.get(key)
        new_item = new_elements.get(key)
        if old_item is None and new_item is not None:
            changes.append(_change(
                "element",
                f"Added {_element_desc(new_item)}",
                words=_anchor_words(new_item),
                element=ref,
            ))
        elif new_item is None and old_item is not None:
            changes.append(_change(
                "element",
                f"Removed {_element_desc(old_item)}",
                words=_anchor_words(old_item),
                element=ref,
            ))
        elif old_item is not None and new_item is not None and old_item != new_item:
            kind = new_item.get("kind")
            old_label = _element_label(old_item)
            new_label = _element_label(new_item)
            if (
                old_item.get("kind") == kind
                and kind in {"title", "chapter"}
                and old_label != new_label
                and old_label
                and new_label
            ):
                text = f'Changed {_element_kind_name(str(kind))} "{old_label}" to "{new_label}"'
            elif (
                {k: v for k, v in old_item.items() if k not in _TIMING_KEYS}
                == {k: v for k, v in new_item.items() if k not in _TIMING_KEYS}
            ):
                text = f"Retimed {_element_desc(new_item)}"
            else:
                text = f"Restyled {_element_desc(new_item)}"
            changes.append(_change(
                "element",
                text,
                words=_anchor_words(new_item),
                element=ref,
            ))
    return changes


def _text_snippet(text: str, limit: int = 80) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def _active_text_hook(manifest: VersionManifest) -> str | None:
    hook = manifest.snapshots.get("text_hook")
    if isinstance(hook, dict) and hook.get("kind") == "text_hook":
        chosen = hook.get("chosen")
        if isinstance(chosen, str) and chosen.strip():
            return " ".join(chosen.split())
    return None


def _text_hook_changes(old: VersionManifest, new: VersionManifest) -> list[dict]:
    if "text_hook" not in old.snapshots or "text_hook" not in new.snapshots:
        return []
    old_chosen = _active_text_hook(old)
    new_chosen = _active_text_hook(new)
    element = f"agent/{TEXT_HOOK_ID}"
    changes: list[dict] = []
    if old_chosen != new_chosen:
        if old_chosen is not None and new_chosen is not None:
            text = (
                f'Changed the text hook from "{_text_snippet(old_chosen)}" '
                f'to "{_text_snippet(new_chosen)}"'
            )
        elif new_chosen is not None:
            text = f'Added the text hook "{_text_snippet(new_chosen)}"'
        else:
            assert old_chosen is not None
            text = f'Removed the text hook "{_text_snippet(old_chosen)}"'
        changes.append(_change("text_hook", text, element=element, section="text"))
    if old_chosen is not None and new_chosen is not None:
        old_whole = bool(old.snapshots["text_hook"].get("whole_video"))
        new_whole = bool(new.snapshots["text_hook"].get("whole_video"))
        if old_whole != new_whole:
            timing = (
                "Text hook now stays on for the whole video"
                if new_whole
                else "Text hook now shows only at the opening"
            )
            changes.append(_change("text_hook", timing, element=element, section="timing"))
    return changes


def _style_ref_name(ref: str) -> str:
    return ref[7:] if ref.startswith("preset:") else Path(ref).name


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _format_style_value(value: object) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ", ".join(_format_style_value(item) for item in value) if value else "none"
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _style_changes(old: VersionManifest, new: VersionManifest) -> list[dict]:
    old_style = old.snapshots.get("style")
    new_style = new.snapshots.get("style")
    if old_style is None or new_style is None:
        return []
    if old_style["file"] is None or new_style["file"] is None:
        if old_style["ref"] == new_style["ref"]:
            return []
        old_name = _style_ref_name(old_style["ref"])
        new_name = _style_ref_name(new_style["ref"])
        return [_change("style", f'Style "{old_name}" → "{new_name}"')]

    old_data = _checked_json(old, old_style)
    new_data = _checked_json(new, new_style)
    if not isinstance(old_data, dict):
        raise InputError(str(old.path / old_style["file"]), "style snapshot must be a JSON object")
    if not isinstance(new_data, dict):
        raise InputError(str(new.path / new_style["file"]), "style snapshot must be a JSON object")

    section_keys = [
        key for key in _STYLE_SECTIONS
        if isinstance(old_data.get(key), dict) or isinstance(new_data.get(key), dict)
    ]
    section_keys.extend(sorted(
        key for key in (set(old_data) | set(new_data))
        if key not in _STYLE_SECTIONS
        and (isinstance(old_data.get(key), dict) or isinstance(new_data.get(key), dict))
    ))

    changes: list[dict] = []
    for section in section_keys:
        old_section = old_data.get(section) if isinstance(old_data.get(section), dict) else {}
        new_section = new_data.get(section) if isinstance(new_data.get(section), dict) else {}
        changed_keys = sorted(
            key for key in (set(old_section) | set(new_section))
            if old_section.get(key) != new_section.get(key)
        )
        if not changed_keys:
            continue
        label = _STYLE_SECTIONS.get(section, section)
        if (
            changed_keys == ["size_px"]
            and _is_number(old_section.get("size_px"))
            and _is_number(new_section.get("size_px"))
        ):
            before = old_section["size_px"]
            after = new_section["size_px"]
            word = "larger" if after > before else "smaller"
            text = f"{label} {word} ({before} → {after} px)"
        else:
            parts = []
            for key in changed_keys[:3]:
                suffix = " px" if key.endswith("_px") else ""
                name = (key[:-3] if suffix else key).replace("_", " ")
                before_txt = _format_style_value(old_section.get(key))
                after_txt = _format_style_value(new_section.get(key))
                parts.append(f"{name} {before_txt} → {after_txt}{suffix}")
            summary = ", ".join(parts)
            if len(changed_keys) > 3:
                summary = f"{summary}, +{len(changed_keys) - 3} more"
            text = f"{label}: {summary}"
        changes.append(_change("style", text, section=section))
    return changes


def _effective_music(music: dict) -> tuple[str | None, ...]:
    mode = music.get("mode")
    music_file = music.get("file")
    if mode == "elevenlabs":
        return ("elevenlabs", music.get("description"))
    if mode == "file" or (mode == "auto" and music_file):
        return ("file", music_file, music.get("sha256"))
    return ("none",)


def _music_change_text(music: dict, effective: tuple[str | None, ...]) -> str:
    if effective[0] == "none":
        return "Removed the music"
    music_file = music.get("file")
    has_file = isinstance(music_file, str) and bool(music_file.strip())
    name = Path(music_file).stem if has_file else ""
    if not name:
        description = music.get("description")
        name = description.strip() if isinstance(description, str) else ""
    if name:
        return f'Changed the music to "{name}"'
    return "Changed the music"


def _render_setting_changes(old: VersionManifest, new: VersionManifest) -> list[dict]:
    changes: list[dict] = []
    if "music" in old.snapshots and "music" in new.snapshots:
        old_music = old.snapshots["music"]
        new_music = new.snapshots["music"]
        if isinstance(old_music, dict) and isinstance(new_music, dict):
            new_effective = _effective_music(new_music)
            if _effective_music(old_music) != new_effective:
                changes.append(_change("music", _music_change_text(new_music, new_effective)))
    if "grade" in old.snapshots and "grade" in new.snapshots:
        if old.snapshots["grade"] != new.snapshots["grade"]:
            changes.append(_change("grade", "Changed the colour grade"))
    return changes


def _taste_changes(old: VersionManifest, new: VersionManifest) -> list[dict]:
    old_taste = old.snapshots.get("taste")
    new_taste = new.snapshots.get("taste")
    if old_taste is None or new_taste is None:
        return []
    old_ids = set(old_taste["applied"])
    new_ids = set(new_taste["applied"])
    added = len(new_ids - old_ids)
    dropped = len(old_ids - new_ids)
    if not added and not dropped:
        return []
    parts = []
    if added:
        parts.append(f"{added} added")
    if dropped:
        parts.append(f"{dropped} dropped")
    return [_change("taste", f"Taste rules: {', '.join(parts)}")]


def _blur_box_key(entry: dict) -> tuple[str, float, float, tuple[int, ...]]:
    return (
        entry["id"],
        float(entry["start_s"]),
        float(entry["end_s"]),
        tuple(entry["box"]),
    )


def _screen_blur_changes(old: VersionManifest, new: VersionManifest) -> list[dict]:
    old_blur = old.snapshots.get("screen_blur")
    new_blur = new.snapshots.get("screen_blur")
    if old_blur is None and new_blur is None:
        return []
    empty: dict[str, list] = {"added": [], "dropped": []}
    old_blur = empty if old_blur is None else old_blur
    new_blur = empty if new_blur is None else new_blur
    old_added = {_blur_box_key(entry) for entry in old_blur["added"]}
    new_added = {_blur_box_key(entry) for entry in new_blur["added"]}
    old_dropped = set(old_blur["dropped"])
    new_dropped = set(new_blur["dropped"])
    added = len(new_added - old_added) + len(old_dropped - new_dropped)
    dropped = len(old_added - new_added) + len(new_dropped - old_dropped)
    if not added and not dropped:
        return []
    parts = []
    if added:
        parts.append(f"{added} added")
    if dropped:
        parts.append(f"{dropped} dropped")
    return [_change("screen_blur", f"Blur boxes: {', '.join(parts)}")]


def _format_seconds(value: int | float) -> str:
    num = float(value)
    if round(num, 1) == num:
        return f"{num:.1f} s"
    return f"{num:.2f}".rstrip("0") + " s"


def _end_hold_changes(old: VersionManifest, new: VersionManifest) -> list[dict]:
    old_edit = _snapshot_json(old, "edit")
    new_edit = _snapshot_json(new, "edit")
    if not isinstance(old_edit, dict):
        raise InputError(str(old.path / old.snapshots["edit"]["file"]), "invalid edit snapshot")
    if not isinstance(new_edit, dict):
        raise InputError(str(new.path / new.snapshots["edit"]["file"]), "invalid edit snapshot")
    old_hold = old_edit.get("end_hold_s")
    new_hold = new_edit.get("end_hold_s")
    if old_hold == new_hold:
        return []
    before = "default" if old_hold is None else _format_seconds(old_hold)
    after = "default" if new_hold is None else _format_seconds(new_hold)
    return [_change("end_hold", f"End hold {before} → {after}")]


def _caption_words(layout: dict) -> tuple[list[str], list[dict]]:
    words, ids = [], []
    captions = layout.get("captions")
    if not isinstance(captions, list):
        return [], []
    for caption in captions:
        if not isinstance(caption, dict) or not isinstance(caption.get("words"), list):
            return [], []
        for word in caption["words"]:
            if (not isinstance(word, dict) or not isinstance(word.get("text"), str)
                    or not isinstance(word.get("source_ids"), list) or not word["source_ids"]
                    or not all(isinstance(i, str) and i for i in word["source_ids"])
                    or not _is_number(word.get("start_s")) or not _is_number(word.get("end_s"))
                    or not 0 <= word["start_s"] < word["end_s"]):
                return [], []
            words.append(word)
            ids.extend(word["source_ids"])
    return ids, words


_CAPTION_EDGES = ".,!?;: "


def _caption_corrections(old: dict, new: dict) -> list[dict]:
    ids, before = _caption_words(old)
    new_ids, after = _caption_words(new)
    if not ids or ids != new_ids or len(set(ids)) != len(ids):
        return []
    # Compare the smallest runs with identical source boundaries, independent of line wraps.
    changes = []
    old_ends = {w["source_ids"][-1]: i for i, w in enumerate(before, 1)}
    old_start = new_start = 0
    for new_end, word in enumerate(after, 1):
        old_end = old_ends.get(word["source_ids"][-1])
        if old_end is None:
            continue
        original = before[old_start:old_end]
        left = " ".join(w["text"] for w in original).strip(_CAPTION_EDGES)
        right = " ".join(w["text"] for w in after[new_start:new_end]).strip(_CAPTION_EDGES)
        if left and right and left != right:
            changes.append({
                **_change("spelling", f"{left} → {right}",
                          words=[[s, None] for w in original for s in w["source_ids"]]),
                "before": left, "after": right, "time_s": after[new_start]["start_s"],
                "end_s": word["end_s"],
            })
        old_start, new_start = old_end, new_end
    return changes


def _caption_layout_changes(
    old: VersionManifest, new: VersionManifest, prior_changes: list[dict],
) -> list[dict]:
    if old.snapshots.get("caption_layout") is None or new.snapshots.get("caption_layout") is None:
        return []
    old_layout = _snapshot_json(old, "caption_layout")
    new_layout = _snapshot_json(new, "caption_layout")
    if not isinstance(old_layout, dict) or not isinstance(new_layout, dict):
        raise InputError(str(new.path), "invalid caption_layout snapshot")
    if any(item["kind"] in _WORD_CHANGE_KINDS for item in prior_changes):
        return []
    if corrections := _caption_corrections(old_layout, new_layout):
        return corrections
    if old_layout.get("caption_phrases") != new_layout.get("caption_phrases"):
        return [_change("captions", "Caption lines regrouped")]
    return []


def _length_changes(old: VersionManifest, new: VersionManifest) -> list[dict]:
    old_dur = float(old.media["duration_s"])
    new_dur = float(new.media["duration_s"])
    fps = Fraction(new.media["fps"])
    delta = new_dur - old_dur
    if abs(delta) <= float(Fraction(1, 2) / fps):
        return []
    direction = "longer" if delta > 0 else "shorter"
    diff_s = abs(delta)
    if diff_s < 0.05:
        text = f"{diff_s:.2f} s {direction} ({old_dur:.2f} s → {new_dur:.2f} s)"
    else:
        text = f"{diff_s:.1f} s {direction} ({old_dur:.1f} s → {new_dur:.1f} s)"
    return [_change("length", text)]


def _mixed_changes(new: VersionManifest) -> list[dict]:
    if not new.mixed:
        return []
    parts = [f"{label} from {new.mixed[key]}" for key, label in _MIX_LABELS if key in new.mixed]
    if not parts:
        return []
    return [_change("mixed", f"Mixed: {', '.join(parts)}")]


def diff_versions(old: VersionManifest, new: VersionManifest) -> list[dict]:
    """Return a deterministic list of plain-words changes from old to new."""
    changes: list[dict] = []
    changes.extend(_mixed_changes(new))
    changes.extend(_word_and_removal_changes(old, new))
    changes.extend(_element_changes(old, new))
    changes.extend(_text_hook_changes(old, new))
    changes.extend(_style_changes(old, new))
    changes.extend(_render_setting_changes(old, new))
    changes.extend(_taste_changes(old, new))
    changes.extend(_screen_blur_changes(old, new))
    changes.extend(_end_hold_changes(old, new))
    if old.media["source"] == "cut/cut.mp4" and new.media["source"].startswith("final/"):
        changes.append(_change("render", "First full video with captions and graphics"))
    changes.extend(_caption_layout_changes(old, new, changes))
    changes.extend(_length_changes(old, new))
    return changes


def _changes_between(old: VersionManifest, new: VersionManifest) -> list[dict]:
    if old.id != new.parent or new.changes is None:
        return diff_versions(old, new)
    # Older versions cached every phrase replacement as a reflow.
    if any(c["kind"] == "captions" for c in new.changes):
        captions = _caption_layout_changes(old, new, new.changes)
        if captions:
            return [c for c in new.changes if c["kind"] != "captions"] + captions
    return new.changes


_VERSION_ID = re.compile(r"v([1-9][0-9]*)\Z")
_UNLINKED_KINDS = frozenset({"length", "pauses", "mixed"})
_SEGMENT_LINK_KINDS = frozenset({"cut", "added", "restored"})
_WHOLE_VIDEO_LINK_KINDS = frozenset(
    {"style", "render", "taste", "screen_blur", "text_hook", "music", "grade"}
)
_UNACTED_STATUSES = frozenset({"declined", "needs_clarification"})


@dataclass
class _CandidateNote:
    version: str | None
    id: str
    text: str
    words: set[tuple[str, str | None]] = field(default_factory=set)
    segments: set[str] = field(default_factory=set)
    layer_ids: set[str] = field(default_factory=set)
    caption_style: bool = False
    whole_video: bool = False
    spelling: tuple[str, str, float] | None = None
    caption_word: str | None = None

    def to_ref(self) -> dict:
        return {"version": self.version, "id": self.id, "text": self.text}


def _validate_version_id(value: str, parameter: str) -> str:
    if not isinstance(value, str) or _VERSION_ID.fullmatch(value) is None:
        raise ValidationError(parameter, "must be v followed by a positive integer")
    return value


def _note_text(text: str, limit: int = 80) -> str:
    first = (text.strip().splitlines() or [""])[0].strip()
    if len(first) <= limit:
        return first
    return first[: limit - 1].rstrip() + "…"


def _load_batches(project_dir: Path) -> list[dict]:
    from yap_studio.feedback.batch import batch_ids, load_batch

    return [load_batch(project_dir, batch_id) for batch_id in batch_ids(project_dir)]


def _load_series(
    versions: tuple[VersionManifest, ...], store: ReviewStore | None,
) -> Series | None:
    if store is None or not versions:
        return None
    try:
        return store.series(versions[0].media["sha256"])
    except InputError as exc:
        if exc.reason != "series does not exist":
            raise
        return None


def _add_word_dict(target: set[tuple[str, str | None]], word: object) -> None:
    if not isinstance(word, dict):
        return
    word_id = word.get("id")
    if not isinstance(word_id, str) or not word_id:
        return
    segment = word.get("segment")
    target.add((word_id, segment if isinstance(segment, str) and segment else None))


def _parent_for_batch(
    batch: dict,
    by_id: dict[str, VersionManifest],
    fallback: VersionManifest,
) -> VersionManifest:
    base = batch.get("base_version")
    if isinstance(base, str) and base in by_id:
        return by_id[base]
    resulting = batch.get("resulting_version")
    if isinstance(resulting, str) and resulting in by_id:
        parent_id = by_id[resulting].parent
        if parent_id is not None and parent_id in by_id:
            return by_id[parent_id]
    return fallback


def _populate_from_item(
    note: _CandidateNote,
    item: dict,
    *,
    answered: bool = True,
    parent_manifest: VersionManifest,
    get_cut_words: Callable[[VersionManifest], CutWords],
) -> None:
    comment = item.get("comment") if isinstance(item.get("comment"), dict) else {}
    location = item.get("location") if isinstance(item.get("location"), dict) else None
    request = item.get("request") if item.get("request") is not None else comment.get("request")

    if comment.get("target") == "caption" and request is None:
        note.caption_style = True
    if (answered and item.get("disposition") == "applied" and location
            and isinstance(request, dict) and request.get("type") == "spelling"
            and isinstance(request.get("from"), str) and isinstance(request.get("to"), str)
            and _is_number(location.get("start_s")) and _is_number(location.get("end_s"))
            and any(isinstance(op, dict) and op.get("op") == "word_fix"
                    and op.get("from") == request.get("from") and op.get("to") == request.get("to")
                    for op in item.get("operations") or ())):
        note.spelling = (request["from"], request["to"],
                         (location["start_s"] + location["end_s"]) / 2)
    if isinstance(request, dict) and request.get("type") == "caption_fix":
        _caption_fix_note(note, request, comment.get("start_s"))

    if location is not None:
        status = location.get("status")
        if status == "whole_video":
            note.whole_video = True
        else:
            for word in location.get("words") or ():
                _add_word_dict(note.words, word)
            if status == "silence":
                _add_word_dict(note.words, location.get("before"))
                _add_word_dict(note.words, location.get("after"))
            for layer in location.get("layers") or ():
                if isinstance(layer, dict) and isinstance(layer.get("id"), str) and layer["id"]:
                    note.layer_ids.add(layer["id"])

    if isinstance(request, dict) and request.get("type") == "cut":
        for word in request.get("words") or ():
            _add_word_dict(note.words, word)

    for op in item.get("operations") or ():
        if not isinstance(op, dict):
            continue
        op_kind = op.get("kind")
        op_seg = op.get("segment")
        segment = op_seg if isinstance(op_seg, str) and op_seg else None
        if segment is not None:
            note.segments.add(segment)
            if op_kind == "remove":
                for cut_word in get_cut_words(parent_manifest).words:
                    if cut_word.segment == segment:
                        note.words.add((cut_word.id, cut_word.segment))
        for anchor_key in ("from", "to"):
            anchor = op.get(anchor_key)
            if not isinstance(anchor, dict):
                continue
            w_id = anchor.get("word")
            w_seg = anchor.get("segment")
            a_seg = w_seg if isinstance(w_seg, str) and w_seg else None
            if isinstance(w_id, str) and w_id:
                note.words.add((w_id, a_seg))
            if anchor_key == "from" and a_seg is not None:
                note.segments.add(a_seg)
        op_word = op.get("word")
        if isinstance(op_word, str) and op_word:
            note.words.add((op_word, segment))
        range_id = op.get("range")
        if (
            range_id is None
            and op_kind == "restore"
            and isinstance(request, dict)
            and request.get("type") == "restore"
        ):
            range_id = request.get("range")
        if isinstance(range_id, str) and "." in range_id:
            prefix = range_id.rsplit(".", 1)[0]
            if prefix:
                note.segments.add(prefix)
        if (
            isinstance(op_kind, str)
            and op_kind.startswith("broll_")
            and isinstance(op.get("element"), str)
            and op["element"]
        ):
            note.layer_ids.add(op["element"])


def _latest_reply_status(
    series: Series | None, target_version: int,
) -> dict[tuple[str | None, str], str]:
    if series is None:
        return {}
    latest: dict[tuple[str | None, str], tuple[int, str]] = {}
    for reply in series.replies:
        if reply.version > target_version:
            continue
        key: tuple[str | None, str] = (f"v{reply.comment_version}", reply.comment_id)
        prev = latest.get(key)
        if prev is None or reply.version > prev[0]:
            latest[key] = (reply.version, reply.status)
    return {key: status for key, (_, status) in latest.items()}


def _caption_fix_note(note: _CandidateNote, request: dict, start: object) -> None:
    if _is_number(start) and all(isinstance(request.get(k), str) for k in ("word", "from", "to")):
        note.caption_word = request["word"]
        note.spelling = (request["from"], request["to"], cast(float, start))


def _candidate_notes(
    from_manifest: VersionManifest,
    to_manifest: VersionManifest,
    versions: tuple[VersionManifest, ...],
    batches: list[dict],
    series: Series | None,
    store: ReviewStore | None,
    get_cut_words: Callable[[VersionManifest], CutWords],
) -> list[_CandidateNote]:
    by_id = {manifest.id: manifest for manifest in versions}
    target_versions = [
        manifest for manifest in versions
        if from_manifest.number < manifest.number <= to_manifest.number
    ]
    target_ids = {manifest.id for manifest in target_versions}
    target_numbers = {manifest.number for manifest in target_versions}
    parent_ids = {
        manifest.parent for manifest in target_versions if manifest.parent is not None
    }
    batches_by_id = {batch["id"]: batch for batch in batches}
    latest_replies = _latest_reply_status(series, to_manifest.number)

    candidates: dict[tuple[str | None, str], _CandidateNote] = {}
    batched: set[tuple[str | None, str]] = set()

    for batch in batches:
        resulting = batch.get("resulting_version")
        matches_batch = (
            resulting in target_ids
            or (resulting is None and batch.get("base_version") in parent_ids)
        )
        if not matches_batch:
            continue
        parent_manifest = _parent_for_batch(batch, by_id, from_manifest)
        for item in batch.get("items") or ():
            comment = item.get("comment") if isinstance(item.get("comment"), dict) else {}
            if comment.get("kind") != "fix":
                continue
            note_id = comment.get("id")
            if not isinstance(note_id, str) or not note_id:
                continue
            note_version = comment.get("version")
            key = (note_version, note_id)
            batched.add(key)
            if item.get("disposition") in _UNACTED_STATUSES:
                continue
            if latest_replies.get(key) in _UNACTED_STATUSES:
                continue
            note = candidates.get(key)
            if note is None:
                note = _CandidateNote(
                    version=note_version,
                    id=note_id,
                    text=_note_text(str(comment.get("text") or "")),
                )
                candidates[key] = note
            _populate_from_item(
                note, item, parent_manifest=parent_manifest, get_cut_words=get_cut_words,
                answered=resulting in target_ids or latest_replies.get(key) == "changed",
            )

    if series is not None:
        for reply in series.replies:
            if reply.status != "changed" or reply.version not in target_numbers:
                continue
            note_version = f"v{reply.comment_version}"
            key = (note_version, reply.comment_id)
            if latest_replies.get(key) in _UNACTED_STATUSES:
                continue
            note = candidates.get(key)
            if note is None:
                batch_id = (
                    reply.evidence.get("batch")
                    if isinstance(reply.evidence, dict)
                    else None
                )
                batch = batches_by_id.get(batch_id) if isinstance(batch_id, str) else None
                item = None
                if batch is not None:
                    item = next(
                        (
                            entry for entry in batch.get("items") or ()
                            if isinstance(entry.get("comment"), dict)
                            and (entry["comment"].get("version"), entry["comment"].get("id"))
                            == key
                        ),
                        None,
                    )
                if item is not None and batch is not None:
                    comment = item["comment"]
                    note = _CandidateNote(
                        version=note_version,
                        id=reply.comment_id,
                        text=_note_text(str(comment.get("text") or "")),
                    )
                    candidates[key] = note
                    _populate_from_item(
                        note,
                        item,
                        parent_manifest=_parent_for_batch(batch, by_id, from_manifest),
                        get_cut_words=get_cut_words,
                    )
                elif store is not None and 1 <= reply.comment_version <= len(versions):
                    source_sha = versions[reply.comment_version - 1].media["sha256"]
                    stored_comment = next(
                        (c for c in store.comments(source_sha) if c.id == reply.comment_id),
                        None,
                    )
                    if stored_comment is not None:
                        note = _CandidateNote(
                            version=note_version,
                            id=reply.comment_id,
                            text=_note_text(stored_comment.text),
                            caption_style=(
                                stored_comment.target == "caption"
                                and stored_comment.request is None
                            ),
                            whole_video=stored_comment.target == "video",
                        )
                        if (
                            isinstance(stored_comment.request, dict)
                            and stored_comment.request.get("type") == "cut"
                        ):
                            for word in stored_comment.request.get("words") or ():
                                _add_word_dict(note.words, word)
                        candidates[key] = note
            if note is not None and isinstance(reply.evidence, dict):
                change_ev = reply.evidence.get("change")
                if isinstance(change_ev, dict):
                    for side in ("before", "after"):
                        for word in change_ev.get(side) or ():
                            _add_word_dict(note.words, word)

    # Fix caption writes the project and review note immediately, even without a batch.
    if store is not None:
        for source in versions:
            if source.id not in parent_ids or not source.snapshots.get("caption_layout"):
                continue
            for saved in store.comments(source.media["sha256"]):
                if not saved.request or saved.request.get("type") != "caption_fix":
                    continue
                key = (source.id, saved.id)
                if key in batched or latest_replies.get(key) in _UNACTED_STATUSES:
                    continue
                note = candidates.setdefault(
                    key, _CandidateNote(source.id, saved.id, _note_text(saved.text)),
                )
                _caption_fix_note(note, saved.request, saved.start_s)

    for note in candidates.values():
        if not note.spelling:
            continue
        left, right, at = note.spelling
        note.spelling = None
        if note.version not in by_id:
            continue
        source = by_id[note.version]
        original = get_cut_words(source)
        if note.caption_word is not None:
            # Caption layouts store milliseconds. The player saves the containing frame.
            fps = Fraction(source.media["fps"])
            starts = [w.start for w in original.words if w.id == note.caption_word
                      and frame_at(round(w.start, 3), fps) == round(at * fps)]
            if len(starts) != 1:
                continue
            at = starts[0]
        mapped = map_moment(original, get_cut_words(to_manifest), at)
        if mapped.status in {"mapped", "moved"} and mapped.target:
            if note.caption_word is not None and mapped.target.id != note.caption_word:
                continue
            moment = round(mapped.time_s, 3) if note.caption_word else mapped.time_s
            note.spelling = (left.strip(_CAPTION_EDGES), right.strip(_CAPTION_EDGES), moment)
    return list(candidates.values())


def _words_overlap(
    change_words: list[tuple[str, str | None]],
    note_words: set[tuple[str, str | None]],
) -> bool:
    if not change_words or not note_words:
        return False
    note_ids = {word_id for word_id, _ in note_words}
    any_segment_ids = {word_id for word_id, seg in note_words if seg is None}
    for word_id, seg in change_words:
        if word_id not in note_ids:
            continue
        if seg is None or word_id in any_segment_ids or (word_id, seg) in note_words:
            return True
    return False


def _change_words(change: dict) -> list[tuple[str, str | None]]:
    pairs: list[tuple[str, str | None]] = []
    for raw in change.get("words") or ():
        if isinstance(raw, (list, tuple)) and len(raw) == 2 and isinstance(raw[0], str):
            seg = raw[1] if isinstance(raw[1], str) else None
            pairs.append((raw[0], seg))
    return pairs


_ChangeScope = tuple[object, object, object]


def _change_scope(change: dict) -> _ChangeScope:
    return (change.get("kind"), change.get("element"), change.get("section"))


def _change_matches_note(change: dict, note: _CandidateNote) -> bool:
    kind = change.get("kind")
    if kind in _UNLINKED_KINDS:
        return False
    words = _change_words(change)
    if kind == "spelling":
        if not note.spelling:
            return False
        if note.caption_word is not None:
            if words != [(note.caption_word, None)]:
                return False
        elif not _words_overlap(words, note.words):
            return False
        left, right, at = note.spelling
        return (change.get("before") == left and change.get("after") == right
                and _is_number(change.get("time_s")) and _is_number(change.get("end_s"))
                and change.get("time_s", 0) <= at < change.get("end_s", 0))
    if _words_overlap(words, note.words):
        return True
    if kind in _SEGMENT_LINK_KINDS and any(
        seg is not None and seg in note.segments for _, seg in words
    ):
        return True
    if kind in {"element", "text_hook"}:
        element = change.get("element")
        if isinstance(element, str) and "/" in element:
            elem_id = element.split("/", 1)[1]
            if elem_id in note.layer_ids:
                return True
    if kind == "style" and change.get("section") == "captions":
        return note.caption_style
    if kind in _WHOLE_VIDEO_LINK_KINDS:
        return note.whole_video
    return False


def _link_changes(
    raw_changes: list[dict],
    notes: list[_CandidateNote],
    *,
    from_manifest: VersionManifest | None = None,
    to_manifest: VersionManifest | None = None,
    by_id: dict[str, VersionManifest] | None = None,
    get_cut_words: Callable[[VersionManifest], CutWords] | None = None,
) -> list[dict]:
    since_by_version: dict[
        str, dict[_ChangeScope, list[tuple[dict, set[tuple[str, str | None]]]]]
    ] = {}
    word_keys_by_version: dict[str, set[tuple[str, str]]] = {}
    load_cut_words = get_cut_words if get_cut_words is not None else _make_cut_words_loader()

    def version_word_keys(manifest: VersionManifest) -> set[tuple[str, str]]:
        keys = word_keys_by_version.get(manifest.id)
        if keys is None:
            keys = {_word_key(word) for word in load_cut_words(manifest).words}
            word_keys_by_version[manifest.id] = keys
        return keys

    def own_words(change: dict, older: VersionManifest) -> set[tuple[str, str | None]]:
        words = _change_words(change)
        if change.get("kind") != "added":
            return set(words)
        older_keys = version_word_keys(older)
        return {pair for pair in words if pair not in older_keys}

    def note_allows_change(note: _CandidateNote, change: dict) -> bool:
        if (
            from_manifest is None
            or to_manifest is None
            or by_id is None
            or from_manifest.id == to_manifest.parent
            or note.version is None
        ):
            return True
        note_manifest = by_id.get(note.version)
        if note_manifest is None or note_manifest.number <= from_manifest.number:
            return True
        by_scope = since_by_version.get(note.version)
        if by_scope is None:
            by_scope = {}
            if note_manifest.number < to_manifest.number:
                since_note = _changes_between(note_manifest, to_manifest)
                for item in since_note:
                    by_scope.setdefault(_change_scope(item), []).append(
                        (item, own_words(item, note_manifest)),
                    )
            since_by_version[note.version] = by_scope
        since_items = by_scope.get(_change_scope(change))
        if not since_items:
            return False
        if not _change_words(change):
            return True
        change_own = own_words(change, from_manifest)
        return any(
            not change_own.isdisjoint(since_own) and _change_matches_note(since_change, note)
            for since_change, since_own in since_items
        )

    linked: list[dict] = []
    for change in raw_changes:
        matched = [
            note
            for note in notes
            if _change_matches_note(change, note) and note_allows_change(note, change)
        ]
        result = copy.deepcopy(change)
        if change["kind"] == "spelling":
            if len(matched) == 1 and matched[0].spelling:
                result["time_s"] = round(matched[0].spelling[2], 4)
            else:
                matched = []
        linked.append({**result, "notes": [n.to_ref() for n in matched]})
    return linked


def _make_cut_words_loader() -> Callable[[VersionManifest], CutWords]:
    cache: dict[str, CutWords] = {}

    def get(manifest: VersionManifest) -> CutWords:
        cached = cache.get(manifest.id)
        if cached is None:
            cached = version_cut_words(manifest)
            cache[manifest.id] = cached
        return cached

    return get


def version_changes(
    project_dir: Path,
    to_version: str | None = None,
    from_version: str | None = None,
    *,
    store: ReviewStore | None = None,
) -> dict:
    """Return linked plain-words changes between two saved versions of a project."""
    root = Path(project_dir)
    if to_version is not None:
        _validate_version_id(to_version, "to_version")
    if from_version is not None:
        _validate_version_id(from_version, "from_version")

    versions = load_versions(root)
    if not versions:
        error = InputError(str(root), "no saved project versions")
        error.suggested_action = "Run yap-studio versions save first."
        raise error

    by_id = {manifest.id: manifest for manifest in versions}
    if to_version is None:
        to_manifest = versions[-1]
    else:
        to_manifest = by_id.get(to_version)
        if to_manifest is None:
            raise InputError(str(root / "versions" / to_version / "manifest.json"))

    if from_version is None:
        if to_manifest.parent is None:
            return {
                "project": to_manifest.project,
                "from": None,
                "to": to_manifest.id,
                "changes": [],
            }
        from_manifest = by_id[to_manifest.parent]
    else:
        from_manifest = by_id.get(from_version)
        if from_manifest is None:
            raise InputError(str(root / "versions" / from_version / "manifest.json"))
        if from_manifest.number >= to_manifest.number:
            raise ValidationError("from_version", f"must be older than {to_manifest.id}")

    raw_changes = _changes_between(from_manifest, to_manifest)

    batches = _load_batches(root)
    series = _load_series(versions, store)
    get_cut_words = _make_cut_words_loader()
    notes = _candidate_notes(
        from_manifest, to_manifest, versions, batches, series, store, get_cut_words,
    )
    return {
        "project": to_manifest.project,
        "from": from_manifest.id,
        "to": to_manifest.id,
        "changes": _link_changes(
            raw_changes,
            notes,
            from_manifest=from_manifest,
            to_manifest=to_manifest,
            by_id=by_id,
            get_cut_words=get_cut_words,
        ),
    }


def series_changes(
    project_dir: Path, *, store: ReviewStore | None = None,
) -> dict[str, list | None]:
    """Return each saved version's linked changes against its parent in one pass."""
    root = Path(project_dir)
    versions = load_versions(root)
    if not versions:
        return {}
    by_id = {manifest.id: manifest for manifest in versions}
    batches = _load_batches(root)
    series = _load_series(versions, store)
    get_cut_words = _make_cut_words_loader()

    result: dict[str, list | None] = {}
    for manifest in versions:
        if manifest.parent is None:
            result[manifest.id] = []
            continue
        parent_manifest = by_id[manifest.parent]
        try:
            raw_changes = _changes_between(parent_manifest, manifest)
            notes = _candidate_notes(
                parent_manifest, manifest, versions, batches, series, store, get_cut_words,
            )
            result[manifest.id] = _link_changes(raw_changes, notes)
        except YapError:
            result[manifest.id] = None
    return result


def changes_report(
    project: str,
    from_version: str | None = None,
    to_version: str | None = None,
) -> dict:
    """List plain-words changes between saved project versions and the review notes they answer.

    Args:
        project: Path to the Yap Studio project folder.
        from_version: Earlier saved version id (for example "v1"). Defaults to the parent of
            to_version.
        to_version: Later saved version id (for example "v2"). Defaults to the newest saved
            version.
    """
    from yap_studio.review.store import ReviewStore, data_dir

    return version_changes(
        Path(project),
        to_version=to_version,
        from_version=from_version,
        store=ReviewStore(data_dir()),
    )
