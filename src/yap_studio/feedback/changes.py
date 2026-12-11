"""Compute deterministic plain-words change summaries between saved versions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import cast

from yap_studio.errors import InputError
from yap_studio.feedback.versions import VersionManifest, _snapshot_json, version_cut_words
from yap_studio.project.model import CutWord, Removal, Removals, parse_document

_WORD_CHANGE_KINDS = frozenset({"cut", "moved", "added", "filler", "restored"})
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

    old_keys = {_word_key(word) for word in old_words}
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
    restored_by_kind: dict[str, list[CutWord]] = {kind: [] for kind in _FILLER_KINDS}
    for index, word in enumerate(new_words):
        if _word_key(word) in old_keys:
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


def diff_versions(old: VersionManifest, new: VersionManifest) -> list[dict]:
    """Return a deterministic list of plain-words changes from old to new."""
    changes: list[dict] = []
    changes.extend(_word_and_removal_changes(old, new))
    changes.extend(_element_changes(old, new))
    changes.extend(_style_changes(old, new))
    changes.extend(_taste_changes(old, new))
    changes.extend(_end_hold_changes(old, new))
    if old.media["source"] == "cut/cut.mp4" and new.media["source"].startswith("final/"):
        changes.append(_change("render", "First full video with captions and graphics"))
    changes.extend(_caption_layout_changes(old, new, changes))
    changes.extend(_length_changes(old, new))
    return changes
