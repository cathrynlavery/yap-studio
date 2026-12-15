"""Match on-screen secrets, merge regions over time, manage screen-blur plans and operations."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from yap_studio import ffmpeg, paths
from yap_studio.cache import cache_dir
from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.screen_blur import patterns, reader

if TYPE_CHECKING:
    from yap_studio.stages.timeline import ResolvedElement, ResolvedTimeline

VERSION = 5
DEFAULT_EVERY = 0.5
FPS = 30.0
_MAX_BRIDGE_S = 0.5
_FRAME_PAD_S = 1.0 / FPS
_EDGE_MARGIN = 0.01
_MIN_FRAGMENT_CHARS = 12
PLAN_FILE = "plans/screen-blur.json"
PLAN_SCHEMA = "yap-studio/screen-blur@1"
_CACHE_SCHEMA = "yap-studio/screen-text-cache@1"
_FRAGMENTS_CACHE_SCHEMA = "yap-studio/screen-text-fragments-cache@1"
_CHUNK_SIZE = 1024 * 1024
_PICTURE_KINDS = frozenset({"insert", "overlay", "background"})
_IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
)
_ADD_ID_RE = re.compile(r"^add-[1-9][0-9]*$")
_SB_ID_RE = re.compile(r"^sb-[0-9a-f]{8}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Region:
    """One detected secret region in a source's normalized pixels and seconds."""

    id: str
    source: str
    kind: str
    text_sha256: str
    start_s: float | None
    end_s: float | None
    box: tuple[float, float, float, float]
    visible_sha256: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary representation."""
        data: dict[str, Any] = {
            "id": self.id,
            "source": self.source,
            "kind": self.kind,
            "text_sha256": self.text_sha256,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "box": list(self.box),
        }
        if self.visible_sha256:
            data["visible_sha256"] = list(self.visible_sha256)
        return data


def region_id(source_sha256: str, text_sha256: str, start_s: float | None) -> str:
    """Build a stable region id from the source digest, match digest, and start time."""
    start = 0.0 if start_s is None else float(start_s)
    payload = f"{source_sha256}|{text_sha256}|{start:.2f}".encode()
    return "sb-" + hashlib.sha256(payload).hexdigest()[:8]


@dataclass
class _Group:
    kind: str
    text_sha256: str
    first_t: float
    last_end_t: float
    last_index: int
    x1: float
    y1: float
    x2: float
    y2: float


def _pad_and_clamp(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float]:
    x, y, w, h = box
    pad = max(6.0, 0.3 * h)
    x1 = min(max(0.0, x - pad), float(width))
    y1 = min(max(0.0, y - pad), float(height))
    x2 = min(max(0.0, x + w + pad), float(width))
    y2 = min(max(0.0, y + h + pad), float(height))
    return (x1, y1, x2, y2)


def _intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _same_row_overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return False
    if ax1 >= bx1 + bw or bx1 >= ax1 + aw:
        return False
    y_overlap = min(ay1 + ah, by1 + bh) - max(ay1, by1)
    return y_overlap >= 0.5 * min(ah, bh)


def _collapse_line_hits(
    hits: Sequence[tuple[str, int, int, str]],
) -> list[tuple[str, int, int, str]]:
    """Keep one highest-priority widest hit per overlapping character span on a line."""
    if len(hits) <= 1:
        return list(hits)
    ordered = sorted(
        enumerate(hits),
        key=lambda item: (-(item[1][2] - item[1][1]), item[0]),
    )
    kept: list[tuple[int, tuple[str, int, int, str]]] = []
    for index, hit in ordered:
        _, start, end, _ = hit
        if any(start < k_end and k_start < end for _, (_, k_start, k_end, _) in kept):
            continue
        kept.append((index, hit))
    kept.sort(key=lambda item: (item[1][1], item[0]))
    return [hit for _, hit in kept]


def _touches_frame_edge(box: tuple[float, float, float, float]) -> bool:
    nx, ny, nw, nh = box
    return (
        nx <= _EDGE_MARGIN
        or nx + nw >= 1.0 - _EDGE_MARGIN
        or ny <= _EDGE_MARGIN
        or ny + nh >= 1.0 - _EDGE_MARGIN
    )


def _normalize_text(text: str) -> str:
    return "".join(text.casefold().split())


def _line_hits(
    line: reader.TextLine,
    *,
    allowed: frozenset[str] = frozenset(),
) -> list[tuple[str, int, int, str]]:
    """Return collapsed (kind, start, end, digest) secret hits for one text line."""
    hits = patterns.find_secrets(line.text)
    if _touches_frame_edge(line.box):
        hits.extend(
            ("edge_fragment", span_start, span_end)
            for span_start, span_end in patterns.edge_token_spans(line.text)
        )
    if not hits:
        return []
    hashed_hits = [
        (
            kind,
            span_start,
            span_end,
            patterns.text_sha256(line.text[span_start:span_end]),
        )
        for kind, span_start, span_end in hits
    ]
    if allowed:
        allowed_spans = [
            (span_start, span_end)
            for _, span_start, span_end, digest in hashed_hits
            if digest in allowed
        ]
        hashed_hits = [
            hit
            for hit in hashed_hits
            if hit[3] not in allowed
            and not any(
                hit[1] < a_end and a_start < hit[2]
                for a_start, a_end in allowed_spans
            )
        ]
    if not hashed_hits:
        return []
    return _collapse_line_hits(hashed_hits)


def match_frames(
    frames: Sequence[tuple[float, reader.ImageText]],
    *,
    allowed: frozenset[str] = frozenset(),
) -> list[tuple[float, list[tuple[str, str, tuple[float, float, float, float]]]]]:
    """Extract non-overlapping secret matches per kept frame, honoring allowed hashes."""
    matched_samples: list[
        tuple[float, list[tuple[str, str, tuple[float, float, float, float]]]]
    ] = []
    for sample_t, image_text in frames:
        frame_matches: list[tuple[str, str, tuple[float, float, float, float]]] = []
        for line in image_text.lines:
            line_hits = _line_hits(line, allowed=allowed)
            if not line_hits:
                continue
            nx, ny, nw, nh = line.box
            pixel_box = (
                nx * image_text.width,
                ny * image_text.height,
                nw * image_text.width,
                nh * image_text.height,
            )
            for kind, _, _, digest in line_hits:
                frame_matches.append((kind, digest, pixel_box))
        matched_samples.append((sample_t, frame_matches))
    return matched_samples


def merge(
    samples: Sequence[
        tuple[float, Sequence[tuple[str, str, tuple[float, float, float, float]]]]
    ],
    *,
    every: float = DEFAULT_EVERY,
    duration_s: float | None,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Pad, clamp, and merge overlapping same-hash secret matches across kept frames."""
    if not math.isfinite(every) or every <= 0:
        raise ValueError("every must be a finite number > 0")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if duration_s is not None and (not math.isfinite(duration_s) or duration_s < 0):
        raise ValueError("duration_s must be None or a finite number >= 0")

    ordered = sorted(samples, key=lambda item: float(item[0]))
    if not ordered:
        return []

    times = [float(sample_t) for sample_t, _ in ordered]
    if duration_s is None:
        hold_ends = list(times)
    else:
        clip_end = float(duration_s)
        hold_ends = [
            times[index + 1] if index + 1 < len(times) else max(times[index], clip_end)
            for index in range(len(times))
        ]
    hold_durs = [max(0.0, hold_ends[index] - times[index]) for index in range(len(times))]

    groups: list[_Group] = []
    for index, (_, matches) in enumerate(ordered):
        t = times[index]
        hold_end = hold_ends[index]
        for kind, digest, pixel_box in matches:
            padded = _pad_and_clamp(pixel_box, width, height)
            target = next(
                (
                    group
                    for group in groups
                    if group.text_sha256 == digest
                    and (
                        index - group.last_index <= 1
                        or (
                            index - group.last_index == 2
                            and hold_durs[group.last_index + 1] <= _MAX_BRIDGE_S + 1e-5
                        )
                    )
                    and _intersects((group.x1, group.y1, group.x2, group.y2), padded)
                ),
                None,
            )
            if target is None:
                groups.append(_Group(kind, digest, t, hold_end, index, *padded))
            else:
                target.last_index = index
                target.last_end_t = max(target.last_end_t, hold_end)
                target.x1 = min(target.x1, padded[0])
                target.y1 = min(target.y1, padded[1])
                target.x2 = max(target.x2, padded[2])
                target.y2 = max(target.y2, padded[3])

    results: list[dict[str, Any]] = []
    for group in groups:
        if duration_s is None:
            start_s: float | None = None
            end_s: float | None = None
        else:
            clip_end = float(duration_s)
            start_s = round(min(clip_end, max(0.0, group.first_t - _FRAME_PAD_S)), 6)
            end_s = round(min(clip_end, max(start_s, group.last_end_t + _FRAME_PAD_S)), 6)
        results.append(
            {
                "kind": group.kind,
                "text_sha256": group.text_sha256,
                "start_s": start_s,
                "end_s": end_s,
                "box": [
                    group.x1 / width,
                    group.y1 / height,
                    (group.x2 - group.x1) / width,
                    (group.y2 - group.y1) / height,
                ],
            }
        )
    return results


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe_media(path: Path, *, source_name: str | None = None) -> tuple[bool, float | None]:
    try:
        info = ffmpeg.probe(path, count_frames=False)
    except YapError:
        suffix = (
            Path(source_name).suffix.lower()
            if source_name and not path.suffix
            else path.suffix.lower()
        )
        return suffix in _IMAGE_SUFFIXES, None
    return reader._is_still(info, path), reader._duration(info)


def _merge_ranges(ranges: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for raw_start, raw_end in sorted((float(a), float(b)) for a, b in ranges):
        if not (math.isfinite(raw_start) and math.isfinite(raw_end)):
            continue
        start_s = max(0.0, raw_start)
        if raw_end <= start_s:
            continue
        if merged and start_s <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], raw_end))
        else:
            merged.append((start_s, raw_end))
    return [(round(a, 6), round(b, 6)) for a, b in merged]


def screen_ranges(
    root: Path | str,
    timeline: ResolvedTimeline,
    *,
    project: Any = None,
) -> list[tuple[float, float]]:
    """Return sorted, merged output-second ranges where a screen is shown."""
    project_root = Path(root)
    if project is None:
        from yap_studio.project.model import load_project

        project = load_project(project_root / "project.json")

    if project.video_type == "screen_recording":
        total_frames = timeline.total_frames + timeline.end_hold_frames
        if total_frames <= 0:
            return []
        return [(0.0, round(total_frames / FPS, 6))]

    raw = [
        (element.start_frame / FPS, element.end_frame / FPS)
        for element in timeline.elements
        if element.kind in _PICTURE_KINDS
    ]
    return _merge_ranges(raw)


def _cache_path(
    helper_digest: str,
    source_sha256: str,
    start_s: float,
    end_s: float | None,
    frames: tuple[int, int] | None = None,
) -> Path:
    key_parts = [
        helper_digest,
        source_sha256,
        round(float(start_s), 6),
        None if end_s is None else round(float(end_s), 6),
        None if frames is None else [frames[0], frames[1]],
        VERSION,
    ]
    key = hashlib.sha256(
        json.dumps(key_parts, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return cache_dir("screen-text") / f"{key}.json"


def _read_cache(target: Path) -> list[dict[str, Any]] | None:
    try:
        data = json.loads(target.read_bytes())
    except (OSError, ValueError, UnicodeError, RecursionError):
        return None
    if (
        not isinstance(data, dict)
        or data.get("schema") != _CACHE_SCHEMA
        or data.get("version") != VERSION
        or not isinstance(data.get("regions"), list)
    ):
        return None
    return data["regions"]


def _write_json_cache(target: Path, payload: Mapping[str, Any]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.stem}-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, separators=(",", ":"))
        os.replace(temporary, target)
    except OSError:
        pass
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _write_cache(target: Path, regions: list[dict[str, Any]]) -> None:
    _write_json_cache(target, {"schema": _CACHE_SCHEMA, "version": VERSION, "regions": regions})


def _fragments_cache_path(
    helper_digest: str,
    take_sha256: str,
    take_frames: tuple[int, int],
    cut_sha256: str,
    out_start_s: float,
    out_end_s: float,
    source_text_sha256: str,
    mapped_box: Sequence[float],
) -> Path:
    key_parts = [
        _FRAGMENTS_CACHE_SCHEMA,
        helper_digest,
        take_sha256,
        [take_frames[0], take_frames[1]],
        cut_sha256,
        round(float(out_start_s), 6),
        round(float(out_end_s), 6),
        source_text_sha256,
        [round(float(coord), 6) for coord in mapped_box],
        VERSION,
    ]
    key = hashlib.sha256(
        json.dumps(key_parts, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return cache_dir("screen-text") / f"{key}.json"


def _read_fragments_cache(target: Path) -> tuple[str, ...] | None:
    try:
        data = json.loads(target.read_bytes())
    except (OSError, ValueError, UnicodeError, RecursionError):
        return None
    if (
        not isinstance(data, dict)
        or data.get("schema") != _FRAGMENTS_CACHE_SCHEMA
        or data.get("version") != VERSION
    ):
        return None
    raw_hashes = data.get("hashes")
    if not isinstance(raw_hashes, list) or not all(
        isinstance(item, str) and _HEX64_RE.fullmatch(item) is not None for item in raw_hashes
    ):
        return None
    return tuple(raw_hashes)


def _write_fragments_cache(target: Path, hashes: Sequence[str]) -> None:
    _write_json_cache(
        target,
        {"schema": _FRAGMENTS_CACHE_SCHEMA, "version": VERSION, "hashes": list(hashes)},
    )


def _visible_fragment_hashes(
    take_path: Path | str,
    take_frames: tuple[int, int],
    cut_path: Path | str,
    out_start_s: float,
    out_end_s: float,
    source_text_sha256: str,
    mapped_box: Sequence[float],
    *,
    take_sha256: str | None = None,
    cut_sha256: str | None = None,
) -> tuple[str, ...]:
    """Return sorted visible cut-fragment hashes that are >=12-char substrings of the source hit."""
    if take_frames[1] <= take_frames[0] or out_end_s <= out_start_s:
        return ()
    take_source = paths.validate_input(take_path)
    cut_source = paths.validate_input(cut_path)
    take_digest = _sha256_file(take_source) if take_sha256 is None else take_sha256
    cut_digest = _sha256_file(cut_source) if cut_sha256 is None else cut_sha256
    helper_digest = hashlib.sha256(reader.helper_source().read_bytes()).hexdigest()
    cache_file = _fragments_cache_path(
        helper_digest,
        take_digest,
        take_frames,
        cut_digest,
        out_start_s,
        out_end_s,
        source_text_sha256,
        mapped_box,
    )
    cached = _read_fragments_cache(cache_file)
    if cached is not None:
        return cached

    take_samples = reader.read_video(take_source, frames=take_frames)
    source_texts: set[str] = set()
    for _, image_text in take_samples:
        for line in image_text.lines:
            for _, span_start, span_end, digest in _line_hits(line):
                if digest == source_text_sha256:
                    normalized = _normalize_text(line.text[span_start:span_end])
                    if normalized:
                        source_texts.add(normalized)

    found: set[str] = set()
    if source_texts:
        cut_samples = reader.read_video(cut_source, start_s=out_start_s, end_s=out_end_s)
        for _, image_text in cut_samples:
            for line in image_text.lines:
                if not _same_row_overlap(mapped_box, line.box):
                    continue
                for _, span_start, span_end, digest in _line_hits(line):
                    if digest == source_text_sha256:
                        continue
                    fragment = _normalize_text(line.text[span_start:span_end])
                    if len(fragment) < _MIN_FRAGMENT_CHARS:
                        continue
                    if any(fragment in source_text for source_text in source_texts):
                        found.add(digest)

    source_texts.clear()
    result = tuple(sorted(found))
    _write_fragments_cache(cache_file, result)
    return result


def detect_source(
    path: Path | str,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    every: float = DEFAULT_EVERY,
    frames: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Detect and merge secret regions for one media file, cached without raw text."""
    del every
    if frames is not None:
        if (
            not isinstance(frames, tuple)
            or len(frames) != 2
            or type(frames[0]) is not int
            or type(frames[1]) is not int
        ):
            raise ValueError("frames must be a (start_frame, end_frame) pair of integers")
        if frames[0] < 0:
            raise ValueError("frames start_frame must be >= 0")
        if start_s != 0.0 or end_s is not None:
            raise ValueError("frames cannot be combined with start_s or end_s")
    source = paths.validate_input(path)
    source_sha256 = _sha256_file(source)
    helper_digest = hashlib.sha256(reader.helper_source().read_bytes()).hexdigest()
    cache_file = _cache_path(helper_digest, source_sha256, start_s, end_s, frames=frames)
    cached = _read_cache(cache_file)
    if cached is not None:
        return [dict(item, box=list(item["box"])) for item in cached]

    if frames is not None:
        sampled = reader.read_video(source, frames=frames)
    else:
        sampled = reader.read_video(source, start_s=start_s, end_s=end_s)
    if not sampled:
        _write_cache(cache_file, [])
        return []

    width = sampled[0][1].width
    height = sampled[0][1].height
    matched_samples = match_frames(sampled)

    if frames is not None:
        duration_s: float | None = frames[1] / FPS
    else:
        is_still, probed_duration = _probe_media(source)
        if is_still:
            duration_s = None
        elif end_s is not None:
            duration_s = (
                min(float(end_s), probed_duration) if probed_duration is not None else float(end_s)
            )
        elif probed_duration is not None:
            duration_s = probed_duration
        else:
            duration_s = max(t for t, _ in sampled) + DEFAULT_EVERY

    merged = merge(
        matched_samples,
        duration_s=duration_s,
        width=width,
        height=height,
    )
    results = [
        {
            "id": region_id(source_sha256, item["text_sha256"], item["start_s"]),
            **item,
        }
        for item in merged
    ]
    _write_cache(cache_file, results)
    return results


def _empty_plan() -> dict[str, Any]:
    return {"schema": PLAN_SCHEMA, "added": [], "dropped": []}


def _finite_number(value: Any, field: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValidationError(field, "must be a finite number")
    return float(value)


def _validate_plan(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValidationError("plan", "expected a JSON object")
    extra = sorted(set(data) - {"schema", "added", "dropped"})
    if extra:
        raise ValidationError(extra[0], "unknown field")
    if data.get("schema") != PLAN_SCHEMA:
        raise ValidationError("schema", f"expected {PLAN_SCHEMA!r}")

    raw_added = data.get("added")
    if not isinstance(raw_added, list):
        raise ValidationError("added", "expected a list")
    added: list[dict[str, Any]] = []
    seen_added: set[str] = set()
    for index, item in enumerate(raw_added):
        prefix = f"added[{index}]"
        if not isinstance(item, dict):
            raise ValidationError(prefix, "expected an object")
        item_extra = sorted(set(item) - {"id", "start_s", "end_s", "box"})
        if item_extra:
            raise ValidationError(f"{prefix}.{item_extra[0]}", "unknown field")
        item_id = item.get("id")
        if not isinstance(item_id, str) or _ADD_ID_RE.fullmatch(item_id) is None:
            raise ValidationError(f"{prefix}.id", "expected 'add-N' with positive integer N")
        if item_id in seen_added:
            raise ValidationError(f"{prefix}.id", f"duplicate id {item_id!r}")
        seen_added.add(item_id)
        start_s = _finite_number(item.get("start_s"), f"{prefix}.start_s")
        if start_s < 0:
            raise ValidationError(f"{prefix}.start_s", "must be >= 0")
        end_s = _finite_number(item.get("end_s"), f"{prefix}.end_s")
        if end_s <= start_s:
            raise ValidationError(f"{prefix}.end_s", "must be greater than start_s")
        box = item.get("box")
        if not isinstance(box, list) or len(box) != 4:
            raise ValidationError(f"{prefix}.box", "expected [x, y, w, h]")
        if any(type(coord) is not int for coord in box):
            raise ValidationError(f"{prefix}.box", "coordinates must be integers")
        x, y, w, h = box
        if x < 0 or y < 0:
            raise ValidationError(f"{prefix}.box", "x and y must be >= 0")
        if w < 8 or h < 8:
            raise ValidationError(f"{prefix}.box", "width and height must be >= 8")
        added.append({"id": item_id, "start_s": start_s, "end_s": end_s, "box": [x, y, w, h]})

    raw_dropped = data.get("dropped")
    if not isinstance(raw_dropped, list):
        raise ValidationError("dropped", "expected a list")
    dropped: list[dict[str, Any]] = []
    seen_dropped: set[str] = set()
    for index, item in enumerate(raw_dropped):
        prefix = f"dropped[{index}]"
        if not isinstance(item, dict):
            raise ValidationError(prefix, "expected an object")
        item_extra = sorted(set(item) - {"id", "text_sha256", "also_sha256"})
        if item_extra:
            raise ValidationError(f"{prefix}.{item_extra[0]}", "unknown field")
        item_id = item.get("id")
        if not isinstance(item_id, str) or _SB_ID_RE.fullmatch(item_id) is None:
            raise ValidationError(f"{prefix}.id", "expected 'sb-' followed by 8 hex characters")
        if item_id in seen_dropped:
            raise ValidationError(f"{prefix}.id", f"duplicate id {item_id!r}")
        seen_dropped.add(item_id)
        digest = item.get("text_sha256")
        if not isinstance(digest, str) or _HEX64_RE.fullmatch(digest) is None:
            raise ValidationError(
                f"{prefix}.text_sha256", "expected a 64-character lowercase hex sha256"
            )
        entry: dict[str, Any] = {"id": item_id, "text_sha256": digest}
        if "also_sha256" in item:
            raw_also = item["also_sha256"]
            if not isinstance(raw_also, list):
                raise ValidationError(
                    f"{prefix}.also_sha256",
                    "expected a list of 64-character lowercase hex sha256",
                )
            also_seen: set[str] = set()
            for extra_digest in raw_also:
                if not isinstance(extra_digest, str) or _HEX64_RE.fullmatch(extra_digest) is None:
                    raise ValidationError(
                        f"{prefix}.also_sha256",
                        "expected a 64-character lowercase hex sha256",
                    )
                if extra_digest != digest:
                    also_seen.add(extra_digest)
            if also_seen:
                entry["also_sha256"] = sorted(also_seen)
        dropped.append(entry)

    return {"schema": PLAN_SCHEMA, "added": added, "dropped": dropped}


def dropped_hashes(plan: Mapping[str, Any]) -> frozenset[str]:
    """Return every dropped text_sha256 and also_sha256 hash from a blur plan."""
    hashes: set[str] = set()
    for entry in plan.get("dropped", ()):
        hashes.add(entry["text_sha256"])
        hashes.update(entry.get("also_sha256", ()))
    return frozenset(hashes)


def _is_dropped(
    region: Region,
    dropped_ids: set[str] | frozenset[str],
    dropped_sha: frozenset[str],
) -> bool:
    return (
        region.id in dropped_ids
        or region.text_sha256 in dropped_sha
        or any(digest in dropped_sha for digest in region.visible_sha256)
    )


def load_plan(root: Path | str) -> dict[str, Any]:
    """Read and strictly validate plans/screen-blur.json, or return an empty plan when missing."""
    target = Path(root) / PLAN_FILE
    try:
        raw = target.read_bytes()
    except FileNotFoundError:
        return _empty_plan()
    except OSError as exc:
        raise ValidationError(PLAN_FILE, f"cannot read JSON: {exc}") from exc
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ValidationError(PLAN_FILE, f"cannot read JSON: {exc}") from exc
    return _validate_plan(data)


def _write_plan(root: Path, plan: Mapping[str, Any]) -> dict[str, Any]:
    validated = _validate_plan(dict(plan))
    target = root / PLAN_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(validated, indent=2, ensure_ascii=False) + "\n"
    paths.atomic_write_text(target, payload)
    return validated


def save_plan(root: Path | str, plan: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and atomically write plans/screen-blur.json under the project lock."""
    from yap_studio.project.lock import project_lock

    project_root = Path(root)
    validated = _validate_plan(dict(plan))
    with project_lock(project_root):
        return _write_plan(project_root, validated)


def _map_take_box_to_canvas(
    box: Sequence[float],
    take: Any,
    frame: Any,
    src_w: int,
    src_h: int,
) -> tuple[tuple[float, float, float, float], bool] | None:
    from yap_studio.stages.cut import take_geometry

    bx, by, bw, bh = box
    geom = take_geometry(take, frame, src_w, src_h)
    raw_x1 = bx * geom.width + geom.x
    raw_y1 = by * geom.height + geom.y
    raw_x2 = (bx + bw) * geom.width + geom.x
    raw_y2 = (by + bh) * geom.height + geom.y
    x1 = max(0.0, min(float(frame.width), raw_x1))
    y1 = max(0.0, min(float(frame.height), raw_y1))
    x2 = max(0.0, min(float(frame.width), raw_x2))
    y2 = max(0.0, min(float(frame.height), raw_y2))
    if x2 <= x1 or y2 <= y1:
        return None
    clipped = (
        raw_x1 < -1e-6
        or raw_y1 < -1e-6
        or raw_x2 > float(frame.width) + 1e-6
        or raw_y2 > float(frame.height) + 1e-6
    )
    return (
        x1 / frame.width,
        y1 / frame.height,
        (x2 - x1) / frame.width,
        (y2 - y1) / frame.height,
    ), clipped


def _scan_screen_recording_takes(
    root: Path,
    timeline: ResolvedTimeline,
    project: Any,
    *,
    cut: Path,
) -> list[Region] | None:
    from fractions import Fraction

    from yap_studio.canvas import canvas
    from yap_studio.edl import load_edit_list
    from yap_studio.plan import Plan

    try:
        spans_path = paths.validate_input(root / "cut/spans.json")
        spans = load_edit_list(spans_path)
        plan = Plan.build(spans, fps=Fraction(int(FPS)), sample_rate=48_000)
    except (YapError, OSError, ValueError):
        return None

    if plan.total_frames != timeline.total_frames or not plan.segments:
        return None

    frame = canvas(project.shape)
    takes = {take.id: take for take in project.takes}
    take_sources: dict[str, tuple[Path, int, int, str]] = {}
    for piece in plan.segments:
        source_id = piece.source_id
        if (
            source_id is None
            or source_id not in spans.sources
            or spans.sources[source_id].path is None
            or source_id not in takes
        ):
            return None
        if source_id not in take_sources:
            raw_path = spans.sources[source_id].path
            assert raw_path is not None
            try:
                take_path = paths.validate_input(raw_path)
                info = ffmpeg.probe(take_path, count_frames=False)
                take_sha = _sha256_file(take_path)
            except (YapError, OSError, ValueError):
                return None
            if not info.has_video or not info.width or not info.height:
                return None
            take_sources[source_id] = (take_path, info.width, info.height, take_sha)

    mapped: list[Region] = []
    cut_sha: str | None = None
    for piece in plan.segments:
        assert piece.source_id is not None
        take_path, sw, sh, take_sha = take_sources[piece.source_id]
        take = takes[piece.source_id]
        src_start_s = piece.src_f0 / FPS
        src_end_s = piece.src_f1 / FPS
        for item in detect_source(take_path, frames=(piece.src_f0, piece.src_f1)):
            mapped_box = _map_take_box_to_canvas(item["box"], take, frame, sw, sh)
            if mapped_box is None:
                continue
            box, clipped = mapped_box
            raw_start = src_start_s if item["start_s"] is None else float(item["start_s"])
            raw_end = src_end_s if item["end_s"] is None else float(item["end_s"])
            clamped_start = min(max(raw_start, src_start_s), src_end_s)
            clamped_end = min(max(raw_end, src_start_s), src_end_s)
            if clamped_end <= clamped_start:
                continue
            out_start_s = round((piece.out_f0 + (clamped_start * FPS - piece.src_f0)) / FPS, 6)
            out_end_s = round((piece.out_f0 + (clamped_end * FPS - piece.src_f0)) / FPS, 6)
            visible_sha256: tuple[str, ...] = ()
            if clipped and cut.is_file() and out_end_s > out_start_s:
                reg_f0 = max(piece.src_f0, math.floor(clamped_start * FPS))
                reg_f1 = min(piece.src_f1, math.ceil(clamped_end * FPS))
                if reg_f1 > reg_f0:
                    if cut_sha is None:
                        cut_sha = _sha256_file(paths.validate_input(cut))
                    visible_sha256 = _visible_fragment_hashes(
                        take_path,
                        (reg_f0, reg_f1),
                        cut,
                        out_start_s,
                        out_end_s,
                        item["text_sha256"],
                        box,
                        take_sha256=take_sha,
                        cut_sha256=cut_sha,
                    )
            mapped.append(
                Region(
                    id=region_id(take_sha, item["text_sha256"], out_start_s),
                    source="cut",
                    kind=item["kind"],
                    text_sha256=item["text_sha256"],
                    start_s=out_start_s,
                    end_s=out_end_s,
                    box=box,
                    visible_sha256=visible_sha256,
                )
            )
    return mapped


def _scan_sources(
    root: Path, timeline: ResolvedTimeline, *, cut: Path
) -> tuple[bool, str | None, list[Region], dict[str, Any]]:
    plan = load_plan(root)
    reason = reader.unavailable_reason()
    if reason is not None:
        return False, reason, [], plan

    from yap_studio.project.model import load_project

    project = load_project(root / "project.json")
    found: list[Region] = []

    if project.video_type == "screen_recording":
        take_regions = _scan_screen_recording_takes(root, timeline, project, cut=cut)
        if take_regions is not None:
            found.extend(take_regions)
        else:
            for item in detect_source(cut, start_s=0.0, end_s=None):
                found.append(
                    Region(
                        id=item["id"],
                        source="cut",
                        kind=item["kind"],
                        text_sha256=item["text_sha256"],
                        start_s=item["start_s"],
                        end_s=item["end_s"],
                        box=tuple(item["box"]),
                    )
                )

    for element in timeline.elements:
        if element.kind not in _PICTURE_KINDS:
            continue
        media = element.payload["media"]
        source_path = root / media["path"]
        raw_source_name = media.get("source_name")
        source_name = (
            str(raw_source_name)
            if isinstance(raw_source_name, str) and raw_source_name
            else None
        )
        is_still, _ = _probe_media(source_path, source_name=source_name)
        if is_still:
            start_s = 0.0
            end_s: float | None = None
        else:
            in_s = float(media.get("in_s", 0.0))
            speed = float(media.get("speed", 1.0))
            start_s = in_s
            end_s = in_s + (element.end_frame - element.start_frame) / FPS * speed
        for item in detect_source(source_path, start_s=start_s, end_s=end_s):
            found.append(
                Region(
                    id=item["id"],
                    source=element.id,
                    kind=item["kind"],
                    text_sha256=item["text_sha256"],
                    start_s=item["start_s"],
                    end_s=item["end_s"],
                    box=tuple(item["box"]),
                )
            )

    return True, None, found, plan


def picture_regions(
    root: Path | str,
    timeline: ResolvedTimeline,
    *,
    cut: Path | str,
) -> dict[str, Any]:
    """Return active detected regions and plan boxes for picture-stage rendering."""
    project_root = Path(root)
    measured, reason, found, plan = _scan_sources(project_root, timeline, cut=Path(cut))
    added = list(plan["added"])
    if not measured:
        return {
            "measured": False,
            "reason": reason,
            "regions": [],
            "added": added,
            "dropped": [],
        }

    dropped_ids_set = {entry["id"] for entry in plan["dropped"]}
    dropped_sha_set = dropped_hashes(plan)
    active: list[Region] = []
    dropped: list[str] = []
    seen_dropped: set[str] = set()
    for region in found:
        if _is_dropped(region, dropped_ids_set, dropped_sha_set):
            if region.id not in seen_dropped:
                seen_dropped.add(region.id)
                dropped.append(region.id)
        else:
            active.append(region)

    return {
        "measured": True,
        "reason": None,
        "regions": active,
        "added": added,
        "dropped": dropped,
    }


def _project_root(project: str) -> Path:
    try:
        root = Path(project).expanduser().resolve()
    except (OSError, ValueError) as exc:
        raise InputError(str(project), "no project.json here; run yap-studio init first") from exc
    if not (root / "project.json").is_file():
        raise InputError(str(project), "no project.json here; run yap-studio init first")
    return root


def _video_window(
    region: Region,
    elements_by_id: Mapping[str, ResolvedElement],
    total_frames: int,
) -> list[float]:
    if region.source == "cut":
        start = 0.0 if region.start_s is None else region.start_s
        end = round(total_frames / FPS, 6) if region.end_s is None else region.end_s
        return [round(start, 6), round(end, 6)]
    element = elements_by_id[region.source]
    el_start = element.start_frame / FPS
    el_end = element.end_frame / FPS
    if region.start_s is None or region.end_s is None:
        return [round(el_start, 6), round(el_end, 6)]
    media = element.payload["media"]
    in_s = float(media.get("in_s", 0.0))
    speed = float(media.get("speed", 1.0))
    v_start = min(max(el_start + (region.start_s - in_s) / speed, el_start), el_end)
    v_end = min(max(el_start + (region.end_s - in_s) / speed, el_start), el_end)
    return [round(v_start, 6), round(v_end, 6)]


def _next_render_hint(project: str) -> str:
    return f"Run yap-studio run {shlex.quote(str(project))} to render with the change."


def blur_list(project: str) -> dict[str, Any]:
    """List detected screen-blur regions and manually added blur boxes for a project.

    Args:
        project: Path to the project folder containing project.json.
    """
    from yap_studio.project.status import ProjectContext

    with paths.operation():
        root = _project_root(project)
        context = ProjectContext(root)
        timeline = context.resolved_timeline()
        cut = root / "cut/cut.mp4"
        measured, reason, found, plan = _scan_sources(root, timeline, cut=cut)
        dropped_ids_set = {entry["id"] for entry in plan["dropped"]}
        dropped_sha_set = dropped_hashes(plan)
        elements_by_id = {item.id: item for item in timeline.elements}

        regions = [
            {
                **region.to_dict(),
                "dropped": _is_dropped(region, dropped_ids_set, dropped_sha_set),
                "video_s": _video_window(region, elements_by_id, timeline.total_frames),
            }
            for region in found
        ]
        return {
            "schema": "yap-studio/screen-blur-list@1",
            "path": PLAN_FILE,
            "measured": measured,
            "reason": reason,
            "regions": regions,
            "added": list(plan["added"]),
            "dropped": list(plan["dropped"]),
        }


def blur_add(
    project: str,
    start_s: float,
    end_s: float,
    x: int,
    y: int,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Add a manual output-pixel blur box to plans/screen-blur.json.

    Args:
        project: Path to the project folder containing project.json.
        start_s: Output start time in seconds, at least 0.
        end_s: Output end time in seconds, greater than start_s.
        x: Left edge of the blur box in output pixels.
        y: Top edge of the blur box in output pixels.
        width: Width of the blur box in output pixels, at least 8.
        height: Height of the blur box in output pixels, at least 8.
    """
    from yap_studio.canvas import canvas
    from yap_studio.project.lock import project_lock
    from yap_studio.project.model import load_project

    with paths.operation():
        root = _project_root(project)
        start = _finite_number(start_s, "start_s")
        if start < 0:
            raise ValidationError("start_s", "must be >= 0")
        end = _finite_number(end_s, "end_s")
        if end <= start:
            raise ValidationError("end_s", "must be greater than start_s")
        for name, value in (("x", x), ("y", y), ("width", width), ("height", height)):
            if type(value) is not int:
                raise ValidationError(name, "must be an integer")
        if x < 0:
            raise ValidationError("x", "must be >= 0")
        if y < 0:
            raise ValidationError("y", "must be >= 0")
        if width < 8:
            raise ValidationError("width", "must be >= 8")
        if height < 8:
            raise ValidationError("height", "must be >= 8")

        frame = canvas(load_project(root / "project.json").shape)
        if x + width > frame.width:
            raise ValidationError(
                "width", f"x + width ({x + width}) exceeds canvas width ({frame.width})"
            )
        if y + height > frame.height:
            raise ValidationError(
                "height", f"y + height ({y + height}) exceeds canvas height ({frame.height})"
            )

        with project_lock(root):
            plan = load_plan(root)
            max_n = max(
                (int(item["id"].removeprefix("add-")) for item in plan["added"]),
                default=0,
            )
            plan["added"].append(
                {
                    "id": f"add-{max_n + 1}",
                    "start_s": start,
                    "end_s": end,
                    "box": [x, y, width, height],
                }
            )
            saved = _write_plan(root, plan)
        return {**saved, "next": _next_render_hint(project)}


def blur_drop(project: str, id: str) -> dict[str, Any]:
    """Remove a manual blur box or drop a detected screen-blur region by id.

    Args:
        project: Path to the project folder containing project.json.
        id: Blur id to remove ('add-N') or drop ('sb-...').
    """
    from yap_studio.project.lock import project_lock

    with paths.operation():
        root = _project_root(project)
        if not isinstance(id, str) or not id:
            raise ValidationError("id", "expected a blur id such as 'sb-...' or 'add-1'")

        if id.startswith("add-"):
            with project_lock(root):
                plan = load_plan(root)
                remaining = [item for item in plan["added"] if item["id"] != id]
                if len(remaining) == len(plan["added"]):
                    raise ValidationError("id", f"unknown blur id {id!r}")
                plan["added"] = remaining
                saved = _write_plan(root, plan)
            return {**saved, "next": _next_render_hint(project)}

        if id.startswith("sb-"):
            listed = blur_list(project)
            match = next((item for item in listed["regions"] if item["id"] == id), None)
            if match is None:
                detail = f"unknown blur id {id!r}"
                if not listed["measured"] and listed["reason"]:
                    detail += f" ({listed['reason']})"
                raise ValidationError("id", detail)
            with project_lock(root):
                plan = load_plan(root)
                existing = next((item for item in plan["dropped"] if item["id"] == id), None)
                visible = list(match.get("visible_sha256") or ())
                if existing is None:
                    entry: dict[str, Any] = {
                        "id": match["id"],
                        "text_sha256": match["text_sha256"],
                    }
                    if visible:
                        entry["also_sha256"] = visible
                    plan["dropped"].append(entry)
                elif visible:
                    merged_also = sorted(set(existing.get("also_sha256", ())) | set(visible))
                    if merged_also:
                        existing["also_sha256"] = merged_also
                saved = _write_plan(root, plan)
            return {**saved, "next": _next_render_hint(project)}

        raise ValidationError("id", f"unknown blur id {id!r}")
