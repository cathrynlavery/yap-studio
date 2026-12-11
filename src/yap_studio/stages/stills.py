"""Midpoint stills sheet and automatic placement checks run before full picture render."""

from __future__ import annotations

import copy
import json
import math
import re
import shutil
import tempfile
import time
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from yap_studio import ffmpeg, paths, receipt
from yap_studio.canvas import Canvas, canvas
from yap_studio.checks.caption_layout import LayoutRecord
from yap_studio.checks.safe_area import check_safe_area, is_vertical
from yap_studio.errors import YapError
from yap_studio.faces.clearance import (
    DEFAULT_CAPTION_GAP_PX,
    DEFAULT_FACE_CLEARANCE_PX,
    DEFAULT_HAIR,
    LAYOUT_SCHEMA,
    Layout,
    gap_px,
)
from yap_studio.faces.model import Box, FacesData
from yap_studio.faces.project import cached_cut_faces, picture_faces
from yap_studio.stages.assemble_picture import (
    FPS,
    _Graph,
    _insert,
    _overlay_filters,
    _overlay_size,
    _Source,
    _source,
    _timeout,
    _window_clip,
    _window_rect,
)
from yap_studio.stages.broll_framing import insert_fit
from yap_studio.stages.timeline import ResolvedElement, ResolvedTimeline
from yap_studio.watch import images as watch_images

if TYPE_CHECKING:
    from yap_studio.stages.assemble import AssemblySnapshot

SCHEMA = "yap-studio/stills@1"
WHOLE_MIN = 0.98
ALPHA_THRESHOLD = 64
TILE_WIDTH = 270
COLUMNS = 4
BORDER_PX = 4
TILE_GAP = watch_images.TILE_GAP
LABEL_HEIGHT = watch_images.LABEL_HEIGHT
BORDER_COLOURS: dict[str, tuple[int, int, int]] = {
    "fail": (220, 50, 50),
    "warn": (240, 175, 40),
    "pass": (55, 190, 95),
}
_NOUNS = {"card": "Card", "title": "Title", "overlay": "B-roll", "insert": "B-roll"}
_OWNED_PNG = re.compile(r"^(?:\d{3,}|sheet)\.png$")


@dataclass(frozen=True)
class _Graphic:
    """One planned graphic on the output frame clock."""

    id: str
    kind: Literal["card", "title", "overlay", "insert"]
    label: str
    start_frame: int
    end_frame: int
    midpoint: int
    layer: str
    placement: dict[str, Any] | None = None
    element: ResolvedElement | None = None


def visible_fraction(
    source_w: float,
    source_h: float,
    dest_w: float,
    dest_h: float,
    fit: str,
    *,
    crop: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Return the visible (width, height) fraction of the source for a fit mode."""
    if crop is not None:
        if len(crop) != 4:
            raise ValueError("crop must be a 4-item rectangle [x, y, width, height]")
        source_w, source_h = float(crop[2]), float(crop[3])
    values = (source_w, source_h, dest_w, dest_h)
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("source and destination dimensions must be finite and positive")
    if fit == "contain":
        return (1.0, 1.0)
    if fit in {"cover", "crop"}:
        factor = max(dest_w / source_w, dest_h / source_h)
        return (
            min(1.0, dest_w / (source_w * factor)),
            min(1.0, dest_h / (source_h * factor)),
        )
    raise ValueError(f"unsupported fit: {fit!r}")


def failure_lines(document: dict[str, Any]) -> list[str]:
    """Return one message per failed check across all stills."""
    return [
        check["message"]
        for still in document.get("stills", [])
        for check in still.get("checks", [])
        if check.get("status") == "fail"
    ]


def tile_height_for(frame: Canvas) -> int:
    """Scale tile height proportionally to TILE_WIDTH, rounded to even pixels."""
    return max(2, round(TILE_WIDTH * frame.height / frame.width / 2) * 2)


def sheet_dimensions(count: int, frame: Canvas) -> tuple[int, int]:
    """Return the (width, height) in pixels of a sheet holding ``count`` stills."""
    if count <= 0:
        return (0, 0)
    cols = min(COLUMNS, count)
    rows = math.ceil(count / cols)
    cell_h = tile_height_for(frame) + LABEL_HEIGHT
    return (
        cols * TILE_WIDTH + (cols - 1) * TILE_GAP,
        rows * cell_h + (rows - 1) * TILE_GAP,
    )


def _midpoint(start: int, end: int, total_frames: int) -> int:
    mid = start + (end - start) // 2
    if total_frames <= 0:
        return 0
    return max(0, min(mid, total_frames - 1))


def _seek_args(frame_index: int) -> tuple[str, ...]:
    if frame_index <= 0:
        return ()
    target = max(0.0, frame_index / FPS - 0.001)
    return ("-ss", f"{target:.6f}")


def _cached_source(path: Path, *, owner: str, cache: dict[Path, _Source]) -> _Source:
    resolved = path.resolve()
    if resolved not in cache:
        cache[resolved] = _source(resolved, [], [], owner=owner)
    return cache[resolved]


def _load_cut_words(
    project_dir: Path, snapshot: AssemblySnapshot, retained: Path,
) -> list[dict[str, Any]]:
    raw = snapshot.small_files.get("cut/cut-words.json")
    if raw is None:
        for candidate in (retained / "cut/cut-words.json", project_dir / "cut/cut-words.json"):
            if candidate.is_file():
                raw = candidate.read_bytes()
                break
    if raw is None:
        return []
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    words = data.get("words")
    return words if isinstance(words, list) else []


def _word_at(words: Sequence[dict[str, Any]], time_s: float) -> dict[str, Any] | None:
    """Return the word covering ``time_s``, else the word with the nearest start."""
    if not words:
        return None
    for word in words:
        if float(word["start"]) <= time_s < float(word["end"]):
            return {
                "text": word["text"], "id": word["id"],
                "time_s": round(float(word["start"]), 3),
            }
    for word in words:
        if float(word["start"]) <= time_s <= float(word["end"]):
            return {
                "text": word["text"], "id": word["id"],
                "time_s": round(float(word["start"]), 3),
            }
    nearest = min(
        words, key=lambda word: (abs(float(word["start"]) - time_s), float(word["start"])),
    )
    return {
        "text": nearest["text"],
        "id": nearest["id"],
        "time_s": round(float(nearest["start"]), 3),
    }


def _title_label(placement: dict[str, Any], element: ResolvedElement | None) -> str:
    display = placement.get("display_text")
    if isinstance(display, list):
        joined = " ".join(str(part).strip() for part in display if str(part).strip())
        if joined:
            return joined
    if element is not None:
        if element.kind == "title":
            lines = " ".join(str(line).strip() for line in element.payload.get("lines", []) if line)
            if lines:
                return lines
        if element.kind == "graphic" and element.payload.get("template"):
            return str(element.payload["template"])
    return str(placement["id"])


def _plan_graphics(
    snapshot: AssemblySnapshot, timeline: ResolvedTimeline,
) -> tuple[list[_Graphic], list[dict[str, str]]]:
    """Collect planned graphics in timeline order and list skipped full-frame items."""
    elements_by_id = {item.id: item for item in timeline.elements}
    orig_by_id = {item.id: item for item in snapshot.timeline.elements}
    planned: list[_Graphic] = []
    skipped: list[dict[str, str]] = []

    for placement in snapshot.title_layers:
        item_id = placement["id"]
        raw_kind = placement["kind"]
        if placement.get("letters"):
            skipped.append({
                "id": item_id, "kind": raw_kind,
                "reason": "letters layer is deliberately full frame",
            })
            continue
        if placement.get("full_frame"):
            skipped.append({
                "id": item_id, "kind": raw_kind,
                "reason": "full-frame layer is deliberately full frame",
            })
            continue
        if raw_kind == "chapter":
            skipped.append({
                "id": item_id, "kind": "chapter",
                "reason": "chapter layer is deliberately full frame",
            })
            continue
        start = placement["start_frame"]
        end = start + placement["frames"]
        kind: Literal["card", "title"] = "title" if raw_kind == "title" else "card"
        element = elements_by_id.get(item_id)
        planned.append(_Graphic(
            id=item_id,
            kind=kind,
            label=_title_label(placement, element),
            start_frame=start,
            end_frame=end,
            midpoint=_midpoint(start, end, timeline.total_frames),
            layer=placement.get("layer", "front"),
            placement=placement,
            element=element,
        ))

    for item in timeline.elements:
        if item.kind == "background":
            skipped.append({
                "id": item.id, "kind": "background",
                "reason": "background element is deliberately full frame",
            })
            continue
        if item.kind == "overlay":
            if item.payload.get("placement") == "tall_behind":
                skipped.append({
                    "id": item.id, "kind": "overlay",
                    "reason": "tall_behind overlay is deliberately full frame",
                })
                continue
            original = orig_by_id.get(item.id, item)
            label = (
                item.payload["media"].get("source_name")
                or Path(original.payload["media"]["path"]).name
            )
            planned.append(_Graphic(
                id=item.id,
                kind="overlay",
                label=label,
                start_frame=item.start_frame,
                end_frame=item.end_frame,
                midpoint=_midpoint(item.start_frame, item.end_frame, timeline.total_frames),
                layer=item.layer,
                element=item,
            ))
        elif item.kind == "insert":
            original = orig_by_id.get(item.id, item)
            label = (
                item.payload["media"].get("source_name")
                or Path(original.payload["media"]["path"]).name
            )
            planned.append(_Graphic(
                id=item.id,
                kind="insert",
                label=label,
                start_frame=item.start_frame,
                end_frame=item.end_frame,
                midpoint=_midpoint(item.start_frame, item.end_frame, timeline.total_frames),
                layer=item.layer,
                element=item,
            ))

    planned.sort(key=lambda item: (item.midpoint, item.start_frame, item.id))
    return planned, skipped


def _local_media_item(
    item: ResolvedElement, source: _Source, local_m: int, *, disable_push: bool = False,
) -> ResolvedElement:
    """Restrict a B-roll element to the single frame at ``local_m``."""
    payload = copy.deepcopy(item.payload)
    media = payload["media"]
    if not source.image:
        in_s = float(media.get("in_s", 0))
        speed = float(media.get("speed", 1))
        target_s = in_s + (local_m / FPS) * speed
        duration = source.info.video_duration_s
        if duration is not None and duration > 0:
            target_s = min(target_s, max(0.0, duration - 1.0 / FPS))
        media["in_s"] = max(0.0, target_s)
    if disable_push and payload.get("motion") == "push":
        payload["motion"] = "still"
    return replace(item, start_frame=0, end_frame=1, payload=payload)


def _render_still(
    graphic: _Graphic,
    *,
    snapshot: AssemblySnapshot,
    retained: Path,
    cut_source: _Source,
    caption_source: _Source | None,
    frame: Canvas,
    tile_h: int,
    still_out: Path,
    thumb_out: Path,
    alpha_out: Path | None,
    source_cache: dict[Path, _Source],
) -> tuple[
    np.ndarray, np.ndarray | None, _Source | None, list[tuple[int, dict[str, Any], _Source]],
]:
    """Render one full-size PNG still, 270 px thumbnail, and optional layer alpha in one call."""
    graph = _Graph()
    m = graphic.midpoint
    media_source: _Source | None = None
    window_media: list[tuple[int, dict[str, Any], _Source]] = []
    alpha_pad: str | None = None
    timeout_s = 60.0

    def cut_base() -> str:
        return graph.filter(
            graph.input(cut_source, input_args=_seek_args(m), owner="cut"),
            "trim=end_frame=1,setpts=0,setsar=1",
        )

    if graphic.kind == "insert":
        assert graphic.element is not None
        media_path = retained / graphic.element.payload["media"]["path"]
        media_source = _cached_source(media_path, owner=graphic.id, cache=source_cache)
        local_m = m - graphic.start_frame
        local_item = _local_media_item(graphic.element, media_source, local_m, disable_push=True)
        base = _insert(
            graph, media_source, local_item,
            size=(frame.width, frame.height), delivery_size=(frame.width, frame.height),
        )
        base = graph.filter(base, "trim=end_frame=1,setpts=0,setsar=1")
        timeout_s = _timeout(media_source.info.video_duration_s or 1.0)
    elif graphic.kind == "overlay":
        assert graphic.element is not None
        base = cut_base()
        media_path = retained / graphic.element.payload["media"]["path"]
        media_source = _cached_source(media_path, owner=graphic.id, cache=source_cache)
        local_m = m - graphic.start_frame
        page = graphic.element.payload.get("motion") == "scroll"
        if page:
            frames = graphic.element.end_frame - graphic.element.start_frame
            target_f = max(0, min(local_m, frames - 1)) if frames > 0 else 0
            overlay = graph.filter(
                graph.input(media_source, element=graphic.element),
                _overlay_filters(
                    media_source, graphic.element,
                    image=media_source.image, fade=False, motion=True,
                ),
            )
            overlay = graph.filter(
                overlay,
                f"trim=start_frame={target_f}:end_frame={target_f + 1},setpts=0,setsar=1",
            )
        else:
            local_item = _local_media_item(graphic.element, media_source, local_m)
            input_args = (
                ("-loop", "1", "-framerate", str(FPS))
                if media_source.image and not media_source.still
                else ()
            )
            overlay = graph.filter(
                graph.input(media_source, input_args=input_args, element=local_item),
                _overlay_filters(
                    media_source, local_item,
                    image=media_source.image, fade=False, motion=False,
                ),
            )
            overlay = graph.filter(overlay, "trim=end_frame=1,setpts=0,setsar=1")
        ox, oy, _, _ = graphic.element.payload["box_px"]
        if graphic.element.payload.get("fit", "cover") == "contain" and not page:
            content_box = _overlay_content_box(media_source.info, graphic.element)
            pad_x = int(content_box.x) - ox
            pad_y = int(content_box.y) - oy
            overlay = graph.filter(
                overlay,
                f"crop={int(content_box.w)}:{int(content_box.h)}:{pad_x}:{pad_y}:exact=1",
            )
            ox, oy = int(content_box.x), int(content_box.y)
        base = graph.filter(
            f"{base}][{overlay}",
            f"overlay=x={ox}:y={oy}:format=auto:shortest=1",
        )
        timeout_s = _timeout(media_source.info.video_duration_s or 1.0)
    else:
        assert graphic.placement is not None
        placement = graphic.placement
        base = cut_base()
        for idx, window in enumerate(placement.get("windows", [])):
            win_src_spec = window["source"]
            if win_src_spec["kind"] == "media":
                win_path = retained / win_src_spec["path"]
                win_source = _cached_source(
                    win_path, owner=f"{graphic.id} window {idx}", cache=source_cache,
                )
                window_media.append((idx, window, win_source))
            else:
                win_source = cut_source
            win_start = window["start_frame"]
            win_frames = window["frames"]
            if not (win_start <= m < win_start + win_frames):
                continue
            local_f = m - win_start
            static_window = dict(window)
            if "motion" in static_window:
                motion = static_window.pop("motion")
                static_window.update(
                    zip(("x", "y", "width", "height"), motion["to"], strict=True),
                )
                if static_window.get("fade_out_frames", 0) < 1:
                    static_window["frames"] = max(static_window["frames"], local_f + 2)
                    static_window["fade_out_frames"] = 1
            wx, wy, _, _ = _window_rect(static_window)
            win_branch = _window_clip(
                graph, win_source, static_window, owner=f"{graphic.id} window {idx}",
            )
            win_branch = graph.filter(
                win_branch,
                f"trim=start_frame={local_f}:end_frame={local_f + 1},setpts=0,setsar=1",
            )
            base = graph.filter(
                f"{base}][{win_branch}",
                f"overlay=x={wx}:y={wy}:format=auto:shortest=1",
            )
            if win_src_spec["kind"] == "media":
                timeout_s = max(timeout_s, _timeout(win_source.info.video_duration_s or 1.0))

        layer_source = _cached_source(
            retained / placement["path"], owner=placement["path"], cache=source_cache,
        )
        local_m = m - placement["start_frame"]
        layer = graph.filter(
            graph.input(layer_source, input_args=_seek_args(local_m), owner=placement["path"]),
            "trim=end_frame=1,setpts=0,setsar=1",
        )
        layer_vis, layer_alpha = f"lv{len(graph.filters)}", f"la{len(graph.filters)}"
        graph.filters.append(f"[{layer}]split=2[{layer_vis}][{layer_alpha}]")
        alpha_pad = graph.filter(layer_alpha, "format=rgba,alphaextract,format=gray")
        base = graph.filter(
            f"{base}][{layer_vis}",
            f"overlay=x={placement['x']}:y={placement['y']}:format=auto:shortest=1",
        )

    caption = snapshot.caption_layer
    if caption is not None and caption_source is not None:
        cap_start, cap_frames = caption["start_frame"], caption["frames"]
        if cap_start <= m < cap_start + cap_frames:
            cap_local = m - cap_start
            cap_branch = graph.filter(
                graph.input(
                    caption_source, input_args=_seek_args(cap_local), owner=caption["path"],
                ),
                "trim=end_frame=1,setpts=0,setsar=1",
            )
            base = graph.filter(
                f"{base}][{cap_branch}",
                f"overlay=x={caption['x']}:y={caption['y']}:format=auto:shortest=1",
            )

    rgb = graph.filter(base, "format=rgb24")
    full_pad, thumb_in = f"full{len(graph.filters)}", f"ti{len(graph.filters)}"
    graph.filters.append(f"[{rgb}]split=2[{full_pad}][{thumb_in}]")
    thumb_pad = graph.filter(
        thumb_in, f"scale={TILE_WIDTH}:{tile_h}:flags=area,format=rgb24",
    )

    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "1",
        *graph.inputs, "-filter_complex", ";".join(graph.filters),
        "-map", f"[{full_pad}]", "-an", "-frames:v", "1", "-threads", "1",
        "-update", "1", str(still_out),
        "-map", f"[{thumb_pad}]", "-an", "-frames:v", "1",
        "-pix_fmt", "rgb24", "-f", "rawvideo", str(thumb_out),
    ]
    if alpha_pad is not None and alpha_out is not None:
        command.extend([
            "-map", f"[{alpha_pad}]", "-an", "-frames:v", "1",
            "-pix_fmt", "gray", "-f", "rawvideo", str(alpha_out),
        ])
    ffmpeg.run(command, timeout_s=timeout_s)

    thumb_bytes = thumb_out.read_bytes()
    expected_thumb = TILE_WIDTH * tile_h * 3
    if len(thumb_bytes) != expected_thumb:
        raise ValueError(
            f"{graphic.id}: expected {expected_thumb} thumbnail bytes, got {len(thumb_bytes)}",
        )
    thumb = np.frombuffer(thumb_bytes, dtype=np.uint8).reshape(tile_h, TILE_WIDTH, 3).copy()

    alpha: np.ndarray | None = None
    if alpha_pad is not None and alpha_out is not None:
        assert graphic.placement is not None
        width, height = graphic.placement["width"], graphic.placement["height"]
        alpha_bytes = alpha_out.read_bytes()
        expected_alpha = width * height
        if len(alpha_bytes) != expected_alpha:
            raise ValueError(
                f"{graphic.id}: expected {expected_alpha} alpha bytes, got {len(alpha_bytes)}",
            )
        alpha = np.frombuffer(alpha_bytes, dtype=np.uint8).reshape(height, width).copy()

    return thumb, alpha, media_source, window_media


def _alpha_box(
    alpha: np.ndarray, *, offset_x: int, offset_y: int, region: Box | None = None,
) -> Box | None:
    height, width = alpha.shape
    if region is not None:
        left = max(0, int(region.x - offset_x))
        top = max(0, int(region.y - offset_y))
        right = min(width, int(region.x1 - offset_x))
        bottom = min(height, int(region.y1 - offset_y))
        if right <= left or bottom <= top:
            return None
        view = alpha[top:bottom, left:right]
    else:
        left = top = 0
        view = alpha
    rows, cols = np.nonzero(view >= ALPHA_THRESHOLD)
    if not rows.size:
        return None
    min_x, min_y = int(cols.min()), int(rows.min())
    return Box(
        offset_x + left + min_x,
        offset_y + top + min_y,
        int(cols.max()) - min_x + 1,
        int(rows.max()) - min_y + 1,
    )


def _union_box(boxes: Sequence[Box]) -> Box | None:
    if not boxes:
        return None
    left = min(box.x for box in boxes)
    top = min(box.y for box in boxes)
    right = max(box.x1 for box in boxes)
    bottom = max(box.y1 for box in boxes)
    return Box(left, top, right - left, bottom - top)


def _overlay_content_box(info: ffmpeg.MediaInfo, item: ResolvedElement) -> Box:
    """Return an overlay's visible content box on the canvas."""
    x, y, width, height = item.payload["box_px"]
    if (
        item.payload.get("fit", "cover") == "contain"
        and item.payload.get("motion") != "scroll"
        and item.payload.get("placement") != "tall_behind"
    ):
        fitted_w, fitted_h = _overlay_size(info, item)
        return Box(
            x + (width - fitted_w) // 2,
            y + (height - fitted_h) // 2,
            fitted_w,
            fitted_h,
        )
    return Box(x, y, width, height)


def _drawn_boxes_for(
    graphic: _Graphic,
    alpha: np.ndarray | None,
    frame: Canvas,
    *,
    media_source: _Source | None = None,
) -> tuple[list[Box], Box | None]:
    """Return check boxes and the summary box for one graphic at its midpoint."""
    if graphic.kind == "insert":
        box = Box(0, 0, frame.width, frame.height)
        return [box], box
    if graphic.kind == "overlay":
        assert graphic.element is not None and media_source is not None
        box = _overlay_content_box(media_source.info, graphic.element)
        return [box], box
    assert graphic.placement is not None and alpha is not None
    placement = graphic.placement
    if "parts" in placement:
        boxes = [
            found
            for part in placement["parts"]
            if (found := _alpha_box(
                alpha, offset_x=placement["x"], offset_y=placement["y"],
                region=Box(part["x"], part["y"], part["width"], part["height"]),
            )) is not None
        ]
        return boxes, _union_box(boxes)
    found = _alpha_box(alpha, offset_x=placement["x"], offset_y=placement["y"])
    if found is None:
        return [], None
    return [found], found


def _subject(graphic: _Graphic, word: dict[str, Any] | None, time_s: float) -> str:
    noun = _NOUNS[graphic.kind]
    stamp = watch_images.format_time(time_s)
    if word is not None:
        return f'{noun} "{graphic.id}" on "{word["text"]}" ({stamp})'
    return f'{noun} "{graphic.id}" ({stamp})'


def _join_edges(edges: Sequence[str]) -> str:
    if len(edges) == 1:
        return f"{edges[0]} edge"
    if len(edges) == 2:
        return f"{edges[0]} and {edges[1]} edges"
    return f"{', '.join(edges[:-1])} and {edges[-1]} edges"


def _check_frame(boxes: Sequence[Box], frame: Canvas, subject: str) -> dict[str, str]:
    if not boxes:
        return {
            "check": "stills.frame",
            "status": "skipped",
            "message": f"{subject} has no opaque pixels at midpoint.",
        }
    crossed: list[str] = []
    for edge, hit in (
        ("left", any(box.x < 0 for box in boxes)),
        ("top", any(box.y < 0 for box in boxes)),
        ("right", any(box.x1 > frame.width for box in boxes)),
        ("bottom", any(box.y1 > frame.height for box in boxes)),
    ):
        if hit:
            crossed.append(edge)
    if crossed:
        return {
            "check": "stills.frame",
            "status": "fail",
            "message": f"{subject} is cut off at the {_join_edges(crossed)}.",
        }
    return {
        "check": "stills.frame",
        "status": "pass",
        "message": f"{subject} fits inside the {frame.width}x{frame.height} frame.",
    }


def _check_safe_area(
    graphic: _Graphic,
    boxes: Sequence[Box],
    frame: Canvas,
    *,
    platform: str,
    subject: str,
) -> dict[str, str]:
    if graphic.kind == "insert":
        return {
            "check": "stills.safe_area",
            "status": "skipped",
            "message": f"{subject} is a full-frame insert; safe area skipped.",
        }
    if not is_vertical(frame.width, frame.height):
        return {
            "check": "stills.safe_area",
            "status": "skipped",
            "message": "Not a 9:16 canvas; safe area skipped.",
        }
    if not boxes:
        return {
            "check": "stills.safe_area",
            "status": "skipped",
            "message": f"{subject} has no opaque pixels at midpoint.",
        }
    pieces = [
        (graphic.id if idx == 0 else f"{graphic.id}#{idx + 1}", box)
        for idx, box in enumerate(boxes)
    ]
    layout_doc = {
        "schema": LAYOUT_SCHEMA,
        "width": frame.width,
        "height": frame.height,
        "measured": False,
        "reason": "stills check",
        "captions": [],
        "elements": [
            {
                "id": piece_id,
                "kind": graphic.kind,
                **box.to_dict(),
                "start_frame": graphic.midpoint,
                "end_frame": graphic.midpoint + 1,
            }
            for piece_id, box in pieces
        ],
        "clearance_px": DEFAULT_FACE_CLEARANCE_PX,
        "caption_gap_px": DEFAULT_CAPTION_GAP_PX,
        "hair": DEFAULT_HAIR.to_dict(),
    }
    record = LayoutRecord(
        layout=Layout.from_dict(layout_doc),
        measured=False,
        reason="stills check",
        words={},
        element_ids={piece_id: graphic.id for piece_id, _ in pieces},
        labels={piece_id: graphic.label for piece_id, _ in pieces} if graphic.label else {},
    )
    findings, _ = check_safe_area(record, fps=FPS, platform=platform)
    if not findings:
        return {
            "check": "stills.safe_area",
            "status": "pass",
            "message": f"{subject} is inside the safe area.",
        }
    status = "fail" if any(item.severity == "fail" for item in findings) else "warn"
    details: list[str] = []
    for item in findings:
        if item.severity != status:
            continue
        detail = item.message.split(": ", 1)[1] if ": " in item.message else item.message
        if detail not in details:
            details.append(detail)
    return {
        "check": "stills.safe_area",
        "status": status,
        "message": f"{subject} is outside the safe area: {' '.join(details)}",
    }


def _check_whole(
    graphic: _Graphic,
    *,
    frame: Canvas,
    media_source: _Source | None,
    window_media: Sequence[tuple[int, dict[str, Any], _Source]],
    subject: str,
) -> dict[str, str]:
    if graphic.kind == "insert":
        assert graphic.element is not None and media_source is not None
        media = graphic.element.payload["media"]
        fit = insert_fit(media, media_source.info, (frame.width, frame.height))
        if fit == "split":
            return {
                "check": "stills.whole",
                "status": "skipped",
                "message": f"{subject} uses split framing; whole-frame check skipped.",
            }
        crop = media.get("crop") if fit == "crop" else None
        assert media_source.info.width is not None and media_source.info.height is not None
        vx, vy = visible_fraction(
            media_source.info.width, media_source.info.height,
            frame.width, frame.height, fit, crop=crop,
        )
        if fit == "crop":
            if vx < WHOLE_MIN or vy < WHOLE_MIN:
                axis = "width" if vx <= vy else "height"
                pct = round(min(vx, vy) * 100)
                detail = f"showing {pct}% of its {axis}"
            elif crop is not None and (
                crop[2] < media_source.info.width or crop[3] < media_source.info.height
            ):
                ox = vx * (float(crop[2]) / media_source.info.width)
                oy = vy * (float(crop[3]) / media_source.info.height)
                axis = "width" if ox <= oy else "height"
                pct = round(min(ox, oy) * 100)
                detail = f"showing {pct}% of its {axis}"
            else:
                detail = "showing 100% of its width and height"
            return {
                "check": "stills.whole",
                "status": "warn",
                "message": f"{subject} uses an explicit crop ({detail}).",
            }
        if vx < WHOLE_MIN or vy < WHOLE_MIN:
            axis = "width" if vx <= vy else "height"
            pct = round(min(vx, vy) * 100)
            return {
                "check": "stills.whole",
                "status": "fail",
                "message": (
                    f"{subject} shows {pct}% of its {axis}: the clip is cropped to fit the frame. "
                    "Show it whole (fit contain or media with the frame's shape)."
                ),
            }
        return {
            "check": "stills.whole",
            "status": "pass",
            "message": f"{subject} shows the clip whole.",
        }

    if graphic.kind == "overlay":
        assert graphic.element is not None and media_source is not None
        if graphic.element.payload.get("motion") == "scroll":
            return {
                "check": "stills.whole",
                "status": "skipped",
                "message": (
                    f"{subject} scrolls vertically through its box; whole-frame check skipped."
                ),
            }
        fit = graphic.element.payload.get("fit", "cover")
        _, _, dw, dh = graphic.element.payload["box_px"]
        assert media_source.info.width is not None and media_source.info.height is not None
        vx, vy = visible_fraction(media_source.info.width, media_source.info.height, dw, dh, fit)
        if vx < WHOLE_MIN or vy < WHOLE_MIN:
            axis = "width" if vx <= vy else "height"
            pct = round(min(vx, vy) * 100)
            return {
                "check": "stills.whole",
                "status": "fail",
                "message": (
                    f"{subject} shows {pct}% of its {axis}: the clip is cropped to fit its box. "
                    "Show it whole (fit contain or a box with the clip's shape)."
                ),
            }
        return {
            "check": "stills.whole",
            "status": "pass",
            "message": f"{subject} shows the clip whole.",
        }

    assert graphic.placement is not None
    windows = graphic.placement.get("windows", [])
    if not windows:
        return {
            "check": "stills.whole",
            "status": "skipped",
            "message": f"{subject} has no media windows; whole-frame check skipped.",
        }
    if not window_media:
        return {
            "check": "stills.whole",
            "status": "skipped",
            "message": f"{subject} uses self clips only; whole-frame check skipped.",
        }
    failures: list[str] = []
    for idx, window, win_source in window_media:
        assert win_source.info.width is not None and win_source.info.height is not None
        if "motion" in window:
            dw, dh = window["motion"]["to"][2], window["motion"]["to"][3]
        else:
            dw, dh = window["width"], window["height"]
        vx, vy = visible_fraction(
            win_source.info.width, win_source.info.height, dw, dh, "cover",
            crop=window["source"].get("crop"),
        )
        if vx < WHOLE_MIN or vy < WHOLE_MIN:
            axis = "width" if vx <= vy else "height"
            pct = round(min(vx, vy) * 100)
            failures.append(
                f"{subject} window {idx} shows {pct}% of its {axis}: the clip is cropped to fit "
                "its box. Show it whole (crop or match the window's shape)."
            )
    if failures:
        return {
            "check": "stills.whole",
            "status": "fail",
            "message": " ".join(failures),
        }
    return {
        "check": "stills.whole",
        "status": "pass",
        "message": f"{subject} shows its window clips whole.",
    }


def _nearest_face_frame(faces: FacesData, target_s: float) -> int:
    count = len(faces.frames)
    pos = bisect_left(range(count), target_s, key=faces.time_at)
    if pos == 0:
        return 0
    if pos >= count:
        return count - 1
    before, after = pos - 1, pos
    if abs(faces.time_at(after) - target_s) < abs(target_s - faces.time_at(before)):
        return after
    return before


def _strictly_overlaps(a: Box, b: Box) -> bool:
    return a.w > 0 and a.h > 0 and b.w > 0 and b.h > 0 and gap_px(a, b) < 0


def _mapped_faces(
    root: Path, retained: Path, timeline: ResolvedTimeline,
) -> tuple[FacesData | None, str | None]:
    """Read cached cut faces read-only and map them through the finished picture."""
    cached = cached_cut_faces(root, retained / "cut/cut.mp4")
    if cached is None or cached.status != "measured":
        return None, None
    try:
        mapped = picture_faces(root, timeline, cut=cached)
    except (YapError, OSError, ValueError, KeyError, TypeError) as exc:
        return None, str(exc) or type(exc).__name__
    if mapped.status != "measured":
        return None, mapped.reason
    return mapped, None


def _check_face(
    graphic: _Graphic,
    boxes: Sequence[Box],
    frame: Canvas,
    faces: FacesData | None,
    subject: str,
    *,
    faces_reason: str | None = None,
) -> dict[str, str]:
    if graphic.kind == "insert":
        return {
            "check": "stills.face",
            "status": "skipped",
            "message": f"{subject} is a full-frame insert; face check skipped.",
        }
    if graphic.kind == "card" and graphic.layer == "behind":
        return {
            "check": "stills.face",
            "status": "skipped",
            "message": f"{subject} is on the behind layer; face check skipped.",
        }
    if faces is None or faces.status != "measured" or not faces.frames:
        reason = faces_reason or (faces.reason if faces is not None else None)
        message = f"faces not measured: {reason}" if reason else "faces not measured"
        return {
            "check": "stills.face",
            "status": "skipped",
            "message": message,
        }
    check_boxes = list(boxes)
    if (
        frame.width > frame.height
        and graphic.placement is not None
        and graphic.placement.get("clearance", {}).get("box")
    ):
        cbox = graphic.placement["clearance"]["box"]
        check_boxes = [Box(cbox["x"], cbox["y"], cbox["w"], cbox["h"])]
    if not check_boxes:
        return {
            "check": "stills.face",
            "status": "skipped",
            "message": f"{subject} has no opaque pixels at midpoint.",
        }
    sample = _nearest_face_frame(faces, graphic.midpoint / FPS)
    for face in faces.frames[sample]:
        if any(_strictly_overlaps(box, face.box) for box in check_boxes):
            fb = face.box
            return {
                "check": "stills.face",
                "status": "fail",
                "message": (
                    f"{subject} covers the face at "
                    f"({round(fb.x)}, {round(fb.y)}, {round(fb.w)}x{round(fb.h)})."
                ),
            }
    return {
        "check": "stills.face",
        "status": "pass",
        "message": f"{subject} clears the face.",
    }


def _still_status(checks: Sequence[dict[str, str]]) -> Literal["pass", "warn", "fail"]:
    statuses = {item["status"] for item in checks}
    if "fail" in statuses:
        return "fail"
    if "warn" in statuses:
        return "warn"
    return "pass"


def _compose_sheet(
    stills: Sequence[dict[str, Any]],
    thumbnails: Sequence[np.ndarray],
    frame: Canvas,
) -> np.ndarray:
    """Compose tiles in 4-column rows with 4 px status borders and bitmap labels."""
    sheet_w, sheet_h = sheet_dimensions(len(stills), frame)
    tile_h = tile_height_for(frame)
    cell_h = tile_h + LABEL_HEIGHT
    cols = min(COLUMNS, len(stills))
    canvas_rgb = np.full((sheet_h, sheet_w, 3), watch_images.BACKGROUND, dtype=np.uint8)
    for pos, (still, thumb) in enumerate(zip(stills, thumbnails, strict=True)):
        row, col = divmod(pos, cols)
        y0 = row * (cell_h + TILE_GAP)
        x0 = col * (TILE_WIDTH + TILE_GAP)
        region = canvas_rgb[y0 : y0 + cell_h, x0 : x0 + TILE_WIDTH]
        region[:tile_h] = thumb
        colour = BORDER_COLOURS[still["status"]]
        region[:BORDER_PX] = colour
        region[tile_h - BORDER_PX : tile_h] = colour
        region[:tile_h, :BORDER_PX] = colour
        region[:tile_h, TILE_WIDTH - BORDER_PX :] = colour
        label = f"{still['index']} {watch_images.format_time(still['frame'] / FPS)}"
        watch_images.draw_label(region[tile_h:], label)
    return canvas_rgb


def _previously_owned(stills_dir: Path) -> set[str]:
    names: set[str] = set()
    for record_path in (stills_dir / "stills.json", stills_dir / "receipt.pending.json"):
        if not record_path.is_file():
            continue
        try:
            data = json.loads(record_path.read_bytes())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("outputs"), list):
            continue
        for entry in data["outputs"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                continue
            name = Path(entry["path"]).name
            if _OWNED_PNG.fullmatch(name):
                names.add(name)
    return names


def _publish_stills(
    stills_dir: Path, staged_files: dict[str, Path], document: dict[str, Any],
) -> None:
    """Atomically replace stills PNGs and stills.json with crash-safe ownership tracking."""
    stills_json = stills_dir / "stills.json"
    pending_path = stills_dir / "receipt.pending.json"
    old_names = _previously_owned(stills_dir)
    to_remove = sorted(old_names - set(staged_files))
    existing_owners = tuple(path for path in (stills_json, pending_path) if path.is_file())

    for name in (*sorted(staged_files), *to_remove):
        target = stills_dir / name
        if target.exists():
            paths.validate_output(target, owner_receipts=existing_owners)
    paths.validate_output(stills_json)
    paths.validate_output(pending_path)

    hashes = {name: receipt.sha256_file(path) for name, path in sorted(staged_files.items())}
    folder = stills_dir.name
    pending_outputs: list[dict[str, Any]] = []
    for name in sorted(staged_files):
        target = stills_dir / name
        pending_outputs.append({
            "path": f"{folder}/{name}",
            "old_sha256": receipt.sha256_file(target) if target.exists() else None,
            "new_sha256": hashes[name],
        })
    for name in to_remove:
        target = stills_dir / name
        if target.exists():
            pending_outputs.append({
                "path": f"{folder}/{name}",
                "old_sha256": receipt.sha256_file(target),
                "new_sha256": None,
            })

    paths.atomic_write_text(
        pending_path,
        json.dumps({"schema": "yap-studio/stage-pending@1", "outputs": pending_outputs}) + "\n",
    )
    owners = (stills_json, pending_path) if stills_json.is_file() else (pending_path,)
    for name, staged in sorted(staged_files.items()):
        with paths.atomic_output(stills_dir / name, owner_receipts=owners) as temporary:
            shutil.copyfile(staged, temporary)
    for name in to_remove:
        target = stills_dir / name
        if target.exists():
            paths.validate_output(target, owner_receipts=owners)
            target.unlink()

    document["outputs"] = [{"path": name, "sha256": hashes[name]} for name in sorted(staged_files)]
    paths.atomic_write_text(
        stills_json,
        json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )
    pending_path.unlink(missing_ok=True)


def make_stills(
    project_dir: Path,
    snapshot: AssemblySnapshot,
    retained: Path,
    timeline: ResolvedTimeline,
    *,
    frame: Canvas | None = None,
    platform: str = "none",
) -> dict[str, Any]:
    """Build per-graphic midpoint stills, run placement checks, and write PROJECT/stills/."""
    started = time.monotonic()
    root = Path(project_dir).resolve()
    retained = Path(retained).resolve()
    if frame is None:
        project_data = json.loads(snapshot.small_files.get("project.json", b"{}"))
        frame = canvas(project_data.get("shape", "vertical"))

    with paths.operation():
        stills_dir = paths.validate_output_dir(root / "stills")
        words = _load_cut_words(root, snapshot, retained)
        planned, skipped = _plan_graphics(snapshot, timeline)
        tile_h = tile_height_for(frame)

        source_cache: dict[Path, _Source] = {}
        cut_path = retained / (snapshot.picture or "cut/cut.mp4")
        cut_source = _cached_source(cut_path, owner="cut", cache=source_cache) if planned else None
        caption_source = (
            _cached_source(
                retained / snapshot.caption_layer["path"],
                owner=snapshot.caption_layer["path"],
                cache=source_cache,
            )
            if planned and snapshot.caption_layer is not None
            else None
        )
        faces, faces_reason = _mapped_faces(root, retained, timeline) if planned else (None, None)

        stills: list[dict[str, Any]] = []
        thumbnails: list[np.ndarray] = []

        with tempfile.TemporaryDirectory(prefix=".stills-", dir=stills_dir) as tmp_dir:
            staging = Path(tmp_dir)
            staged_files: dict[str, Path] = {}

            for index, graphic in enumerate(planned, 1):
                assert cut_source is not None
                name = f"{index:03d}.png"
                still_out = staging / name
                thumb_out = staging / f"{index:03d}.rgb"
                alpha_out = (
                    staging / f"{index:03d}.gray"
                    if graphic.kind in {"card", "title"}
                    else None
                )
                thumb, alpha, media_source, window_media = _render_still(
                    graphic,
                    snapshot=snapshot,
                    retained=retained,
                    cut_source=cut_source,
                    caption_source=caption_source,
                    frame=frame,
                    tile_h=tile_h,
                    still_out=still_out,
                    thumb_out=thumb_out,
                    alpha_out=alpha_out,
                    source_cache=source_cache,
                )
                boxes, summary_box = _drawn_boxes_for(
                    graphic, alpha, frame, media_source=media_source,
                )
                exact_time_s = graphic.midpoint / FPS
                word = _word_at(words, exact_time_s)
                subject = _subject(graphic, word, exact_time_s)
                checks = [
                    _check_frame(boxes, frame, subject),
                    _check_safe_area(graphic, boxes, frame, platform=platform, subject=subject),
                    _check_whole(
                        graphic, frame=frame, media_source=media_source,
                        window_media=window_media, subject=subject,
                    ),
                    _check_face(
                        graphic, boxes, frame, faces, subject, faces_reason=faces_reason,
                    ),
                ]
                status = _still_status(checks)
                stills.append({
                    "index": index,
                    "id": graphic.id,
                    "kind": graphic.kind,
                    "label": graphic.label,
                    "frame": graphic.midpoint,
                    "time_s": round(exact_time_s, 3),
                    "word": word,
                    "box": summary_box.to_dict() if summary_box is not None else None,
                    "image": f"stills/{name}",
                    "checks": checks,
                    "status": status,
                })
                thumbnails.append(thumb)
                staged_files[name] = still_out

            sheet_rel: str | None = None
            if stills:
                sheet_rgb = _compose_sheet(stills, thumbnails, frame)
                sheet_staged = staging / "sheet.png"
                sheet_staged.write_bytes(watch_images.png_bytes(sheet_rgb))
                staged_files["sheet.png"] = sheet_staged
                sheet_rel = "stills/sheet.png"

            document: dict[str, Any] = {
                "schema": SCHEMA,
                "frames_total": timeline.total_frames,
                "seconds": round(time.monotonic() - started, 3),
                "sheet": sheet_rel,
                "stills": stills,
                "skipped": skipped,
                "failed": sum(1 for item in stills if item["status"] == "fail"),
                "warned": sum(1 for item in stills if item["status"] == "warn"),
            }
            _publish_stills(stills_dir, staged_files, document)

    return document
