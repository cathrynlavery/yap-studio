"""Composite opt-in hook treatments and retain their measured render receipt."""

from __future__ import annotations

import json
import re
import string
import unicodedata
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from yap_studio import ffmpeg, paths
from yap_studio.errors import InputError, OutputPathError, ValidationError
from yap_studio.matte.check import measure_behind_layers
from yap_studio.matte.composite import CardOverlay, _matte_path, composite_video
from yap_studio.project.model import load_words
from yap_studio.receipt import sha256_file
from yap_studio.text_hook import unspoken_numbers
from yap_studio.treatments.layers import render_layers, verify_font
from yap_studio.treatments.model import BehindWordsBeat, Plan, TextBoxBeat, frame_windows, load_plan

RECEIPT_SCHEMA = "yap-studio/hook-treatments-receipt@1"


def _normalise(token: str) -> str:
    def punctuation(char: str) -> bool:
        return char in string.punctuation or unicodedata.category(char).startswith("P")

    while token and punctuation(token[0]):
        token = token[1:]
    while token and punctuation(token[-1]):
        token = token[:-1]
    return token.lower()


def _missing_word(text: str, spoken: str) -> str | None:
    vocabulary = {_normalise(token) for token in spoken.split()}
    for raw in text.split():
        token = _normalise(raw)
        if not token:
            continue
        if re.fullmatch(r"\d+(?:[,.]\d+)*", token):
            if unspoken_numbers(raw, spoken):
                return raw
            if token in vocabulary or not unspoken_numbers(text, spoken):
                continue
        if token in vocabulary:
            continue
        if "-" in token and all(part in vocabulary for part in token.split("-")):
            continue
        return raw
    return None


def _ground(plan: Plan, words: Path) -> None:
    transcript = load_words(paths.validate_input(words))
    spoken = " ".join(word.text for word in transcript.words)
    for i, beat in enumerate(plan.beats):
        if isinstance(beat, BehindWordsBeat):
            for k, word in enumerate(beat.words):
                location = f"beats[{i}].words[{k}]"
                missing = _missing_word(word.text, spoken)
                if missing:
                    raise ValidationError(location, f"word {missing!r} is not in the transcript")
                nearby = " ".join(item.text for item in transcript.words
                                  if abs(item.start - word.start_s) <= 1.0)
                if _missing_word(word.text, nearby):
                    raise ValidationError(
                        location, f"word {word.text!r} must be spoken within 1.0 s of start_s"
                    )
        else:
            for k, line in enumerate(beat.lines):
                missing = _missing_word(line, spoken)
                if missing:
                    raise ValidationError(
                        f"beats[{i}].lines[{k}]", f"word {missing!r} is not in the transcript"
                    )


def _plate_info(plate: Path) -> ffmpeg.MediaInfo:
    info = ffmpeg.probe(paths.validate_input(plate), count_frames=True)
    if (not info.has_video or not info.video_frames or not info.width or not info.height
            or info.fps is None or info.fps <= 0):
        raise InputError(str(plate), "treatments need video with a known frame count and fps")
    return info


def check_treatments(
    plan_path: Path, *, plate: Path | None = None, words: Path | None = None,
) -> dict[str, Any]:
    """Validate a plan and its libass fonts, optionally against a plate clock and transcript."""
    with paths.operation():
        plan = load_plan(plan_path)
        windows = None
        fps = Fraction(30)
        if plate is not None:
            info = _plate_info(plate)
            fps = info.fps
            windows = [asdict(window)
                       for window in frame_windows(plan, info.fps, info.video_frames)]
        if words is not None:
            _ground(plan, words)
        for style_key in dict.fromkeys(
            "box_font" if isinstance(beat, TextBoxBeat) else
            "word_font" if isinstance(beat, BehindWordsBeat) else "reveal_font"
            for beat in plan.beats
        ):
            verify_font(getattr(plan.style, style_key), style_key, fps)
        return {"valid": True, "beats": len(plan.beats), "grounded": words is not None,
                "frame_windows": windows,
                "message": ("plan has no beats; nothing to render"
                            if not plan.beats else "plan valid")}


def render_treatments(
    plate: Path, plan_path: Path, out: Path, *, matte_dir: Path | None,
    words: Path | None = None, caption_top: int | None = None, receipt: Path | None = None,
) -> dict[str, Any]:
    """Render, check behind-layer ink, and atomically write a receipt; remove rejected output."""
    with paths.operation():
        plan = load_plan(plan_path)
        if not plan.beats:
            raise ValidationError("plan", "plan has no beats; nothing to render")
        info = _plate_info(plate)
        windows = frame_windows(plan, info.fps, info.video_frames)
        behind = any(window.placement == "behind_head" for window in windows)
        matte = None
        if behind:
            if matte_dir is None:
                raise ValidationError("matte", "behind treatments require a usable --matte")
            matte = _matte_path(plate, info, matte_dir)
            if matte is None:
                raise ValidationError(
                    "matte", "behind treatments require a usable matte; unavailable"
                )
        if words is not None:
            _ground(plan, words)
        receipt = receipt if receipt is not None else Path(f"{out}.treatments.json")
        if receipt.resolve() == out.resolve():
            raise OutputPathError("Receipt and video output paths must differ.")
        paths.validate_output(out, allowed_existing_suffixes=frozenset())
        paths.validate_output(receipt)
        out.parent.mkdir(parents=True, exist_ok=True)
        plan_hash, plate_hash = sha256_file(plan_path), sha256_file(plate)
        matte_hash = sha256_file(matte) if matte is not None else None
        with TemporaryDirectory(prefix=".treatments-", dir=out.parent) as temporary:
            root = Path(temporary)
            layers = {layer.key: layer for layer in render_layers(
                plan, windows, width=info.width, height=info.height, fps=info.fps,
                out_dir=root, caption_top=caption_top,
            )}
            # The compositor draws behind cards first, then front cards, preserving each order.
            draw_windows = sorted(windows, key=lambda window: window.placement == "front")
            cards = tuple(CardOverlay(
                f"{window.layer_key}@{window.start_frame}", layers[window.layer_key].path,
                layers[window.layer_key].x, layers[window.layer_key].y,
                layers[window.layer_key].width, layers[window.layer_key].height,
                window.start_frame, window.end_frame, window.placement,
            ) for window in draw_windows)
            result = composite_video(plate, cards, out, matte_dir=matte_dir)
            try:
                if behind and not result.matte_used:
                    raise ValidationError("matte", "compositor did not use the required matte")
                records = measure_behind_layers(root, matte, info, [
                    {"id": card.id, "path": str(card.layer.relative_to(root)),
                     "x": card.x, "y": card.y, "width": card.width, "height": card.height,
                     "start_frame": card.start_frame,
                     "frames": card.end_frame - card.start_frame, "layer_start_frame": 0}
                    for card in cards if card.placement == "behind_head"
                ], report_worst=True, require_ink=True) if behind else ()
                visible = {record["id"]: record["worst_visible_share"] for record in records}
                for i, beat in enumerate(plan.beats):
                    if isinstance(beat, BehindWordsBeat):
                        for k, word in enumerate(beat.words):
                            window = next(w for w in windows if w.layer_key == f"{beat.id}/word{k}")
                            share = visible[f"{window.layer_key}@{window.start_frame}"]
                            if share < 0.5:
                                error = ValidationError(
                                    f"beats[{i}].words[{k}]",
                                    f"word {word.text!r} worst visible share "
                                    f"{share:.4f} is below 0.5",
                                )
                                error.suggested_action = "Move y or pick a different word."
                                raise error
                beats = []
                for beat in plan.beats:
                    beat_layers = []
                    for order, (window, card) in enumerate(zip(draw_windows, cards, strict=True)):
                        if window.beat_id != beat.id:
                            continue
                        layer = layers[window.layer_key]
                        beat_layers.append({
                            "id": card.id, "key": layer.key, "draw_order": order,
                            "box": list(layer.box), "painted": list(layer.painted),
                            "x": layer.x, "y": layer.y,
                            "width": layer.width, "height": layer.height,
                            "placement": card.placement, "start_frame": card.start_frame,
                            "end_frame": card.end_frame, "fonts": list(layer.fonts),
                            "size_px": layer.size_px, "worst_visible_share": visible.get(card.id),
                        })
                    beats.append({
                        "id": beat.id, "treatment": beat.treatment,
                        "look": getattr(beat, "look", None),
                        "frame_windows": [asdict(w) for w in windows if w.beat_id == beat.id],
                        "layers": beat_layers,
                    })
                report = {
                    "schema": RECEIPT_SCHEMA,
                    "plan": {"path": str(plan_path), "sha256": plan_hash},
                    "plate": {"path": str(plate), "sha256": plate_hash,
                              "frames": info.video_frames, "fps": str(info.fps)},
                    "matte_sha256": matte_hash,
                    "output": {"path": str(out), "sha256": sha256_file(out),
                               "frames": result.frames},
                    "captions": "not burned", "grounded": words is not None, "beats": beats,
                    "warnings": list(result.warnings),
                }
                with paths.atomic_output(receipt) as pending:
                    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
            except BaseException:
                out.unlink(missing_ok=True)
                raise
        return report
