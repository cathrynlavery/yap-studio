"""Convert renderer alpha clips through RGB to tagged BT.709."""

from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

from yap_studio import ffmpeg, paths
from yap_studio.errors import ProcessingError, ValidationError

_BT709_FILTER = (
    "scale=in_color_matrix={input_matrix}:in_range=tv:out_range=pc:"
    "flags=accurate_rnd+full_chroma_int,format=rgba64le,"
    "scale=out_color_matrix=bt709:out_range=tv:"
    "flags=accurate_rnd+full_chroma_int,format=yuva444p10le,"
    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
)


def _require_frames(info: ffmpeg.MediaInfo, frames: int) -> None:
    if info.video_frames != frames:
        error = ProcessingError(
            "verify alpha clip",
            -1,
            f"Expected {frames} frames, got {info.video_frames}.",
            code="layer_frame_mismatch",
        )
        error.suggested_action = "Correct the composition duration and render the layer again."
        raise error


def _verify_output(path: Path, frames: int) -> ffmpeg.MediaInfo:
    converted = ffmpeg.probe(path)
    _require_frames(converted, frames)
    tags = (converted.color_space, converted.color_transfer, converted.color_primaries)
    if tags != ("bt709", "bt709", "bt709") or not re.fullmatch(
        r"yuva444p1\dle", converted.pix_fmt or ""
    ):
        error = ProcessingError(
            "verify alpha clip",
            -1,
            f"Expected BT.709 alpha, got tags {tags} and format {converted.pix_fmt}.",
            code="layer_colour_tags",
        )
        error.suggested_action = "Check ffmpeg's ProRes 4444 support and render again."
        raise error
    return converted


def _deadline(info: ffmpeg.MediaInfo, frames: int, timeout_s: float | None) -> float:
    if timeout_s is not None:
        return timeout_s
    duration = info.video_duration_s or info.duration_s or frames / 30
    return 120 + duration * (info.width or 1) * (info.height or 1) / 2e6


def _concat_quote(path: Path) -> str:
    return str(path).replace("'", "'\\''")


def convert_to_bt709(src: Path, out: Path, *, frames: int, timeout_s: float | None = None) -> Path:
    """Atomically publish a BT.709 ProRes 4444 clip after verifying frames and tags."""
    if frames < 1:
        raise ValueError("frames must be positive")
    if out.suffix.lower() != ".mov":
        raise ValidationError("out", "alpha clips require a .mov suffix")
    with paths.operation():
        source = paths.validate_input(src)
        info = ffmpeg.probe(source)
        _require_frames(info, frames)
        if info.color_space == "bt709":
            input_matrix = "bt709"
        elif info.color_space in {None, "unknown", "bt470bg", "smpte170m"}:
            input_matrix = "bt601"
        else:
            error = ProcessingError(
                "convert alpha clip",
                -1,
                f"Unsupported source colour matrix: {info.color_space}.",
                code="layer_colour_tags",
            )
            error.suggested_action = "Render the layer with a BT.709 or BT.601 colour matrix."
            raise error
        deadline = _deadline(info, frames, timeout_s)
        with paths.atomic_output(out, allowed_existing_suffixes=frozenset()) as temporary:
            ffmpeg.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-an",
                    "-vf",
                    _BT709_FILTER.format(input_matrix=input_matrix),
                    "-c:v",
                    "prores_ks",
                    "-profile:v",
                    "4444",
                    "-pix_fmt",
                    "yuva444p10le",
                    "-vendor",
                    "apl0",
                    str(temporary),
                ],
                timeout_s=deadline,
            )
            _verify_output(temporary, frames)
    return out


def splice(
    base: Path,
    middle: Path,
    out: Path,
    *,
    start: int,
    end: int,
    frames: int,
    timeout_s: float | None = None,
    work_dir: Path | None = None,
) -> Path:
    """Splice middle over base[start:end] by stream copy and verify frames and tags."""
    if type(frames) is not int or frames < 1:
        raise ValueError("frames must be positive")
    if type(start) is not int or type(end) is not int or not (0 <= start < end <= frames):
        raise ValidationError(
            "span",
            f"splice span [{start}, {end}) must satisfy 0 <= start < end <= {frames}",
        )
    if out.suffix.lower() != ".mov":
        raise ValidationError("out", "alpha clips require a .mov suffix")
    with paths.operation():
        base_source = paths.validate_input(base)
        middle_source = paths.validate_input(middle)
        base_info = ffmpeg.probe(base_source)
        middle_info = ffmpeg.probe(middle_source)
        _require_frames(base_info, frames)
        _require_frames(middle_info, end - start)
        fps = base_info.fps
        if (
            fps is None
            or fps <= 0
            or fps.denominator != 1
            or (base_info.video_start_s or 0.0) != 0.0
            or start % fps.numerator != 0
            or (end != frames and end % fps.numerator != 0)
        ):
            raise ValidationError(
                "span",
                f"splice span [{start}, {end}) requires whole-second alignment at integer fps "
                f"from t=0 (fps={fps}, start_s={base_info.video_start_s})",
            )
        rate = fps.numerator
        deadline = _deadline(base_info, frames, timeout_s)
        with paths.atomic_output(out, allowed_existing_suffixes=frozenset()) as temporary:
            scratch = work_dir if work_dir is not None else out.parent
            concat_list = scratch / f".layer-splice-{uuid4().hex}.txt"
            try:
                lines: list[str] = []
                if start > 0:
                    lines.append(f"file '{_concat_quote(base_source)}'")
                    lines.append(f"outpoint {start // rate}")
                lines.append(f"file '{_concat_quote(middle_source)}'")
                if end < frames:
                    lines.append(f"file '{_concat_quote(base_source)}'")
                    lines.append(f"inpoint {end // rate}")
                concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
                ffmpeg.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(concat_list),
                        "-map",
                        "0:v:0",
                        "-an",
                        "-c:v",
                        "copy",
                        str(temporary),
                    ],
                    timeout_s=deadline,
                )
            finally:
                concat_list.unlink(missing_ok=True)
            _verify_output(temporary, frames)
    return out
