"""Build the Vision text helper and read on-screen text from stills and videos."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from yap_studio import ffmpeg, tools
from yap_studio import paths as yap_paths
from yap_studio.cache import cache_dir, cache_root
from yap_studio.errors import DependencyError, InputError, ProcessingError

BATCH_SIZE = 200
_KEEP_EVERY_S = Fraction(1, 2)
_SHOWINFO_PTS_RE = re.compile(r"\[Parsed_showinfo_\d+[^\]]*\].*?\bpts_time:\s*([0-9.eE+-]+)")
_IMAGE_CODECS = frozenset({"png", "mjpeg", "webp", "bmp", "tiff", "heic", "heif", "qoi", "jxl"})
_DIRECT_IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
)
_READ_FAILED_MESSAGE = (
    "Couldn't read the screen text to check for secrets; run it again when the Mac is less busy."
)
_READ_FAILED_ACTION = "Run the command again later when the Mac is less busy."


class ScreenTextReadError(ProcessingError):
    """Report a failed screen-text helper run without swallowing it into unmeasured."""

    def __init__(self, error: ProcessingError) -> None:
        super().__init__(
            error.command,
            error.returncode,
            error.full_stderr,
            code=error.code,
            stdout=error.stdout,
        )
        self.args = (_READ_FAILED_MESSAGE,)
        self.suggested_action = _READ_FAILED_ACTION


@dataclass(frozen=True)
class TextLine:
    """One recognized text line with a top-left normalized box (x, y, w, h)."""

    text: str
    confidence: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class ImageText:
    """Recognized text lines for one image in display pixel dimensions."""

    width: int
    height: int
    lines: tuple[TextLine, ...]


def helper_source() -> Path:
    """Return the packaged Swift source used to build the screen text reader."""
    return Path(__file__).with_name("screen_text.swift")


def helper_path() -> Path:
    """Return the digest-named cached executable path without creating folders."""
    digest = hashlib.sha256(helper_source().read_bytes()).hexdigest()
    return cache_root() / "helpers" / f"yap-screen-text-{digest[:16]}"


def helper_executable() -> Path:
    """Compile once per source digest and atomically publish the cached executable."""
    source = helper_source()
    executable = helper_path()
    if executable.is_file() and os.access(executable, os.X_OK):
        return executable
    folder = cache_dir("helpers")
    descriptor, name = tempfile.mkstemp(prefix=".yap-screen-text-", dir=folder)
    os.close(descriptor)
    temporary = Path(name)
    try:
        tools.run_tool("xcrun", ["swiftc", "-O", "-o", str(temporary), str(source)], timeout_s=600)
        os.replace(temporary, executable)
    finally:
        temporary.unlink(missing_ok=True)
    return executable


def unavailable_reason() -> str | None:
    """Explain why screen text reading cannot run here, or return None when available."""
    if sys.platform != "darwin":
        return (
            "reading screen text uses the macOS Vision framework; "
            f"this computer runs {platform.system()}"
        )
    cached = helper_path()
    if cached.is_file() and os.access(cached, os.X_OK):
        return None
    reason = (
        "reading screen text needs the Xcode command line tools "
        "(xcode-select --install) to build its helper"
    )
    if tools.find_tool("xcrun") is None:
        return reason
    try:
        tools.run_tool("xcrun", ["--find", "swiftc"], timeout_s=30)
    except (DependencyError, ProcessingError):
        return reason
    return None


def _integer(record: dict[str, Any], key: str, minimum: int) -> int:
    value = record.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


def _unit_float(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return number


def _parse_line(item: Any) -> TextLine:
    if not isinstance(item, dict):
        raise ValueError("line must be an object")
    text = item.get("text")
    if not isinstance(text, str):
        raise ValueError("line text must be a string")
    confidence = _unit_float(item.get("confidence"), "confidence")
    raw_box = item.get("box")
    if not isinstance(raw_box, list) or len(raw_box) != 4:
        raise ValueError("box must be a 4-element list")
    x = _unit_float(raw_box[0], "box x")
    y = _unit_float(raw_box[1], "box y")
    w = _unit_float(raw_box[2], "box w")
    h = _unit_float(raw_box[3], "box h")
    if x + w > 1.0 + 1e-6 or y + h > 1.0 + 1e-6:
        raise ValueError("box extends beyond normalized image bounds")
    return TextLine(text, confidence, (x, y, w, h))


def _parse_output(stdout: str, command: str, expected_count: int) -> list[ImageText]:
    header: dict[str, Any] | None = None
    end_count: int | None = None
    images: list[ImageText] = []
    try:
        for line_number, line in enumerate(stdout.splitlines(), 1):
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"line {line_number} must be a JSON object")
            kind = record.get("type")
            if end_count is not None:
                raise ValueError("record after end")
            if header is None:
                if kind != "header":
                    raise ValueError("missing first header record")
                if _integer(record, "revision", 1) != 1:
                    raise ValueError("unsupported helper revision")
                header = record
            elif kind == "image":
                index = _integer(record, "index", 0)
                if index != len(images):
                    raise ValueError("images must appear in order starting at zero, without gaps")
                width = _integer(record, "width", 1)
                height = _integer(record, "height", 1)
                raw_lines = record.get("lines")
                if not isinstance(raw_lines, list):
                    raise ValueError("image lines must be an array")
                lines = tuple(_parse_line(item) for item in raw_lines)
                images.append(ImageText(width, height, lines))
            elif kind == "end":
                end_count = _integer(record, "images", 0)
            else:
                raise ValueError(f"unexpected record type: {kind!r}")
        if header is None or end_count is None:
            raise ValueError("missing header or end record")
        if end_count != expected_count or len(images) != expected_count:
            raise ValueError(
                f"expected {expected_count} images; got {len(images)} (end reported {end_count})"
            )
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ProcessingError(
            command, 0, f"invalid screen text helper output: {exc}", code="screen_text_output"
        ) from exc
    return images


def read_images(paths: Sequence[Path]) -> list[ImageText]:
    """Read text from still image files in bounded batches using the Vision helper."""
    image_paths = [Path(path) for path in paths]
    if not image_paths:
        return []
    helper = helper_executable()
    results: list[ImageText] = []
    for start in range(0, len(image_paths), BATCH_SIZE):
        batch = image_paths[start : start + BATCH_SIZE]
        args = [str(path.absolute()) for path in batch]
        try:
            result = tools.run_tool(
                "yap-screen-text", args, timeout_s=120 + 10.0 * len(batch), executable=helper
            )
        except ProcessingError as exc:
            raise ScreenTextReadError(exc) from exc
        results.extend(
            _parse_output(result.stdout or "", " ".join([str(helper), *args]), len(batch))
        )
    return results


def sample_times(start_s: float, end_s: float, every: float = 0.5) -> list[float]:
    """Return sample timestamps inside [start_s, end_s) spaced by every seconds."""
    if not math.isfinite(start_s) or not math.isfinite(end_s) or not math.isfinite(every):
        raise ValueError("start_s, end_s, and every must be finite")
    if start_s < 0 or every <= 0:
        raise ValueError("start_s must be >= 0 and every must be > 0")
    if end_s <= start_s:
        return []
    times: list[float] = []
    step = 0
    while True:
        current = round(start_s + step * every, 6)
        if step > 0 and current >= end_s - 1e-9:
            break
        times.append(current)
        step += 1
    return times


def _is_still(info: ffmpeg.MediaInfo, source: Path) -> bool:
    if info.video_frames == 1:
        return True
    if info.video_frames is not None and info.video_frames > 1:
        return False
    if source.suffix.lower() in {".heic", ".heif"}:
        return True
    formats = set((info.format_name or "").split(","))
    if formats & {"image2", "image2pipe"} or any(name.endswith("_pipe") for name in formats):
        return True
    return info.video_codec in _IMAGE_CODECS


def _duration(info: ffmpeg.MediaInfo) -> float | None:
    if info.video_duration_s is not None and info.video_duration_s > 0:
        return info.video_duration_s
    if info.duration_s is not None and info.duration_s > 0:
        return info.duration_s
    if info.video_frames and info.fps and info.fps > 0:
        return float(info.video_frames / info.fps)
    return None


def _mpdecimate_max(fps: Fraction | None) -> int | None:
    rate = fps if fps is not None and fps > 0 else Fraction(30, 1)
    max_drop = int(rate * _KEEP_EVERY_S) - 1
    if max_drop < 1:
        return None
    return min(max_drop, 600)


def _parse_showinfo_times(stderr: str) -> list[float]:
    times: list[float] = []
    for raw in _SHOWINFO_PTS_RE.findall(stderr):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"non-finite showinfo pts_time: {raw!r}")
        times.append(max(0.0, round(value, 6)))
    return times


def read_video(
    path: Path | str,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    every: float = 0.5,
    frames: tuple[int, int] | None = None,
) -> list[tuple[float, ImageText]]:
    """Read on-screen text from every distinct frame of a video (or a single still)."""
    if not math.isfinite(start_s) or start_s < 0:
        raise ValueError("start_s must be a finite number >= 0")
    if end_s is not None and not math.isfinite(end_s):
        raise ValueError("end_s must be a finite number")
    if not math.isfinite(every) or every <= 0:
        raise ValueError("every must be a finite number > 0")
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
    source = yap_paths.validate_input(path)
    info = ffmpeg.probe(source)
    if not info.has_video:
        raise InputError(str(source), "screen text reading needs a video or image stream")
    if _is_still(info, source):
        if source.suffix.lower() in _DIRECT_IMAGE_SUFFIXES and info.video_codec in _IMAGE_CODECS:
            (text,) = read_images([source])
            return [(0.0, text)]
        with tempfile.TemporaryDirectory(prefix="yap-screen-text-") as directory:
            frame = Path(directory) / "000001.png"
            ffmpeg.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-an",
                    "-vf",
                    "setpts=PTS-STARTPTS",
                    "-frames:v",
                    "1",
                    str(frame),
                ],
                timeout_s=120,
            )
            (text,) = read_images([frame])
            return [(0.0, text)]
    duration = _duration(info)
    if duration is None or duration <= 0:
        raise InputError(str(source), "screen text reading needs a video with a known duration")
    if frames is not None:
        f0, f1 = frames
        if f1 <= f0:
            return []
        filters = [
            "setpts=PTS-STARTPTS",
            "fps=30:round=near",
            f"trim=start_frame={f0}:end_frame={f1}",
        ]
        max_drop = _mpdecimate_max(Fraction(30, 1))
        if max_drop is not None:
            filters.append(f"mpdecimate=max={max_drop}")
        filters.append("showinfo=checksum=0")
        span_s = (f1 - f0) / 30.0
    else:
        effective_end = min(end_s, duration) if end_s is not None else duration
        if effective_end <= start_s:
            return []
        filters = ["setpts=PTS-STARTPTS"]
        if start_s > 0 or end_s is not None:
            trim_args: list[str] = []
            if start_s > 0:
                trim_args.append(f"start={max(0.0, start_s - 1e-6):.6f}")
            if end_s is not None:
                trim_args.append(f"end={effective_end:.6f}")
            filters.append(f"trim={':'.join(trim_args)}")
        max_drop = _mpdecimate_max(info.fps)
        if max_drop is not None:
            filters.append(f"mpdecimate=max={max_drop}")
        filters.append("showinfo=checksum=0")
        span_s = effective_end - start_s
    vf = ",".join(filters)
    with tempfile.TemporaryDirectory(prefix="yap-screen-text-") as directory:
        folder = Path(directory)
        cmd = [
            "ffmpeg",
            "-nostats",
            "-v",
            "info",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            vf,
            "-fps_mode",
            "vfr",
            str(folder / "%06d.png"),
        ]
        completed = ffmpeg.run(
            cmd,
            timeout_s=max(120.0, duration * 2.0, span_s * 4.0),
        )
        extracted_frames = sorted(folder.glob("*.png"))
        if not extracted_frames:
            return []
        try:
            times = _parse_showinfo_times(completed.stderr or "")
        except ValueError as exc:
            raise ProcessingError(
                " ".join(cmd), 0, str(exc), code="screen_text_timestamps"
            ) from exc
        if len(times) != len(extracted_frames):
            raise ProcessingError(
                " ".join(cmd),
                0,
                f"expected {len(extracted_frames)} frame timestamps from showinfo; "
                f"got {len(times)}",
                code="screen_text_timestamps",
            )
        texts = read_images(extracted_frames)
        return list(zip(times, texts, strict=True))
