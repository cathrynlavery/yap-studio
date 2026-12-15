"""Sound-based webcam sync, audio quality selection, remuxing, and cut rendering."""

from __future__ import annotations

import math
import os
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from yap_studio import audio, ffmpeg, paths, receipt
from yap_studio.canvas import Canvas
from yap_studio.edl import load_edit_list
from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.hdr import HdrConversion, conversion
from yap_studio.plan import Plan, PlanSegment
from yap_studio.project.model import load_project
from yap_studio.project.receipts import projection_sha256

# Downsample both recordings for fast cross-correlation without losing speech timing.
SYNC_RATE = 8000
# Limit sync decoding to the first three minutes of each recording.
SYNC_SECONDS = 180
# Allow up to thirty seconds between starting the screen and webcam recordings.
MAX_OFFSET_S = 30
# Treat recordings quieter than -50 dBFS RMS as unusable silence.
SOUND_FLOOR_DB = -50
# Require a clear cross-correlation peak before accepting an automatic offset.
SYNC_MIN = 0.2
# Measure speech-to-noise dynamics across 50 ms frames.
QUALITY_FRAME_S = 0.05
# Sample up to eight frames per window when measuring corner screen activity.
CORNER_SAMPLES = 8
# Keep bottom_right unless another corner is quieter by more than this margin.
CORNER_TOLERANCE = 4.0

_CORNERS = ("bottom_right", "bottom_left", "top_right", "top_left")

_SYNC_FIX = (
    "Record with sound on both, or pass --webcam-offset SECONDS "
    "(webcam time minus screen time)."
)


def _sync_error(path: str | os.PathLike[str], message: str) -> InputError:
    error = InputError(str(path), message)
    error.message = message
    error.suggested_action = _SYNC_FIX
    return error


def sound(path: str | os.PathLike[str]) -> np.ndarray | None:
    """Decode mono 8 kHz sound up to SYNC_SECONDS, or return None when unusable."""
    source = Path(path)
    info = ffmpeg.probe(source, count_frames=False)
    if (
        not info.has_audio
        or info.audio_index is None
        or info.sample_rate is None
        or info.channels is None
    ):
        return None
    # Decode only the sync window here; audio.decode scans and decodes the whole stream first.
    result = ffmpeg.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-t",
            str(SYNC_SECONDS),
            "-i",
            str(source),
            "-map",
            f"0:{info.audio_index}",
            "-vn",
            "-af",
            "aresample=async=1:first_pts=0",
            "-ac",
            "1",
            "-ar",
            str(SYNC_RATE),
            "-f",
            "f32le",
            "-",
        ],
        timeout_s=ffmpeg.DEFAULT_TIMEOUT_S,
        binary=True,
    )
    samples = np.frombuffer(result.stdout, dtype="<f4").copy()[: SYNC_RATE * SYNC_SECONDS]
    if not len(samples):
        return None
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    if rms <= 0.0 or 20.0 * np.log10(rms) < SOUND_FLOOR_DB:
        return None
    return samples


def quality_db(signal: np.ndarray) -> float:
    """Return 90th minus 10th percentile of 50 ms frame RMS in dB."""
    samples = np.asarray(signal, dtype=np.float64)
    frame = round(QUALITY_FRAME_S * SYNC_RATE)
    count = len(samples) // frame
    if count == 0:
        return 0.0
    frames = samples[: count * frame].reshape(count, frame)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    levels = 20.0 * np.log10(rms + 1e-9)
    high, low = np.percentile(levels, [90, 10])
    return float(high - low)


def _measure_from_sounds(
    screen: str | os.PathLike[str],
    webcam: str | os.PathLike[str],
    screen_sound: np.ndarray | None,
    webcam_sound: np.ndarray | None,
) -> tuple[float, float]:
    if screen_sound is None and webcam_sound is None:
        raise _sync_error(
            screen,
            "Yap Studio lines up the screen and webcam recordings by their sound, "
            "and neither recording has usable sound.",
        )
    if screen_sound is None:
        raise _sync_error(
            screen,
            "Yap Studio lines up the screen and webcam recordings by their sound, "
            f"and {Path(screen).name} has no usable sound.",
        )
    if webcam_sound is None:
        raise _sync_error(
            webcam,
            "Yap Studio lines up the screen and webcam recordings by their sound, "
            f"and {Path(webcam).name} has no usable sound.",
        )
    offset_s, confidence = audio.lag(
        screen_sound, webcam_sound, SYNC_RATE, max_lag_s=MAX_OFFSET_S
    )
    if confidence < SYNC_MIN:
        raise _sync_error(
            webcam,
            f"Yap Studio lines up the screen and webcam recordings by their sound, "
            f"and their sound does not match (peak correlation {confidence:.2f}).",
        )
    return float(offset_s), float(confidence)


def measure_offset(
    screen: str | os.PathLike[str], webcam: str | os.PathLike[str]
) -> tuple[float, float]:
    """Measure webcam time minus screen time and peak correlation from both tracks."""
    return _measure_from_sounds(screen, webcam, sound(screen), sound(webcam))


def pair(
    screen: str | os.PathLike[str],
    webcam: str | os.PathLike[str],
    offset_s: float | None = None,
) -> dict[str, Any]:
    """Line up a screen and webcam recording and pick the better audio source."""
    if offset_s is not None and (
        isinstance(offset_s, bool) or not isinstance(offset_s, (int, float))
        or not math.isfinite(offset_s)
    ):
        raise ValidationError("webcam_offset_s", "must be a finite number of seconds")
    screen_sound = sound(screen)
    webcam_sound = sound(webcam)
    if offset_s is None:
        measured, confidence = _measure_from_sounds(screen, webcam, screen_sound, webcam_sound)
    else:
        measured = float(offset_s)
        confidence = None
        if screen_sound is None and webcam_sound is None:
            raise _sync_error(screen, "Neither recording has usable sound.")
    if screen_sound is None:
        chosen = "webcam"
    elif webcam_sound is None:
        chosen = "screen"
    else:
        chosen = "webcam" if quality_db(webcam_sound) > quality_db(screen_sound) else "screen"
    return {"offset_s": measured, "confidence": confidence, "sound": chosen}


def remux_sound(
    screen: str | os.PathLike[str],
    webcam: str | os.PathLike[str],
    offset_s: float,
    target: str | os.PathLike[str],
) -> None:
    """Copy screen video with shifted webcam sound padded and trimmed to screen duration."""
    if isinstance(offset_s, bool) or not isinstance(offset_s, (int, float)) or not math.isfinite(
        offset_s
    ):
        raise ValidationError("offset_s", "must be a finite number of seconds")
    screen_path = Path(screen)
    webcam_path = Path(webcam)
    target_path = Path(target)
    paths.validate_output(target_path, allowed_existing_suffixes=frozenset())
    paths.validate_output_dir(target_path.parent)
    info = ffmpeg.probe(screen_path, count_frames=False)
    duration = info.video_duration_s if info.video_duration_s is not None else info.duration_s
    if duration is None or duration <= 0:
        raise InputError(str(screen_path), "cannot determine screen recording duration")
    # Put webcam audio on container time zero before applying the measured offset.
    filters: list[str] = ["aresample=async=1:first_pts=0"]
    if offset_s > 0:
        filters.append(f"atrim=start={offset_s:.6f}")
        filters.append("asetpts=PTS-STARTPTS")
    elif offset_s < 0:
        filters.append(f"adelay={-offset_s * 1000.0:.3f}:all=1")
        filters.append("asetpts=PTS-STARTPTS")
    else:
        filters.append("asetpts=PTS-STARTPTS")
    filters.append("apad")
    audio_graph = "[1:a:0]" + ",".join(filters) + "[a]"
    with tempfile.NamedTemporaryFile(
        suffix=target_path.suffix or ".mov", dir=target_path.parent, delete=False
    ) as file:
        temporary = Path(file.name)
    try:
        ffmpeg.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y",
                "-i", str(screen_path), "-i", str(webcam_path),
                "-filter_complex", audio_graph,
                "-map", "0:v:0", "-map", "[a]",
                "-c:v", "copy", "-c:a", "pcm_s16le", "-ar", "48000",
                "-t", f"{duration:.6f}", str(temporary),
            ],
            timeout_s=max(ffmpeg.DEFAULT_TIMEOUT_S, duration * 4),
        )
        os.replace(temporary, target_path)
    finally:
        temporary.unlink(missing_ok=True)


_WEBCAM_FPS = 30
_WEBCAM_CUT_VERSION = 1


def _timeout(seconds: float) -> float:
    return max(60.0, 30.0 + 6.0 * seconds)


def _webcam_error(message: str, *, code: str, fix: str) -> YapError:
    return YapError(
        message,
        error_type="picture_error",
        code=code,
        suggested_action=fix,
    )


def _resolve_webcam_path(project_dir: Path, raw: str) -> Path:
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else project_dir / candidate


def _render_webcam_piece(
    webcam_path: Path,
    info: ffmpeg.MediaInfo,
    hdr: HdrConversion | None,
    piece: PlanSegment,
    offset_s: float,
    frame: Canvas,
    target: Path,
) -> None:
    """Conform one webcam cut segment onto the 30 fps canvas, clamping past ends."""
    start_f = piece.src_f0 + round(offset_s * _WEBCAM_FPS)
    end_f = start_f + piece.n_frames
    can_seek = (
        "mov" in (info.format_name or "").split(",")
        and info.video_start_s is not None
        and info.video_first_frame_s == info.video_start_s
        and info.video_duration_s is not None
    )
    seek = max(0, start_f // _WEBCAM_FPS - 1) if can_seek and start_f >= 2 * _WEBCAM_FPS else 0
    if seek and seek + 2 >= (info.video_duration_s or 0.0):
        seek = 0

    filters: list[str] = [] if hdr is None else [hdr.filter_prefix]
    filters.append(
        f"setpts=PTS-round({info.video_start_s}/TB)" if seek else "setpts=PTS-STARTPTS"
    )
    filters.append(f"fps={_WEBCAM_FPS}:start_time={seek}:round=near")
    if seek:
        first = start_f - seek * _WEBCAM_FPS
        last = end_f - seek * _WEBCAM_FPS
        filters.append(f"tpad=stop_mode=clone:stop={last}")
        filters.append(f"trim=start_frame={first}:end_frame={last}")
    elif end_f <= 0:
        filters.append("trim=start_frame=0:end_frame=1")
        if piece.n_frames > 1:
            filters.append(f"tpad=stop_mode=clone:stop={piece.n_frames - 1}")
        filters.append(f"trim=start_frame=0:end_frame={piece.n_frames}")
    elif start_f < 0:
        lead = -start_f
        filters.append(f"tpad=start={lead}:start_mode=clone:stop={end_f}:stop_mode=clone")
        filters.append(f"trim=start_frame=0:end_frame={piece.n_frames}")
    else:
        filters.append(f"tpad=stop_mode=clone:stop={end_f}")
        filters.append(f"trim=start_frame={start_f}:end_frame={end_f}")

    scale = (
        f"scale={frame.width}:{frame.height}:force_original_aspect_ratio=increase:"
        "force_divisible_by=2:out_range=tv"
    )
    if hdr is None and info.color_space in {"bt470bg", "smpte170m"}:
        scale += ":in_color_matrix=bt601:out_color_matrix=bt709"
    filters.extend([
        "setpts=PTS-STARTPTS",
        scale,
        f"crop={frame.width}:{frame.height}:x=(iw-ow)/2:y=(ih-oh)/2",
        "setsar=1",
        "format=yuv420p",
    ])

    decode_s = max(
        info.video_duration_s or info.duration_s or 0.0,
        max(end_f, piece.n_frames) / _WEBCAM_FPS,
    )
    ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            *(hdr.input_args if hdr else []),
            *(
                ["-ss", str(seek + info.video_offset_s), "-noaccurate_seek", "-copyts"]
                if seek else []
            ),
            "-i", str(webcam_path),
            "-map", f"0:{info.video_index}",
            "-an",
            "-vf", ",".join(filters),
            "-frames:v", str(piece.n_frames),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-bf", "0",
            "-crf", "14",
            "-pix_fmt", "yuv420p",
            "-color_range", "tv",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            str(target),
        ],
        timeout_s=_timeout(decode_s),
    )
    if ffmpeg.probe(target).video_frames != piece.n_frames:
        raise _webcam_error(
            "Webcam segment frame count disagrees with the cut plan.",
            code="webcam_frame_mismatch",
            fix="Inspect the webcam recording and cut/spans.json, then re-assemble.",
        )


def webcam_cut(
    project_dir: Path,
    spans: Path,
    frame: Canvas,
    total_frames: int,
    *,
    cache_dir: Path | None = None,
) -> Path:
    """Render and cache the canvas-sized webcam stream along cut/spans.json."""
    root = Path(project_dir).resolve()
    spans_path = paths.validate_input(spans)
    edit_list = load_edit_list(spans_path)
    plan = Plan.build(edit_list, fps=Fraction(_WEBCAM_FPS), sample_rate=48_000)
    segment_frames = sum(piece.n_frames for piece in plan.segments)
    if (
        total_frames <= 0
        or not plan.segments
        or plan.total_frames != total_frames
        or segment_frames != total_frames
    ):
        raise _webcam_error(
            "Cut spans and the resolved timeline have different frame counts.",
            code="picture_invalid",
            fix="Re-run cut and assemble so cut/spans.json matches the timeline.",
        )

    project = load_project(paths.validate_input(root / "project.json"))
    takes = {take.id: take for take in project.takes}
    webcam_paths: dict[str, Path] = {}
    webcam_hashes: dict[str, str] = {}
    offsets: dict[str, float] = {}
    for piece in plan.segments:
        take_id = piece.source_id
        take = takes.get(take_id) if take_id is not None else None
        if take_id is None or take is None or not take.webcam:
            raise _webcam_error(
                f"Cut span take {take_id or '(gap)'} has no webcam recording.",
                code="webcam_missing",
                fix=(
                    "Add a webcam recording to every take in project.json, "
                    "or remove the webcam setting and re-assemble."
                ),
            )
        if take_id in webcam_paths:
            continue
        raw_offset = take.webcam_offset_s if take.webcam_offset_s is not None else 0.0
        if (
            isinstance(raw_offset, bool)
            or not isinstance(raw_offset, (int, float))
            or not math.isfinite(raw_offset)
        ):
            raise _webcam_error(
                f"Take {take_id} has an invalid webcam_offset_s.",
                code="webcam_invalid",
                fix="Set takes[].webcam_offset_s in project.json to a finite number of seconds.",
            )
        resolved = paths.validate_input(_resolve_webcam_path(root, take.webcam))
        webcam_paths[take_id] = resolved
        webcam_hashes[take_id] = receipt.sha256_file(resolved)
        offsets[take_id] = float(raw_offset) + 0.0

    cache = paths.validate_output_dir(
        cache_dir if cache_dir is not None else root / ".yap/cache/webcam"
    ).resolve()
    cache_key = projection_sha256({
        "version": _WEBCAM_CUT_VERSION,
        "canvas": [frame.width, frame.height],
        "total_frames": total_frames,
        "segments": [
            [piece.source_id, piece.src_f0, piece.n_frames, piece.out_f0]
            for piece in plan.segments
        ],
        "webcams": {
            take_id: [webcam_hashes[take_id], offsets[take_id]]
            for take_id in sorted(webcam_hashes)
        },
    })
    cached = cache / f"{cache_key}.mp4"
    if cached.is_file():
        existing = ffmpeg.probe(cached)
        if (
            existing.video_frames == total_frames
            and existing.width == frame.width
            and existing.height == frame.height
        ):
            return cached

    infos: dict[str, ffmpeg.MediaInfo] = {}
    hdrs: dict[str, HdrConversion | None] = {}
    for take_id, webcam_path in webcam_paths.items():
        info = ffmpeg.probe(webcam_path, count_frames=False, first_frame=True)
        if not info.has_video or not info.width or not info.height:
            raise _webcam_error(
                f"Webcam recording {webcam_path.name} has no usable video stream.",
                code="webcam_invalid",
                fix="Point project.json takes[].webcam at a video file with a valid video stream.",
            )
        infos[take_id] = info
        hdrs[take_id] = conversion(info)

    with tempfile.TemporaryDirectory(prefix=".webcam-work-", dir=cache) as temp_dir:
        work = Path(temp_dir)
        pieces: list[Path] = []
        for index, piece in enumerate(plan.segments):
            assert piece.source_id is not None
            piece_target = work / f"piece-{index:04d}.mp4"
            _render_webcam_piece(
                webcam_paths[piece.source_id],
                infos[piece.source_id],
                hdrs[piece.source_id],
                piece,
                offsets[piece.source_id],
                frame,
                piece_target,
            )
            pieces.append(piece_target)

        listing = work / "pieces.txt"
        listing.write_text(
            "".join(f"file '{piece_path.name}'\n" for piece_path in pieces),
            encoding="utf-8",
        )
        with tempfile.NamedTemporaryFile(
            prefix=".webcam-out-", suffix=".mp4", dir=cache, delete=False
        ) as file:
            temporary = Path(file.name)
        try:
            ffmpeg.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-f", "concat", "-safe", "1", "-i", str(listing),
                    "-map", "0:v:0", "-an",
                    "-c:v", "copy",
                    "-colorspace", "bt709",
                    "-color_primaries", "bt709",
                    "-color_trc", "bt709",
                    "-movflags", "+faststart",
                    str(temporary),
                ],
                timeout_s=_timeout(total_frames / _WEBCAM_FPS),
            )
            if ffmpeg.probe(temporary).video_frames != total_frames:
                raise _webcam_error(
                    "Concatenated webcam cut frame count disagrees with the timeline.",
                    code="webcam_frame_mismatch",
                    fix="Inspect the webcam recording and cut/spans.json, then re-assemble.",
                )
            os.replace(temporary, cached)
        finally:
            temporary.unlink(missing_ok=True)
    return cached


def corner_scores(
    cut: Path, start: int, end: int, size: tuple[int, int]
) -> dict[str, float]:
    """Measure corner screen motion plus edge gradient over a half-open frame window."""
    from yap_studio.stages.green_screen import webcam_box

    if isinstance(start, bool) or isinstance(end, bool) or start < 0 or end <= start:
        raise ValidationError("window", "must have 0 <= start < end")
    canvas_w, canvas_h = size
    if canvas_w <= 0 or canvas_h <= 0:
        raise ValidationError("size", "must be positive width and height")
    cut_path = paths.validate_input(cut)
    frames = end - start
    picks = sorted({
        start + round(i * (frames - 1) / (CORNER_SAMPLES - 1))
        for i in range(CORNER_SAMPLES)
    })
    quarter_w = max(1, round(canvas_w / 4))
    quarter_h = max(1, round(canvas_h / 4))
    select = "+".join(f"eq(n,{frame})" for frame in picks)
    result = ffmpeg.run(
        [
            "ffmpeg", "-nostdin", "-v", "error",
            "-i", str(cut_path),
            "-an",
            "-vf", f"select='{select}',scale={quarter_w}:{quarter_h}:flags=area,format=gray",
            "-fps_mode", "passthrough",
            "-frames:v", str(len(picks)),
            "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
        ],
        binary=True,
        timeout_s=_timeout(end / _WEBCAM_FPS),
    )
    frame_bytes = quarter_w * quarter_h
    if len(result.stdout) != len(picks) * frame_bytes:
        raise InputError(
            str(cut_path),
            f"expected {len(picks)} sampled frames for {start}-{end}, got "
            f"{len(result.stdout) // frame_bytes}",
        )
    samples = np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        len(picks), quarter_h, quarter_w
    )
    scores: dict[str, float] = {}
    for corner in _CORNERS:
        box = webcam_box(corner, size)
        x0 = max(0, min(quarter_w - 1, round(box.x / 4)))
        y0 = max(0, min(quarter_h - 1, round(box.y / 4)))
        x1 = max(x0 + 1, min(quarter_w, round((box.x + box.width) / 4)))
        y1 = max(y0 + 1, min(quarter_h, round((box.y + box.height) / 4)))
        region = samples[:, y0:y1, x0:x1].astype(np.float64)
        motion = float(np.mean(np.abs(np.diff(region, axis=0)))) if region.shape[0] > 1 else 0.0
        grad_x = float(np.mean(np.abs(np.diff(region, axis=2)))) if region.shape[2] > 1 else 0.0
        grad_y = float(np.mean(np.abs(np.diff(region, axis=1)))) if region.shape[1] > 1 else 0.0
        scores[corner] = round(motion + grad_x + grad_y, 2)
    return scores


def quiet_corner(scores: dict[str, float]) -> str:
    """Keep bottom_right unless another corner scores lower by more than CORNER_TOLERANCE."""
    if not scores:
        raise ValidationError("scores", "must contain at least one corner score")
    ordered = [corner for corner in _CORNERS if corner in scores]
    ordered.extend(corner for corner in scores if corner not in ordered)
    best = min(ordered, key=lambda corner: scores[corner])
    if "bottom_right" not in scores:
        return best
    if round(scores["bottom_right"] - scores[best], 9) > CORNER_TOLERANCE:
        return best
    return "bottom_right"
