"""Sound-based webcam sync, audio quality selection, and remuxing."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from yap_studio import audio, ffmpeg, paths
from yap_studio.errors import InputError, ValidationError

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
    info = ffmpeg.probe(path, count_frames=False)
    if not info.has_audio:
        return None
    duration = info.audio_duration_s if info.audio_duration_s is not None else info.duration_s
    limit = (
        SYNC_SECONDS
        if duration is None or duration + max(0.0, info.audio_offset_s) > SYNC_SECONDS
        else None
    )
    try:
        _, samples = audio.decode(path, sr=SYNC_RATE, dur_s=limit)
    except InputError as exc:
        if exc.reason == "no audio stream":
            return None
        raise
    samples = samples[: SYNC_RATE * SYNC_SECONDS]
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
    filters: list[str] = []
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
