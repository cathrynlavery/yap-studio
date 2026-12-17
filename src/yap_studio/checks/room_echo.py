"""Measure speech tails on the first audio track, before any voice treatment."""

from __future__ import annotations

import json
import sys
from contextlib import closing
from pathlib import Path
from threading import Event

import numpy as np

from yap_studio import ffmpeg, paths
from yap_studio.checks.model import format_time
from yap_studio.checks.music import SAMPLE_RATE, music_windows
from yap_studio.errors import YapError
from yap_studio.review.media import file_identity

WINDOW_S = 20
FRAME = SAMPLE_RATE // 100
EXIT_CODES = {"DRY": 0, "SOME ECHO": 1, "ECHO": 2, "UNKNOWN": 3}


def _blocks(source: Path, channels: int, duration: float, stop: Event | None):
    command = [
        "ffmpeg", "-v", "error", "-xerror", "-i", str(source), "-map", "0:a:0",
        "-ac", str(channels), "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ]
    size = WINDOW_S * SAMPLE_RATE * channels * 4
    pending = bytearray()
    timeout = max(ffmpeg.DEFAULT_TIMEOUT_S, 120 + 1.5 * duration)
    with closing(ffmpeg.run_stream(command, timeout_s=timeout)) as chunks:
        for chunk in chunks:
            if stop is not None and stop.is_set():
                raise InterruptedError
            pending.extend(chunk)
            if len(pending) >= size:
                yield np.frombuffer(pending[:size], "<f4").reshape(-1, channels)
                del pending[:size]
    if pending:
        yield np.frombuffer(pending, "<f4").reshape(-1, channels)


def _tails(levels: np.ndarray, start: int) -> np.ndarray:
    """Require 100 ms of speech, then compare the tail with the last 50 ms."""
    window = levels[start:start + WINDOW_S * 100]
    threshold = np.percentile(window, 95) - 12
    # Read across boundaries, assigning each ending to exactly one window.
    left = max(0, start - 30)
    local = levels[left:start + len(window) + 14]
    on = local > threshold
    ends = np.flatnonzero(on[:-1] & ~on[1:]) + 1
    tails = []
    for end in ends:
        if not start <= left + end < start + len(window):
            continue
        # A strong tail can cross the gate midway through a smooth decay.
        i = end - 1
        while i > 0 and 0 < local[i - 1] - local[i] < 1:
            i -= 1
        if end - i < 5:
            i = end
        if i < 10 or i + 15 > len(local) or not on[i - 10:i].all():
            continue
        # A return to speech after a deep gap is a new onset, not room sound.
        after = local[i:i + 15]
        if np.any((after > threshold) & (after - np.minimum.accumulate(after) >= 24)):
            continue
        tails.append(after[6:].mean() - local[i - 5:i].mean())
    return np.asarray(tails)


def _scan(source: Path, info: ffmpeg.MediaInfo, music: bool, stop: Event | None) -> dict:
    channels = 2 if info.channels == 2 else 1
    energies = []
    clipped = samples = 0
    sums = np.zeros(channels)
    products = np.zeros((channels, channels))
    for block in _blocks(source, channels, info.duration_s or 0, stop):
        if not np.isfinite(block).all():
            raise ValueError("invalid samples")
        samples += len(block)
        clipped += int(np.count_nonzero(np.abs(block) >= 1))
        if channels == 2:
            stereo = block.astype(np.float64)
            sums += stereo.sum(axis=0)
            products += stereo.T @ stereo
        mono = block.mean(axis=1)
        music = music or any(
            w["music"] and w["end"] - w["start"] >= 1 for w in music_windows(mono)
        )
        frames = mono[:len(mono) // FRAME * FRAME].reshape(-1, FRAME)
        energies.append(10 * np.log10((frames ** 2).mean(axis=1) + 1e-12))

    if not samples:
        return {"verdict": "UNKNOWN", "reason": "no audio samples"}
    correlation = None
    if channels == 2:
        covariance = products - np.outer(sums, sums) / samples
        if (covariance.diagonal() > 0).all():
            scale = np.sqrt(covariance[0, 0] * covariance[1, 1])
            correlation = round(float(np.clip(covariance[0, 1] / scale, -1, 1)), 5)

    levels = np.concatenate(energies)
    windows = []
    count = 0
    for start in range(0, len(levels), WINDOW_S * 100):
        if stop is not None and stop.is_set():
            raise InterruptedError
        tails = _tails(levels, start)
        count += len(tails)
        # Keep the original minimum support for a local median.
        if len(tails) < 8:
            continue
        begin = start / 100 + info.audio_offset_s
        end = min(start / 100 + WINDOW_S, samples / SAMPLE_RATE) + info.audio_offset_s
        windows.append({
            "start_s": begin, "end_s": end,
            "timecode": f"{format_time(begin)}–{format_time(end)}",
            "tail_db": float(np.median(tails)), "word_endings": len(tails),
        })
    windows.sort(key=lambda w: w["tail_db"], reverse=True)
    reason = None
    if music:
        reason = "music detected"
    elif count < 20:
        reason = "fewer than 20 word endings"
    elif not windows:
        reason = "too few word endings per window"
    verdict = "UNKNOWN"
    if not reason:
        worst = windows[0]["tail_db"]
        verdict = "DRY" if worst <= -8 else "ECHO" if worst >= -5 else "SOME ECHO"
    return {
        "verdict": verdict,
        "reason": reason,
        "word_endings": count,
        "worst_windows": [] if reason else windows[:3],
        "noise_floor_dbfs": float(np.percentile(levels, 10)) if len(levels) else None,
        "clipping_pct": 100 * clipped / (samples * channels),
        "lr_correlation": correlation,
    }


def check(path: Path, *, info: ffmpeg.MediaInfo | None = None, music: bool = False,
          stop: Event | None = None) -> dict:
    """Return a read-only result. Never score an incomplete decode."""
    try:
        source = paths.validate_input(path)
        info = info or ffmpeg.probe(source, count_frames=False)
        if not info.has_audio:
            return {"verdict": "UNKNOWN", "reason": "no audio track"}
        return _scan(source, info, music, stop)
    except (OSError, ValueError, YapError):
        return {"verdict": "UNKNOWN", "reason": "could not decode audio"}


def summary(result: dict) -> str:
    """One line for ingest, verification and review."""
    if result.get("reason"):
        return f"UNKNOWN ({result['reason']})"
    worst = result["worst_windows"][0]
    return f"{result['verdict']} ({worst['tail_db']:.1f} dB at {worst['timecode']})"


def write_sidecar(path: Path, *, stop: Event | None = None) -> None:
    """Keep advisory diagnostics separate from the ingest receipt and JSON stdout."""
    try:
        before = file_identity(path)
        if before is None or path.is_symlink() or (stop is not None and stop.is_set()):
            return
        result = check(path, stop=stop)
        if (stop is not None and stop.is_set()) or file_identity(path) != before:
            return  # Home will probe the new file identity after a drop finishes.
        print(f"{path.name}  Room echo {summary(result)}", file=sys.stderr)
        paths.atomic_write_text(
            path.with_name(path.name + ".audio.json"),
            json.dumps({"schema": "yap-studio/audio-check@1", **result}, indent=2,
                       allow_nan=False) + "\n",
            existing_json="audio-check",
        )
    except (OSError, ValueError, YapError):
        print(f"{path.name}  Could not save audio check", file=sys.stderr)
