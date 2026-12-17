"""Continuous tonal sound in short windows of mono audio."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

SAMPLE_RATE = 16_000
MUSIC_THRESHOLDS = {
    "sample_rate": SAMPLE_RATE,
    "frame_samples": 512,
    "hop_s": 0.01,
    "window_s": 5.0,
    "band_hz": [100, 5000],
    "gap_db": 20,
    "gap20_max": 0.05,
    "quiet_flatness_max": 0.03,
    "floor10_min_dbfs": -45,
    "speech_words_per_s": 0.5,
}


def music_windows(samples: np.ndarray) -> Iterator[dict]:
    """Measure music indicators on the sample clock, before stream offsets."""
    frame_size = MUSIC_THRESHOLDS["frame_samples"]
    hop = round(MUSIC_THRESHOLDS["hop_s"] * SAMPLE_RATE)
    window_size = round(MUSIC_THRESHOLDS["window_s"] * SAMPLE_RATE)
    hann = np.hanning(frame_size)
    frequencies = np.fft.rfftfreq(frame_size, 1 / SAMPLE_RATE)
    band = (frequencies >= 100) & (frequencies <= 5000)
    for start in range(0, len(samples), window_size):
        end = min(start + window_size, len(samples))
        # A frame belongs to the window containing its start; keep its full tail.
        block = np.asarray(samples[start : min(end + frame_size - hop, len(samples))])
        if len(block) < frame_size:
            continue
        frames = np.lib.stride_tricks.sliding_window_view(block, frame_size)[::hop]
        power = np.abs(np.fft.rfft(frames * hann, axis=1))[:, band] ** 2
        power = np.maximum(power, 1e-24)
        flatness = np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)
        levels = 10 * np.log10(np.maximum(np.mean(frames.astype(np.float64) ** 2, axis=1), 1e-24))
        p95 = float(np.percentile(levels, 95))
        gap20 = float(np.mean(levels < p95 - MUSIC_THRESHOLDS["gap_db"]))
        floor10 = float(np.percentile(levels, 10))
        quiet = np.argsort(levels)[: max(1, math.ceil(len(levels) * 0.2))]
        quiet_flatness = float(np.median(flatness[quiet]))
        tonal = (
            gap20 < MUSIC_THRESHOLDS["gap20_max"]
            and quiet_flatness < MUSIC_THRESHOLDS["quiet_flatness_max"]
            and floor10 > MUSIC_THRESHOLDS["floor10_min_dbfs"]
        )
        yield {
            "start": start / SAMPLE_RATE,
            "end": end / SAMPLE_RATE,
            "p95_dbfs": p95,
            "gap20": gap20,
            "floor10_dbfs": floor10,
            "quiet_flatness": quiet_flatness,
            "music": tonal,
        }
