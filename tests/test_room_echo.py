"""Generated speech-like envelopes with identical direct sound and variable decay."""

from __future__ import annotations

import json
import wave

import numpy as np
import pytest

from yap_studio import ffmpeg
from yap_studio.checks.room_echo import check, write_sidecar
from yap_studio.cli import main
from yap_studio.report import summarize
from yap_studio.review.server import _check_groups
from yap_studio.verify import verify

RATE = 16_000


def bursts(tail=0, words=40):
    # Each half second ends with a quiet gap after the optional 200 ms decay.
    envelope = np.zeros(RATE // 2)
    envelope[:2400] = 1
    envelope[2400:3200] = 0.28
    envelope[3200:6400] = tail * np.exp(-np.arange(3200) / 6400)
    noise = np.random.default_rng(7).choice([-1, 1], (words, len(envelope)))
    return (0.4 * noise * envelope).ravel()


def wav(path, samples):
    with wave.open(str(path), "wb") as output:
        output.setparams((1 if samples.ndim == 1 else 2, 2, RATE, 0, "NONE", ""))
        output.writeframes((samples * 32768).astype("<i2").tobytes())
    return path


@pytest.mark.parametrize(("tail", "verdict", "code"), [
    (0, "DRY", 0), (0.17, "SOME ECHO", 1), (0.23, "ECHO", 2), (0.35, "ECHO", 2),
])
def test_cli(tmp_path, capsys, tail, verdict, code):
    path = wav(tmp_path / "take.wav", bursts(tail))
    assert main(["audio-check", str(path), "--json"]) == code
    result, = json.loads(capsys.readouterr().out)
    assert result["verdict"] == verdict
    assert result["word_endings"] == 40
    assert result["lr_correlation"] is None
    assert list(tmp_path.iterdir()) == [path]


def test_dry_speech_fades_then_stops_sharply(tmp_path):
    levels = np.r_[np.ones(15), 10 ** (-0.3 * np.arange(1, 21) / 20), np.zeros(15)]
    samples = np.tile(np.repeat(levels, 160), 40) * 0.4
    assert check(wav(tmp_path / "fade.wav", samples))["verdict"] == "DRY"


def test_close_words_do_not_count_as_reflections(tmp_path):
    close = bursts().reshape(40, -1)[:, :4160].ravel()  # Only 60 ms between words.
    result = check(wav(tmp_path / "close.wav", close))
    assert result["verdict"] == "UNKNOWN"
    assert result["word_endings"] == 0


def test_late_echo_and_partial_window(tmp_path, capsys):
    dry = wav(tmp_path / "dry.wav", bursts())
    late = wav(tmp_path / "late.wav", np.r_[bursts(), bursts(0.23)])
    assert main(["audio-check", str(late), str(dry)]) == 2
    assert "ECHO" in capsys.readouterr().out
    result = check(late)
    assert result["verdict"] == "ECHO"
    assert result["worst_windows"][0]["timecode"] == "0:20.0–0:40.0"
    long = wav(tmp_path / "long.wav", np.r_[bursts(words=120), bursts(0.23, 24)])
    windows = check(long)["worst_windows"]
    assert len(windows) == 3
    assert windows[0]["timecode"] == "1:00.0–1:12.0"


def test_unknown_for_sparse_speech_or_music(tmp_path, capsys):
    short = wav(tmp_path / "short.wav", bursts(0.23, 19))
    assert main(["audio-check", str(short)]) == 3
    assert "UNKNOWN" in capsys.readouterr().out
    assert check(wav(tmp_path / "enough.wav", bursts(words=20)))["verdict"] == "DRY"
    tone = 0.15 * np.sin(2 * np.pi * 440 * np.arange(5 * RATE) / RATE)
    mixed = wav(tmp_path / "mixed.wav", np.r_[bursts(0.23), tone])
    result = check(mixed)
    assert result["verdict"] == "UNKNOWN"
    assert result["reason"] == "music detected"
    assert result["worst_windows"] == []


def test_stereo_metrics_and_sidecar_safety(tmp_path, capsys):
    sound = bursts()
    sound[::100] = -1
    path = wav(tmp_path / "raw.wav", np.column_stack([sound, sound]))
    write_sidecar(path)
    report = tmp_path / "raw.wav.audio.json"
    result = json.loads(report.read_text())
    assert result["lr_correlation"] == pytest.approx(1)
    assert result["clipping_pct"] == pytest.approx(1)
    assert result["noise_floor_dbfs"] < -15
    wav(path, bursts(0.23))
    write_sidecar(path)
    assert json.loads(report.read_text())["verdict"] == "ECHO"
    for saved in ("keep", '{"schema":"yap-studio/verify-report@1"}'):
        report.write_text(saved)
        write_sidecar(path)
        assert report.read_text() == saved
    assert "Could not save" in capsys.readouterr().err


@pytest.mark.parametrize(("tail", "verdict"), [(0, "DRY"), (0.23, "ECHO")])
def test_master_verify_and_review(tmp_path, tail, verdict):
    speech = wav(tmp_path / "speech.wav", np.r_[bursts(), bursts(tail)])
    master = tmp_path / "master.mkv"
    ffmpeg.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=64x64:r=10:d=40",
        "-i", str(speech), "-c:v", "ffv1", "-c:a", "copy", str(master),
    ], timeout_s=60)
    report = verify(str(master), asr="none")
    assert f"Room echo {verdict}" in summarize(report)
    group, = [g for g in _check_groups({"verify": report}) if "Room echo" in g["label"]]
    assert verdict in group["label"]
    if tail:
        assert group["time_s"] == 20
        assert group["severity"] == "warn"
    else:
        assert group["severity"] == "info"
