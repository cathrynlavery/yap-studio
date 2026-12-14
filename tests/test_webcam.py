"""Webcam audio sync, quality selection, remuxing, init, and workspace entry points."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from yap_studio import audio, cli, ffmpeg, paths, webcam
from yap_studio.errors import InputError, ValidationError, YapError
from yap_studio.project import init_project
from yap_studio.project.model import load_project

ROOT = Path(__file__).parents[1]
RATE = 48_000


def _write_wav(path: Path, samples: np.ndarray, sr: int = RATE) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())
    return path


def _speech_like(duration_s: float = 5.0, *, seed: int = 2026) -> np.ndarray:
    """Build deterministic bursts of noise and beeps separated by quiet pauses."""
    rng = np.random.default_rng(seed)
    count = int(round(duration_s * RATE))
    signal = np.zeros(count, dtype=np.float64)
    times = np.arange(count, dtype=np.float64) / RATE
    bursts = (
        (0.6, 1.0, 440.0),
        (1.4, 1.85, 620.0),
        (2.3, 2.75, 510.0),
        (3.2, 3.6, 730.0),
        (4.0, 4.35, 390.0),
    )
    for start_s, end_s, freq in bursts:
        lo = int(round(start_s * RATE))
        hi = min(count, int(round(end_s * RATE)))
        if hi <= lo:
            continue
        length = hi - lo
        noise = rng.standard_normal(length) * 0.14
        tone = np.sin(2.0 * np.pi * freq * times[lo:hi]) * 0.12
        signal[lo:hi] = noise + tone
    return signal


def _shift(signal: np.ndarray, offset_s: float, sr: int = RATE) -> np.ndarray:
    """Shift a signal so an event at t in input lands at t + offset_s in output."""
    delta = int(round(offset_s * sr))
    shifted = np.zeros_like(signal)
    if delta >= 0:
        if delta < len(signal):
            shifted[delta:] = signal[: len(signal) - delta]
    else:
        cut = -delta
        if cut < len(signal):
            shifted[: len(signal) - cut] = signal[cut:]
    return shifted


def _mux_video(
    path: Path,
    wav_path: Path | None,
    *,
    duration_s: float = 5.0,
    size: str = "320x180",
    color: str = "navy",
    fps: int = 30,
) -> Path:
    frames = int(round(duration_s * fps))
    command = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s={size}:r={fps}",
    ]
    if wav_path is not None:
        command.extend(["-i", str(wav_path)])
    command.extend(["-map", "0:v:0"])
    if wav_path is not None:
        command.extend(["-map", "1:a:0", "-c:a", "pcm_s16le"])
    else:
        command.append("-an")
    command.extend([
        "-frames:v", str(frames), "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", str(path),
    ])
    subprocess.run(command, check=True, timeout=60)
    return path


def _load_new_project_module():
    path = ROOT / "workspace/new_project.py"
    spec = importlib.util.spec_from_file_location("workspace_webcam_new_project", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("offset_s", [0.7, -0.4])
def test_measure_offset_within_10ms(tmp_path: Path, offset_s: float) -> None:
    base = _speech_like(5.0)
    screen = _write_wav(tmp_path / "screen.wav", base)
    cam = _write_wav(tmp_path / "webcam.wav", _shift(base, offset_s))
    measured, confidence = webcam.measure_offset(screen, cam)
    assert abs(measured - offset_s) < 0.01
    assert confidence >= webcam.SYNC_MIN


def test_measure_offset_refuses_silent_and_unmatched(tmp_path: Path) -> None:
    base = _speech_like(3.0)
    audible = _write_wav(tmp_path / "screen.wav", base)
    silent = _write_wav(tmp_path / "quiet.wav", np.zeros(int(3.0 * RATE)))
    other = _write_wav(
        tmp_path / "other.wav",
        np.random.default_rng(9999).standard_normal(int(3.0 * RATE)) * 0.1,
    )
    expected_fix = (
        "Record with sound on both, or pass --webcam-offset SECONDS "
        "(webcam time minus screen time)."
    )

    with pytest.raises(YapError) as one_silent:
        webcam.measure_offset(audible, silent)
    assert "quiet.wav has no usable sound" in one_silent.value.message
    assert one_silent.value.suggested_action == expected_fix

    with pytest.raises(YapError) as screen_silent:
        webcam.measure_offset(silent, audible)
    assert "quiet.wav has no usable sound" in screen_silent.value.message
    assert screen_silent.value.suggested_action == expected_fix

    with pytest.raises(YapError) as both_silent:
        webcam.measure_offset(silent, silent)
    assert "neither recording has usable sound" in both_silent.value.message.lower()
    assert both_silent.value.suggested_action == expected_fix

    with pytest.raises(YapError) as unmatched:
        webcam.measure_offset(audible, other)
    assert "sound does not match" in unmatched.value.message
    assert unmatched.value.suggested_action == expected_fix


def test_pair_sound_selection_and_explicit_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(7)
    clean = _speech_like(4.0)
    noisy = clean + rng.standard_normal(len(clean)) * 0.06
    screen_noisy = _write_wav(tmp_path / "screen_noisy.wav", noisy)
    screen_clean = _write_wav(tmp_path / "screen_clean.wav", clean)
    cam_clean = _write_wav(tmp_path / "cam_clean.wav", _shift(clean, 0.3))
    cam_equal = _write_wav(tmp_path / "cam_equal.wav", clean)
    silent = _write_wav(tmp_path / "silent.wav", np.zeros(int(4.0 * RATE)))

    picked_cam = webcam.pair(screen_noisy, cam_clean)
    assert picked_cam["sound"] == "webcam"
    assert abs(picked_cam["offset_s"] - 0.3) < 0.01
    assert picked_cam["confidence"] is not None and picked_cam["confidence"] >= webcam.SYNC_MIN

    picked_screen = webcam.pair(screen_clean, cam_equal)
    assert picked_screen["sound"] == "screen"
    assert abs(picked_screen["offset_s"]) < 0.01

    monkeypatch.setattr(
        audio, "lag", lambda *_a, **_kw: pytest.fail("correlation must not run with offset_s")
    )
    explicit = webcam.pair(silent, cam_clean, offset_s=-0.25)
    assert explicit == {"offset_s": -0.25, "confidence": None, "sound": "webcam"}

    explicit_screen = webcam.pair(screen_clean, silent, offset_s=0.5)
    assert explicit_screen == {"offset_s": 0.5, "confidence": None, "sound": "screen"}

    with pytest.raises(YapError) as neither:
        webcam.pair(silent, silent, offset_s=0.0)
    assert "neither recording has usable sound" in neither.value.message.lower()
    assert "--webcam-offset SECONDS" in (neither.value.suggested_action or "")


@pytest.mark.parametrize("offset_s", [0.7, -0.4])
def test_remux_sound_preserves_frames_and_lines_up_audio(tmp_path: Path, offset_s: float) -> None:
    base = _speech_like(4.0)
    screen_wav = _write_wav(tmp_path / "screen.wav", base)
    cam_wav = _write_wav(tmp_path / "cam.wav", _shift(base, offset_s))
    screen_mov = _mux_video(tmp_path / "screen.mov", screen_wav, duration_s=4.0, size="160x90")
    cam_mov = _mux_video(tmp_path / "cam.mov", cam_wav, duration_s=4.0, size="160x90", color="red")
    target = tmp_path / "out" / "t1.mov"

    with paths.operation():
        paths.validate_input(screen_mov)
        paths.validate_input(cam_mov)
        webcam.remux_sound(screen_mov, cam_mov, offset_s, target)

    screen_info = ffmpeg.probe(screen_mov)
    out_info = ffmpeg.probe(target)
    assert out_info.has_video and out_info.has_audio
    assert out_info.video_frames == screen_info.video_frames
    assert out_info.sample_rate == 48_000
    assert out_info.audio_codec == "pcm_s16le"

    sr_a, sig_a = audio.decode(screen_mov, sr=webcam.SYNC_RATE)
    _, sig_b = audio.decode(target, sr=webcam.SYNC_RATE)
    lag_s, corr = audio.lag(sig_a, sig_b, sr_a, max_lag_s=2.0)
    assert abs(lag_s) < 0.015
    assert corr > 0.5


def test_init_project_with_webcam_records_fields_remuxes_and_enforces_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    rng = np.random.default_rng(11)
    clean = _speech_like(3.0)
    noisy = clean + rng.standard_normal(len(clean)) * 0.06
    screen_wav = _write_wav(tmp_path / "screen.wav", noisy)
    cam_wav = _write_wav(tmp_path / "cam.wav", _shift(clean, 0.35))
    screen_mov = _mux_video(tmp_path / "screen.mov", screen_wav, duration_s=3.0, size="320x180")
    cam_mov = _mux_video(tmp_path / "cam.mov", cam_wav, duration_s=3.0, size="160x120", color="red")
    silent_screen = _mux_video(
        tmp_path / "silent_screen.mov", None, duration_s=3.0, size="320x180"
    )

    # Horizontal screen_recording with webcam: webcam sound wins and remuxes into .yap/webcam/t1.mov
    root = tmp_path / "proj"
    assert cli.main([
        "init", str(root), "--take", str(screen_mov), "--webcam", str(cam_mov),
        "--shape", "horizontal",
    ]) == 0
    stdout = capsys.readouterr().out
    assert "Webcam:" in stdout and "sound from webcam" in stdout
    project = load_project(root / "project.json")
    assert project.shape == "horizontal"
    assert project.video_type == "screen_recording"
    assert project.takes[0].path == ".yap/webcam/t1.mov"
    assert project.takes[0].webcam == str(cam_mov.resolve())
    assert project.takes[0].webcam_offset_s is not None
    assert abs(project.takes[0].webcam_offset_s - 0.35) < 0.01
    assert (root / ".yap/webcam/t1.mov").is_file()

    # Screen with no audio stream works when explicit offset is provided (webcam supplies audio)
    silent_root = tmp_path / "silent-proj"
    silent_project = init_project(
        silent_root, takes=[silent_screen], webcam=cam_mov, webcam_offset_s=-0.25,
        shape="horizontal",
    )
    assert silent_project.takes[0].path == ".yap/webcam/t1.mov"
    assert silent_project.takes[0].webcam_offset_s == -0.25
    assert (silent_root / ".yap/webcam/t1.mov").is_file()

    # Relative webcam path stored when inside project directory; screen wins when equal
    inside = tmp_path / "inside-proj"
    takes_dir = inside / "takes"
    takes_dir.mkdir(parents=True)
    eq_wav = _write_wav(tmp_path / "eq.wav", clean)
    eq_screen = _mux_video(takes_dir / "screen.mov", eq_wav, duration_s=3.0, size="160x90")
    eq_cam = _mux_video(takes_dir / "cam.mov", eq_wav, duration_s=3.0, size="160x90", color="green")
    eq_project = init_project(inside, takes=[eq_screen], webcam=eq_cam)
    assert eq_project.takes[0].path == "takes/screen.mov"
    assert eq_project.takes[0].webcam == "takes/cam.mov"
    assert eq_project.takes[0].webcam_offset_s == 0.0
    assert not (inside / ".yap/webcam").exists()

    # Refusals: two takes, wrong video_type, offset without webcam, audio-only webcam
    with pytest.raises(InputError, match="exactly one") as two_takes:
        init_project(tmp_path / "bad-two", takes=[screen_mov, screen_mov], webcam=cam_mov)
    assert two_takes.value.suggested_action

    with pytest.raises(ValidationError) as bad_type:
        init_project(
            tmp_path / "bad-type", takes=[screen_mov], webcam=cam_mov, video_type="talking_head"
        )
    assert bad_type.value.suggested_action == "Use --video-type screen_recording"

    with pytest.raises(ValidationError, match="webcam_offset_s"):
        init_project(tmp_path / "bad-offset", takes=[screen_mov], webcam_offset_s=0.5)

    with pytest.raises(InputError, match="must contain video"):
        init_project(tmp_path / "bad-webcam", takes=[screen_mov], webcam=cam_wav)


def test_new_project_webcam_copies_both_and_passes_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_new_project_module()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "screen.mov").write_bytes(b"synthetic screen")
    (inbox / "cam.mov").write_bytes(b"synthetic cam")

    calls: list[list[str]] = []

    def fake_run(args: list[str], **_kwargs: object) -> None:
        calls.append(args)
        project = Path(args[2])
        (project / "project.json").write_text(json.dumps({
            "schema": "yap-studio/project@1",
            "name": project.name,
            "video_type": "screen_recording",
            "takes": [{"id": "t1", "path": "takes/screen.mov", "webcam": "takes/cam.mov",
                       "webcam_offset_s": 0.0}],
        }))

    monkeypatch.setattr(module, "_probe", lambda _path: None)
    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module.shutil, "which", lambda _name: "yap-studio")
    monkeypatch.setenv("UV_TOOL_BIN_DIR", str(tmp_path / "bin"))

    assert module.main(["screen.mov", "--webcam", "cam.mov", "--shape", "horizontal"]) == 0
    project = Path(calls[0][2])
    assert calls[0][3:] == [
        "--take", str(project / "takes/screen.mov"),
        "--webcam", str(project / "takes/cam.mov"),
        "--shape", "horizontal", "--video-type", "screen_recording",
        "--style", "preset:clean_minimal", "--broll", "none",
    ]
    assert (project / "takes/screen.mov").read_bytes() == b"synthetic screen"
    assert (project / "takes/cam.mov").read_bytes() == b"synthetic cam"
    used = json.loads((inbox / ".used.json").read_text())["takes"]
    assert [item["file"] for item in used] == ["screen.mov", "cam.mov"]

    # Refusals
    assert module.main(["screen.mov", "--webcam", "screen.mov"]) == 1
    assert "cannot be both" in capsys.readouterr().err
    assert module.main(["screen.mov", "--webcam", "cam.mov", "--type", "talking_head"]) == 1
    assert "screen_recording" in capsys.readouterr().err
    assert module.main(["--name", "DIR", "TOPIC", "--webcam", "cam.mov"]) == 1
    assert "Do not combine" in capsys.readouterr().err
    assert module.main(["--add", "DIR", "--webcam", "cam.mov"]) == 1
    assert "Do not combine" in capsys.readouterr().err
