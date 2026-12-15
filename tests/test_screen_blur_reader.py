"""Secret patterns, Vision screen-text protocol, sampling, and real helper tests."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from yap_studio import ffmpeg, product_feedback, tools
from yap_studio.cache import cache_dir
from yap_studio.errors import ProcessingError, YapError
from yap_studio.screen_blur import patterns, reader

# Capture the real function before conftest's autouse fixture replaces it.
_REAL_UNAVAILABLE_REASON = reader.unavailable_reason


def _executable(path: Path, body: str) -> Path:
    """Write a test-local executable using the current Python interpreter."""
    path.write_text(f"#!{sys.executable}\n" + body, encoding="utf-8")
    path.chmod(0o700)
    return path


def _protocol(count: int = 1) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = [{"type": "header", "revision": 1}]
    for index in range(count):
        records.append(
            {
                "type": "image",
                "index": index,
                "width": 1280,
                "height": 720,
                "lines": [
                    {
                        "text": f"line {index}",
                        "confidence": 0.95,
                        "box": [0.1, 0.2, 0.4, 0.05],
                    }
                ],
            }
        )
    records.append({"type": "end", "images": count})
    return records


def _install_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout: str) -> Path:
    helper = _executable(tmp_path / "helper", f"import sys\nsys.stdout.write({stdout!r})\n")
    monkeypatch.setattr(reader, "helper_executable", lambda: helper)
    return helper


def test_scrub_uses_shared_patterns_with_unchanged_behaviour() -> None:
    fake_sk = "s" + "k-test-FAKE" + "0" * 24
    fake_gh = "gh" + "p_FAKE" + "a1b2" * 6
    fake_long = "FAKE" + "9f8e7d6c" * 4
    assert product_feedback.scrub(f"Bearer FAKEtoken123 {fake_sk}") == "[secret] [secret]"
    assert product_feedback.scrub(f"api_key=FAKEval {fake_gh}") == "[secret] [secret]"
    assert product_feedback.scrub(fake_long) == "[secret]"
    # Prefixed env var names are extended for screen text only, not scrub.
    assert product_feedback.scrub("DB_PASSWORD=FAKEval") == "DB_PASSWORD=FAKEval"


def test_find_secrets_hits_each_kind() -> None:
    fake_sk = "s" + "k-test-FAKE" + "0" * 24
    fake_gh = "gh" + "p_FAKE" + "a1b2" * 6
    fake_slack = "xox" + "b-FAKE-1234567890"
    fake_aws = "AK" + "IA" + "FAKE" + "0" * 12
    fake_long = "FAKE" + "a1b2c3d4" * 4
    fake_aws_secret = "FAKE" + "wJalrXUtn" + "/" + "K7MDENG" + "/" + "bPxRfiCY9876543210"
    fake_b64_plus = "FAKE" + "47DEQpj8H" + "+" + "TImW5JC" + "+" + "QeRkm5NMpJWZG3hS="
    jwt_header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=").decode()
    jwt_payload = base64.urlsafe_b64encode(b'{"sub":"FAKE-user-123"}').rstrip(b"=").decode()
    fake_jwt = f"{jwt_header}.{jwt_payload}." + "FAKE" + "s1gN4tUr3_abC-dEf0123"
    fake_pem = "-----BEGIN " + "RSA PRIVATE KEY-----"
    fake_url = "postgres://" + "admin:FAKEpass123" + "@db.example.invalid:5432/app"

    cases = [
        ("Bearer FAKEtoken123", "assignment"),
        ("DB_PASSWORD=FAKEpass123", "assignment"),
        (f"OPENAI_API_KEY={fake_sk}", "assignment"),
        ('api_key: "FAKEvalue"', "assignment"),
        (fake_sk, "key"),
        (fake_gh, "key"),
        (fake_slack, "key"),
        (fake_aws, "key"),
        (fake_jwt, "jwt"),
        (fake_long, "long_token"),
        (fake_aws_secret, "long_token"),
        (fake_b64_plus, "long_token"),
        (fake_pem, "private_key"),
        (fake_url, "credential_url"),
    ]
    for sample, expected_kind in cases:
        found = patterns.find_secrets(sample)
        assert any(kind == expected_kind for kind, _, _ in found), (sample, found)
        for kind, start, end in found:
            assert 0 <= start < end <= len(sample)
            assert kind in {name for name, _ in patterns.SCREEN_PATTERNS}


def test_find_secrets_flags_url_query_and_fragment_tokens() -> None:
    code_token = "FAKE" + "a1b2c3d4e" * 4
    access_token = "FAKE" + "9z8y7x6w5" * 4
    assert len(code_token) == 40
    assert len(access_token) == 40

    login_prefix = "https://app.example.com/login?code="
    login_url = login_prefix + code_token
    login_found = patterns.find_secrets(login_url)
    assert login_found == [("long_token", len(login_prefix), len(login_url))]
    assert login_url[login_found[0][1] : login_found[0][2]] == code_token

    callback_prefix = "https://app.example.com/callback#access_token="
    callback_url = callback_prefix + access_token + "&expires_in=3600"
    callback_found = patterns.find_secrets(callback_url)
    callback_long = [
        (start, end) for kind, start, end in callback_found if kind == "long_token"
    ]
    assert callback_long == [(len(callback_prefix), len(callback_prefix) + len(access_token))]
    assert callback_url[callback_long[0][0] : callback_long[0][1]] == access_token


@pytest.mark.parametrize(
    "sample",
    [
        "Welcome to the quarterly planning review.",
        "alice.smith@example.invalid",
        "very_long_email_local_part_for_testing_12345@example.invalid",
        "https://example.com/docs/getting-started",
        "https://example.com/search?page=2&q=video",
        "https://docs.example.invalid/guides/getting-started/overview",
        "https://example.invalid:8080/users/alice@example.invalid",
        "https://example.com/some/long/path/to/a/page.html",
        "https://example.com/Some/Long/Path123/WithMixedCase456/Segment789",
        "/usr/local/bin/python3",
        "~/Developer/project/src/main.py",
        "/srv/demo/Projects/very_long_repository_name_2026/README.md",
        "/srv/alice/Projects/App2026/src/Components/Header",
        "mnt/Data/Developer/MyApp2/src/BuildArtifacts",
        "Best+Python+Tutorial+2026+Guide+Advanced",
        "captions.max_characters_per_phrase",
        "com.example.VeryLongServiceName1234567890.Handler",
        "release_archive_2026_12_14_production_build.tar.gz",
        "ey" + "J1234.abcdefgh.ijklmnop",
        "ey" + "J12345.abcdefg.ijklmnop",
        "ey" + "J12345.abcdefgh.ijklmno",
        "AAAaaa111/" * 4,
        "AbCdEfGhIjKlMnOpQrStUvWxYz/AbCdEfGhIjKlM",
    ],
)
def test_find_secrets_misses_prose_emails_urls_and_paths(sample: str) -> None:
    assert patterns.find_secrets(sample) == []


def test_text_sha256_normalizes_case_and_all_whitespace() -> None:
    expected = hashlib.sha256(b"fake-token-123").hexdigest()
    assert patterns.text_sha256("FAKE-TOKEN-123") == expected
    assert patterns.text_sha256("  Fake-\tToken-\n 123\r\u00a0") == expected
    assert len(expected) == 64


@pytest.mark.parametrize(
    ("start_s", "end_s", "every", "expected"),
    [
        (0.0, 2.0, 0.5, [0.0, 0.5, 1.0, 1.5]),
        (0.0, 2.1, 0.5, [0.0, 0.5, 1.0, 1.5, 2.0]),
        (0.0, 0.45, 0.15, [0.0, 0.15, 0.3]),
        (1.0, 2.0, 0.5, [1.0, 1.5]),
        (0.0, 0.1, 0.5, [0.0]),
        (2.0, 2.0, 0.5, []),
        (2.5, 2.0, 0.5, []),
    ],
)
def test_sample_times(start_s: float, end_s: float, every: float, expected: list[float]) -> None:
    assert reader.sample_times(start_s, end_s, every) == expected


@pytest.mark.parametrize(
    ("start_s", "end_s", "every"),
    [(-0.1, 1.0, 0.5), (0.0, 1.0, 0.0), (0.0, 1.0, -0.5), (float("nan"), 1.0, 0.5)],
)
def test_sample_times_rejects_bad_arguments(start_s: float, end_s: float, every: float) -> None:
    with pytest.raises(ValueError):
        reader.sample_times(start_s, end_s, every)


def test_default_conftest_disables_screen_text() -> None:
    assert reader.unavailable_reason() == "screen text is not read in tests"


def test_unavailable_reason_off_darwin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reader, "unavailable_reason", _REAL_UNAVAILABLE_REASON)
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(reader.sys, "platform", "linux")
    monkeypatch.setattr(reader.platform, "system", lambda: "Linux")
    assert reader.unavailable_reason() == (
        "reading screen text uses the macOS Vision framework; this computer runs Linux"
    )


def test_unavailable_reason_missing_xcode_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reader, "unavailable_reason", _REAL_UNAVAILABLE_REASON)
    root = tmp_path / "cache"
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(root))
    monkeypatch.setattr(reader.sys, "platform", "darwin")
    monkeypatch.setattr(tools, "find_tool", lambda _: None)
    assert reader.unavailable_reason() == (
        "reading screen text needs the Xcode command line tools "
        "(xcode-select --install) to build its helper"
    )
    assert not root.exists()


def test_unavailable_reason_accepts_cached_helper_without_xcrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reader, "unavailable_reason", _REAL_UNAVAILABLE_REASON)
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(reader.sys, "platform", "darwin")
    monkeypatch.setattr(tools, "find_tool", lambda _: None)
    helper = reader.helper_path()
    helper.parent.mkdir(parents=True)
    _executable(helper, "import sys\nsys.exit(0)\n")
    assert reader.unavailable_reason() is None


def test_helper_compile_is_cached_by_source_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = tmp_path / "calls.jsonl"
    _executable(
        tmp_path / "xcrun",
        "import json, pathlib, sys\n"
        f"with pathlib.Path({str(calls)!r}).open('a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "out.write_text('#!/bin/sh\\nexit 0\\n')\n"
        "out.chmod(0o700)\n",
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    helper = reader.helper_executable()
    digest = hashlib.sha256(reader.helper_source().read_bytes()).hexdigest()
    assert helper == cache_dir("helpers") / f"yap-screen-text-{digest[:16]}"
    assert reader.helper_executable() == helper
    recorded = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(recorded) == 1
    assert recorded[0][:3] == ["swiftc", "-O", "-o"]
    assert recorded[0][-1] == str(reader.helper_source())


@pytest.mark.parametrize(
    "failure",
    [
        "missing-header",
        "missing-end",
        "after-end",
        "bad-json",
        "out-of-order",
        "wrong-end-count",
        "wrong-revision",
        "bad-box-length",
        "bad-box-negative",
        "bad-box-overflow",
        "bad-box-bool",
        "bad-confidence",
        "bad-text",
    ],
)
def test_malformed_helper_output_raises_processing_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    records = _protocol(count=2)
    if failure == "missing-header":
        records.pop(0)
    elif failure == "missing-end":
        records.pop()
    elif failure == "after-end":
        records.append({"type": "end", "images": 2})
    elif failure == "out-of-order":
        records[1]["index"], records[2]["index"] = 1, 0
    elif failure == "wrong-end-count":
        records[-1]["images"] = 3
    elif failure == "wrong-revision":
        records[0]["revision"] = 2
    elif failure == "bad-box-length":
        records[1]["lines"][0]["box"] = [0.1, 0.2, 0.3]
    elif failure == "bad-box-negative":
        records[1]["lines"][0]["box"] = [-0.1, 0.2, 0.3, 0.1]
    elif failure == "bad-box-overflow":
        records[1]["lines"][0]["box"] = [0.8, 0.2, 0.5, 0.1]
    elif failure == "bad-box-bool":
        records[1]["lines"][0]["box"] = [True, 0.2, 0.1, 0.1]
    elif failure == "bad-confidence":
        records[1]["lines"][0]["confidence"] = 1.5
    elif failure == "bad-text":
        records[1]["lines"][0]["text"] = 42
    stdout = "\n".join(json.dumps(record) for record in records) + "\n"
    if failure == "bad-json":
        stdout = "not-json\n" + stdout
    _install_protocol(tmp_path, monkeypatch, stdout)
    with pytest.raises(ProcessingError) as caught:
        reader.read_images([tmp_path / "a.png", tmp_path / "b.png"])
    assert caught.value.code == "screen_text_output"
    assert caught.value.returncode == 0


def test_read_images_batches_at_200(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "batches.jsonl"
    helper = _executable(
        tmp_path / "helper",
        "import json, pathlib, sys\n"
        f"with pathlib.Path({str(log)!r}).open('a') as out:\n"
        "    out.write(json.dumps(len(sys.argv[1:])) + '\\n')\n"
        "print(json.dumps({'type': 'header', 'revision': 1}))\n"
        "for i, _ in enumerate(sys.argv[1:]):\n"
        "    print(json.dumps({'type': 'image', 'index': i, 'width': 10, 'height': 10, "
        "'lines': []}))\n"
        "print(json.dumps({'type': 'end', 'images': len(sys.argv[1:])}))\n",
    )
    monkeypatch.setattr(reader, "helper_executable", lambda: helper)
    assert reader.read_images([]) == []
    assert not log.exists()
    images = [tmp_path / f"{i:03d}.png" for i in range(205)]
    results = reader.read_images(images)
    assert len(results) == 205
    assert [json.loads(line) for line in log.read_text().splitlines()] == [200, 5]


def test_read_video_handles_still_and_cleans_temporary_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    still = tmp_path / "frame.png"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:size=320x180:duration=0.1",
            "-frames:v",
            "1",
            str(still),
        ],
        timeout_s=30,
    )
    seen: list[list[str]] = []
    helper = _executable(
        tmp_path / "helper",
        "import json, sys\n"
        "print(json.dumps({'type': 'header', 'revision': 1}))\n"
        "for i, p in enumerate(sys.argv[1:]):\n"
        "    print(json.dumps({'type': 'image', 'index': i, 'width': 320, 'height': 180, "
        "'lines': [{'text': p, 'confidence': 1.0, 'box': [0.1, 0.1, 0.2, 0.1]}]}))\n"
        "print(json.dumps({'type': 'end', 'images': len(sys.argv[1:])}))\n",
    )
    monkeypatch.setattr(reader, "helper_executable", lambda: helper)

    still_result = reader.read_video(still)
    assert len(still_result) == 1
    assert still_result[0][0] == 0.0
    assert still_result[0][1].width == 320
    assert Path(still_result[0][1].lines[0].text) == still.resolve()

    clip = tmp_path / "clip.mp4"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:size=320x180:rate=30:duration=1.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        timeout_s=30,
    )
    video_result = reader.read_video(clip, start_s=0.0, end_s=1.5, every=0.5)
    assert [t for t, _ in video_result] == [0.0, 0.5, 1.0]
    seen.append([text.lines[0].text for _, text in video_result])
    # Temporary PNG frames are deleted as soon as read_video returns.
    for path_str in seen[0]:
        assert not Path(path_str).exists()


def _png_center_luma(path: Path, width: int, height: int) -> float:
    raw = ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        timeout_s=30,
        binary=True,
    ).stdout
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
    return float(pixels[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4].mean())


def test_read_video_catches_brief_three_frame_flash_and_caps_static_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flash = tmp_path / "flash.mp4"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:size=160x90:rate=30:duration=1.5",
            "-vf",
            "drawbox=x=30:y=15:w=100:h=60:color=white:t=fill:enable='between(n,20,22)'",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(flash),
        ],
        timeout_s=30,
    )
    captured: list[tuple[Path, float]] = []

    def fake_read_images(paths: list[Path]) -> list[reader.ImageText]:
        out: list[reader.ImageText] = []
        for frame_path in paths:
            captured.append((frame_path, _png_center_luma(frame_path, 160, 90)))
            out.append(reader.ImageText(160, 90, ()))
        return out

    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(reader, "read_images", fake_read_images)

    flash_result = reader.read_video(flash)
    assert len(flash_result) == len(captured)
    by_time = [
        (t, luma) for (t, _), (_, luma) in zip(flash_result, captured, strict=True)
    ]
    bright = [(t, luma) for t, luma in by_time if luma > 200.0]
    assert len(bright) >= 1
    assert any(20 / 30 - 1e-4 <= t <= 22 / 30 + 1e-4 for t, _ in bright), by_time
    # The frame immediately after the 3-frame flash returns to black at frame 23.
    after_flash = [(t, luma) for t, luma in by_time if abs(t - 23 / 30) <= 1e-4]
    assert after_flash and after_flash[0][1] < 20.0, by_time
    for frame_path, _ in captured:
        assert not frame_path.exists()

    # A 3-second static clip still yields at most ~2 frames per second.
    captured.clear()
    static = tmp_path / "static.mp4"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:size=160x90:rate=30:duration=3.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(static),
        ],
        timeout_s=30,
    )
    static_result = reader.read_video(static)
    assert [t for t, _ in static_result] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert len(static_result) <= 6


def test_read_video_frames_mode_selects_fps30_range_and_validates_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "clip.mp4"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:size=160x90:rate=30:duration=2.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        timeout_s=30,
    )
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(
        reader,
        "read_images",
        lambda paths: [reader.ImageText(160, 90, ()) for _ in paths],
    )

    samples = reader.read_video(clip, frames=(15, 45))
    assert [t for t, _ in samples] == [0.5, 1.0]
    assert reader.read_video(clip, frames=(30, 30)) == []
    assert reader.read_video(clip, frames=(40, 30)) == []

    for bad_kwargs in (
        {"frames": (-1, 10)},
        {"frames": (True, 10)},
        {"frames": (0, 10), "start_s": 1.0},
        {"frames": (0, 10), "end_s": 2.0},
    ):
        with pytest.raises(ValueError):
            reader.read_video(clip, **bad_kwargs)  # type: ignore[arg-type]


def test_read_video_fails_closed_on_helper_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = (
        "Couldn't read the screen text to check for secrets; "
        "run it again when the Mac is less busy."
    )
    clip = tmp_path / "clip.mp4"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:size=160x90:rate=30:duration=1.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        timeout_s=30,
    )
    helper = _executable(
        tmp_path / "failing-helper",
        "import sys\n"
        "sys.stderr.write('Vision failed at image 0: CRImageReaderError error 1\\n')\n"
        "sys.exit(4)\n",
    )
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)
    monkeypatch.setattr(reader, "helper_executable", lambda: helper)

    with pytest.raises(ProcessingError) as caught:
        reader.read_video(clip, every=0.5)
    assert isinstance(caught.value, YapError)
    assert caught.value.message == expected
    assert str(caught.value) == expected
    assert caught.value.returncode == 4
    assert caught.value.code == "yap-screen-text_exit_4"
    assert caught.value.suggested_action is not None
    assert "again" in caught.value.suggested_action.lower()
    assert "later" in caught.value.suggested_action.lower()

    exit3 = _executable(
        tmp_path / "unreadable-helper",
        "import sys\nsys.stderr.write('Cannot decode image\\n')\nsys.exit(3)\n",
    )
    monkeypatch.setattr(reader, "helper_executable", lambda: exit3)
    with pytest.raises(ProcessingError) as caught_exit3:
        reader.read_images([tmp_path / "a.png"])
    assert caught_exit3.value.message == expected
    assert caught_exit3.value.returncode == 3


_REAL_HELPER = pytest.mark.skipif(
    sys.platform != "darwin" or tools.find_tool("xcrun") is None,
    reason="real Vision helper needs macOS and xcrun",
)


@pytest.mark.helpers
@_REAL_HELPER
def test_real_vision_helper_reads_drawn_fake_key(tmp_path: Path) -> None:
    assert reader.unavailable_reason() is None
    helper = reader.helper_executable()
    check = tools.run_tool("yap-screen-text", ["--check"], timeout_s=30, executable=helper)
    assert json.loads(check.stdout) == {"supported": True, "revision": 1}

    fake_key = "s" + "k-test-FAKE" + "0" * 24
    line = f"API_KEY={fake_key}"
    draw_x, draw_y, font_size = 100, 140, 36
    frame = tmp_path / "secret.png"
    swift_env = {**os.environ, "SWIFT_MODULECACHE_PATH": str(tmp_path / "swift-cache")}
    subprocess.run(
        [
            "swift",
            str(Path(__file__).parent / "fixtures/text_frame.swift"),
            str(frame),
            "1280",
            "720",
            str(draw_x),
            str(draw_y),
            str(font_size),
            line,
        ],
        check=True,
        capture_output=True,
        env=swift_env,
    )
    video = tmp_path / "secret.mp4"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-loop",
            "1",
            "-framerate",
            "30",
            "-t",
            "1.0",
            "-i",
            str(frame),
            "-frames:v",
            "30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        timeout_s=30,
    )

    samples = reader.read_video(video, every=0.5)
    assert [t for t, _ in samples] == [0.0, 0.5]
    _, image = samples[0]
    assert (image.width, image.height) == (1280, 720)

    matched_boxes: list[tuple[float, float, float, float]] = []
    for text_line in image.lines:
        found = patterns.find_secrets(text_line.text)
        if any(kind in {"key", "assignment"} for kind, _, _ in found):
            matched_boxes.append(text_line.box)
    assert matched_boxes, f"expected secret match in OCR lines: {image.lines}"

    bx, by, bw, bh = matched_boxes[0]
    left_px, top_px = bx * image.width, by * image.height
    right_px, bottom_px = (bx + bw) * image.width, (by + bh) * image.height
    # Drawn near the top-left (x=100, y=140, fontsize=36); verifies top-left origin and coverage.
    assert left_px <= draw_x + 40
    assert right_px >= draw_x + 500
    assert top_px <= draw_y + 20
    assert bottom_px >= draw_y + 20
    assert top_px < image.height * 0.4
