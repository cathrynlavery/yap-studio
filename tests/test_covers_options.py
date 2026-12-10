"""Automatic three-option cover generation, settings, and manifest validation."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from yap_studio import cli, receipt
from yap_studio.covers import options
from yap_studio.errors import ValidationError


def make_png(path: Path, rgb: tuple[int, int, int]) -> Path:
    """Write a tiny valid RGB PNG so ffprobe and review media checks accept it."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    width, height = 4, 4
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _seed_project(
    root: Path,
    *,
    name: str = "demo",
    shape: str = "vertical",
    hook: dict[str, Any] | None = None,
    with_hook: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "project.json").write_text(
        json.dumps({"schema": "yap-studio/project@1", "name": name, "shape": shape, "takes": []}),
        encoding="utf-8",
    )
    final = root / "final" / f"{name}.mp4"
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_bytes(b"synthetic final video")
    if with_hook:
        plans = root / "plans"
        plans.mkdir(exist_ok=True)
        payload = hook if hook is not None else {
            "schema": "yap-studio/text-hook@1",
            "ideas": ["First chosen hook", "Second hook idea", "Third hook idea"],
            "chosen": "First chosen hook",
            "source": "idea",
        }
        (plans / "text-hook.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


def fake_cover_maker(
    calls: list[dict[str, Any]],
    *,
    candidates: list[dict[str, Any]] | None = None,
    frame1: int = 30,
    refuse_frames: dict[int, Exception] | None = None,
    refuse_headlines: dict[str, Exception] | None = None,
):
    """Build a fast make_cover stub that writes distinct valid PNGs."""
    rows = candidates if candidates is not None else [
        {"frame": frame1, "score": 2.0, "motion_blur": False, "eyes_open": True},
        {"frame": frame1 + 15, "score": 1.9, "motion_blur": False, "eyes_open": True},
        {"frame": frame1 + 45, "score": 1.8, "motion_blur": False, "eyes_open": True},
        {"frame": frame1 + 90, "score": 1.7, "motion_blur": False, "eyes_open": None},
    ]
    colors = [(200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40), (40, 200, 200)]

    def stub(
        root: str | Path,
        *,
        look: str = "photo",
        values: dict[str, str | None],
        frame: int | None = None,
        name: str | None = None,
        inset: str | Path | None = None,
    ) -> dict[str, Any]:
        calls.append({"root": Path(root), "look": look, "values": dict(values),
                      "frame": frame, "name": name, "inset": inset})
        headline = values.get("headline") or ""
        if refuse_headlines and headline in refuse_headlines:
            raise refuse_headlines[headline]
        chosen_frame = frame1 if frame is None else frame
        if refuse_frames and chosen_frame in refuse_frames:
            raise refuse_frames[chosen_frame]
        png = Path(root) / "covers" / f"{name}-{look}.png"
        color = colors[(len(calls) - 1) % len(colors)]
        make_png(png, color)
        return {
            "schema": "yap-studio/cover@1",
            "look": look,
            "frame": chosen_frame,
            "pick": {
                "reason": "synthetic" if frame is None else "--frame override",
                "candidates": (
                    rows if frame is None else [{"frame": chosen_frame, "override": True}]
                ),
            },
            "outputs": [{"path": str(png), "sha256": receipt.sha256_file(png)}],
        }

    return stub


@pytest.fixture(autouse=True)
def _enable_auto_covers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("YAP_STUDIO_NO_AUTO_COVERS", raising=False)


def test_setting_cli_and_env_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from yap_studio import product_feedback
    from yap_studio.style.library import _config

    assert options.enabled() is True
    product_feedback.setting("never")
    assert cli.main(["auto-covers", "off"]) == 0
    assert capsys.readouterr().out == "Auto covers off.\n"
    assert _config()["auto_covers"] is False
    assert _config()["feedback_mode"] == "never"
    assert options.enabled() is False

    root = _seed_project(tmp_path / "proj")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(options, "make_cover", fake_cover_maker(calls))
    assert options.make_options(root, "v1") == {
        "status": "off", "paths": [], "manifest": None, "message": None,
    }
    assert calls == []

    assert cli.main(["auto-covers", "on"]) == 0
    assert capsys.readouterr().out == "Auto covers on.\n"
    assert _config()["auto_covers"] is True
    assert options.enabled() is True

    monkeypatch.setenv("YAP_STUDIO_NO_AUTO_COVERS", "1")
    assert options.enabled() is False
    assert options.make_options(root, "v1")["status"] == "off"
    assert calls == []


@pytest.mark.parametrize("shape", ["vertical", "horizontal"])
def test_make_options_generates_three_options_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str,
) -> None:
    root = _seed_project(tmp_path / "proj", shape=shape)
    calls: list[dict[str, Any]] = []
    candidates = [
        {"frame": 30, "score": 2.0, "motion_blur": False, "eyes_open": True},
        {"frame": 45, "score": 1.99, "motion_blur": False, "eyes_open": True},   # <30 from 30
        {"frame": 120, "score": 2.5, "motion_blur": True, "eyes_open": True},   # blurred
        {"frame": 150, "score": 2.4, "motion_blur": False, "eyes_open": False}, # eyes closed
        {"frame": 180, "score": 1.5, "motion_blur": False, "eyes_open": True},  # option 2
        {"frame": 195, "score": 1.49, "motion_blur": False, "eyes_open": True}, # <30 from 180
        {"frame": 90, "score": 1.2, "motion_blur": False, "eyes_open": None},   # option 3
    ]
    monkeypatch.setattr(options, "make_cover", fake_cover_maker(calls, candidates=candidates))

    result = options.make_options(root, "v1")
    assert result == {
        "status": "made",
        "paths": [
            "covers/v1-option-1-photo.png",
            "covers/v1-option-2-photo.png",
            "covers/v1-option-3-photo.png",
        ],
        "manifest": "covers/v1-options.json",
        "message": None,
    }
    assert [(c["name"], c["frame"], c["values"]["headline"]) for c in calls] == [
        ("v1-option-1", None, "First chosen hook"),
        ("v1-option-2", 180, "Second hook idea"),
        ("v1-option-3", 90, "Third hook idea"),
    ]
    manifest = json.loads((root / "covers/v1-options.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "yap-studio/cover-options@1"
    final_sha = receipt.sha256_file(root / "final/demo.mp4")
    assert manifest["video"] == {"version": "v1", "sha256": final_sha, "path": "final/demo.mp4"}
    assert [item["frame"] for item in manifest["options"]] == [30, 180, 90]
    assert [item["headline"] for item in manifest["options"]] == [
        "First chosen hook", "Second hook idea", "Third hook idea",
    ]
    assert manifest["created_at"].endswith("Z")

    loaded = options.review_options(root, "v1", final_sha)
    assert [item["path"] for item in loaded] == [
        (root / rel).resolve() for rel in result["paths"]
    ]
    assert [item["frame"] for item in loaded] == [30, 180, 90]


def test_headlines_deduplicate_skip_refused_and_fallback_to_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    too_long = "Why this very long opening title exceeds the sixty character limit"
    too_wide = "Second idea that renders too wide"
    root = _seed_project(tmp_path / "proj", hook={
        "schema": "yap-studio/text-hook@1",
        "ideas": ["Chosen line", too_long, too_wide],
        "chosen": "Chosen line",
        "source": "typed",
        "kind": "opening",
    })
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        options, "make_cover",
        fake_cover_maker(
            calls,
            refuse_headlines={too_wide: ValidationError("headline", "too wide for top third")},
        ),
    )
    result = options.make_options(root, "v1")
    assert result["status"] == "made"
    assert too_long not in [call["values"]["headline"] for call in calls]
    assert too_wide in [call["values"]["headline"] for call in calls]
    manifest = json.loads((root / "covers/v1-options.json").read_text(encoding="utf-8"))
    assert [item["headline"] for item in manifest["options"]] == [
        "Chosen line", "Chosen line", "Chosen line",
    ]


def test_frame_refusal_tries_next_candidate_and_shortage_fails_without_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _seed_project(tmp_path / "proj")
    calls: list[dict[str, Any]] = []
    candidates = [
        {"frame": 30, "score": 2.0, "motion_blur": False, "eyes_open": True},
        {"frame": 75, "score": 1.9, "motion_blur": False, "eyes_open": True},
        {"frame": 110, "score": 1.8, "motion_blur": False, "eyes_open": True},
        {"frame": 160, "score": 1.7, "motion_blur": False, "eyes_open": True},
    ]
    monkeypatch.setattr(
        options, "make_cover",
        fake_cover_maker(
            calls,
            candidates=candidates,
            refuse_frames={75: ValidationError("contrast", "contrast too low on frame 75")},
        ),
    )
    result = options.make_options(root, "v1")
    assert result["status"] == "made"
    manifest = json.loads((root / "covers/v1-options.json").read_text(encoding="utf-8"))
    assert [item["frame"] for item in manifest["options"]] == [30, 110, 160]

    # When fewer than three options can be made, already-made files stay on disk without a manifest.
    short_root = _seed_project(tmp_path / "short")
    short_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        options, "make_cover",
        fake_cover_maker(short_calls, candidates=[
            {"frame": 30, "score": 2.0, "motion_blur": False, "eyes_open": True},
            {"frame": 75, "score": 1.8, "motion_blur": False, "eyes_open": True},
        ]),
    )
    failed = options.make_options(short_root, "v1")
    assert failed["status"] == "failed"
    assert failed["manifest"] is None and failed["paths"] == []
    assert "2 of 3" in failed["message"]
    assert (short_root / "covers/v1-option-1-photo.png").is_file()
    assert (short_root / "covers/v1-option-2-photo.png").is_file()
    assert not (short_root / "covers/v1-options.json").exists()


@pytest.mark.parametrize("hook_case", ["missing", "null_chosen"])
def test_missing_or_unchosen_text_hook_fails_with_clear_message(
    tmp_path: Path, hook_case: str,
) -> None:
    if hook_case == "missing":
        root = _seed_project(tmp_path / "proj", with_hook=False)
    else:
        root = _seed_project(tmp_path / "proj", hook={
            "schema": "yap-studio/text-hook@1",
            "ideas": ["One", "Two", "Three"],
            "chosen": None,
            "source": "idea",
        })
    result = options.make_options(root, "v1")
    assert result == {
        "status": "failed",
        "paths": [],
        "manifest": None,
        "message": "no chosen text hook to use as the cover headline",
    }


def test_make_options_catches_exceptions_but_not_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _seed_project(tmp_path / "proj")
    monkeypatch.setattr(
        options, "make_cover",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom\nwith newline")),
    )
    result = options.make_options(root, "v1")
    assert result == {
        "status": "failed", "paths": [], "manifest": None, "message": "boom with newline",
    }

    monkeypatch.setattr(
        options, "make_cover",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        options.make_options(root, "v1")


def test_review_options_checks_sha_missing_files_and_path_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _seed_project(tmp_path / "proj")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(options, "make_cover", fake_cover_maker(calls))
    assert options.make_options(root, "v1")["status"] == "made"
    final_sha = receipt.sha256_file(root / "final/demo.mp4")
    manifest_path = root / "covers/v1-options.json"
    original_manifest = manifest_path.read_text(encoding="utf-8")

    # Wrong version or video hash -> [].
    assert options.review_options(root, "v2", final_sha) == []
    assert options.review_options(root, "v1", "0" * 64) == []

    # Modified cover file -> [].
    first_png = root / "covers/v1-option-1-photo.png"
    original_bytes = first_png.read_bytes()
    first_png.write_bytes(b"tampered")
    assert options.review_options(root, "v1", final_sha) == []
    first_png.write_bytes(original_bytes)
    assert len(options.review_options(root, "v1", final_sha)) == 3

    # Escaping path via .. -> [].
    outside = tmp_path / "outside.png"
    make_png(outside, (1, 2, 3))
    data = json.loads(original_manifest)
    data["options"][0]["path"] = "../outside.png"
    data["options"][0]["sha256"] = receipt.sha256_file(outside)
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    assert options.review_options(root, "v1", final_sha) == []

    # Escaping symlink inside covers -> [].
    manifest_path.write_text(original_manifest, encoding="utf-8")
    data = json.loads(original_manifest)
    link = root / "covers/link.png"
    link.symlink_to(outside)
    data["options"][0]["path"] = "covers/link.png"
    data["options"][0]["sha256"] = receipt.sha256_file(outside)
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    assert options.review_options(root, "v1", final_sha) == []
    link.unlink()

    # Missing file -> [].
    manifest_path.write_text(original_manifest, encoding="utf-8")
    first_png.unlink()
    assert options.review_options(root, "v1", final_sha) == []
