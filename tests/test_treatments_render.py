"""Hook treatments exercised through real text, matte, composite, and CLI surfaces."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from test_treatments_layers import needs_libass

from yap_studio import ffmpeg
from yap_studio.cli import main
from yap_studio.errors import OutputPathError, ValidationError
from yap_studio.faces.model import VideoIdentity
from yap_studio.matte.model import Cleanup, MatteData
from yap_studio.project.model import Word, Words
from yap_studio.receipt import sha256_file
from yap_studio.treatments import layers, render
from yap_studio.treatments.model import PLAN_SCHEMA, load_plan

WIDTH, HEIGHT, FRAMES = 1080, 1920, 120
FPS = Fraction(30)
STYLE = {"box_font": "Helvetica", "word_font": "Georgia", "reveal_font": "Helvetica"}


def write_plan(folder: Path, beats: list[dict]) -> Path:
    path = folder / "plan.json"
    path.write_text(json.dumps({"schema": PLAN_SCHEMA, "style": STYLE, "beats": beats}))
    return path


def text_box(text: str = "One idea", **overrides) -> dict:
    return {"id": "box", "treatment": "text_box", "start_s": 0.5, "end_s": 1.5,
            "lines": [text], **overrides}


def behind_word(text: str = "WONDERFUL", **overrides) -> dict:
    return {"id": "word", "treatment": "behind_words", "end_s": 2, "y": 640,
            "words": [{"text": text, "start_s": 1.5}], **overrides}


def reveal(**overrides) -> dict:
    return {"id": "reveal", "treatment": "cutout_reveal", "start_s": 2, "end_s": 3.5,
            "reveal_s": 0.5, "lines": ["Start with one idea"], "y": 640, **overrides}


def write_words(folder: Path, tokens: list[tuple[str, float]]) -> Path:
    document = Words("t1", "a" * 64, "source", 0, "faster-whisper", None, "b" * 64,
                     tuple(Word(f"t1:{i}", text, start, start + 0.1)
                           for i, (text, start) in enumerate(tokens, start=1)))
    path = folder / "words.json"
    path.write_text(json.dumps(document.to_dict()))
    return path


def luma(path: Path, frame: int) -> np.ndarray:
    raw = ffmpeg.run([
        "ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select=eq(n\\,{frame})",
        "-frames:v", "1", "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1",
    ], timeout_s=30, binary=True).stdout
    return np.frombuffer(raw, np.uint8, count=WIDTH * HEIGHT).reshape(HEIGHT, WIDTH)


def audio_hash(path: Path) -> str:
    return ffmpeg.run([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-c:a", "copy",
        "-f", "hash", "-hash", "sha256", "pipe:1",
    ], timeout_s=30).stdout


@dataclass
class Media:
    plate: Path
    matte: Path
    person: np.ndarray


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> Media:
    root = tmp_path_factory.mktemp("treatments-media")
    plate = root / "plate.mp4"
    ffmpeg.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        f"color=c=0x203040:s={WIDTH}x{HEIGHT}:r={FPS}",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-map", "0:v:0", "-map", "1:a:0", "-frames:v", str(FRAMES),
        "-t", str(float(FRAMES / FPS)), "-c:v", "libx264", "-qp", "0",
        "-pix_fmt", "yuv420p", "-c:a", "aac", str(plate),
    ], timeout_s=60)
    folder = root / "matte"
    folder.mkdir()
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    person = ((xx - 540) / 140) ** 2 + ((yy - 640) / 250) ** 2 <= 1
    pixels = np.where(person, 255, 0).astype(np.uint8)
    image = root / "ellipse.pgm"
    image.write_bytes(f"P5\n{WIDTH} {HEIGHT}\n255\n".encode() + pixels.tobytes())
    matte = folder / "matte.mkv"
    ffmpeg.run([
        "ffmpeg", "-v", "error", "-loop", "1", "-framerate", str(FPS), "-i", str(image),
        "-frames:v", str(FRAMES), "-c:v", "ffv1", "-pix_fmt", "gray", str(matte),
    ], timeout_s=60)
    data = MatteData(
        "measured", None,
        VideoIdentity(plate.name, sha256_file(plate), FRAMES, FPS, WIDTH, HEIGHT),
        {"name": "synthetic-test-matte"}, Cleanup(False, 0, 255, 0),
        {"file": "matte.mkv", "sha256": sha256_file(matte), "codec": "ffv1", "pix_fmt": "gray"},
        tuple(float(i / FPS) for i in range(FRAMES)), float(FRAMES / FPS),
        tuple(float(person.mean()) for _ in range(FRAMES)),
    )
    (folder / "matte.json").write_text(json.dumps(data.to_dict()))
    return Media(plate, folder, person)


@needs_libass
def test_render_pixels_exact_windows_audio_and_receipt(
    media: Media, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = write_plan(tmp_path, [text_box(), behind_word(), reveal()])
    words = write_words(tmp_path, [("One", 0), ("idea", 0.1), ("Wonderful!", 1.5),
                                   ("Start", 2), ("with", 2.1)])
    out = tmp_path / "out.mp4"
    captured = {}
    original = render.render_layers

    def capture(*args, **kwargs):
        layers = original(*args, **kwargs)
        for layer in layers:
            raw = ffmpeg.run([
                "ffmpeg", "-v", "error", "-i", str(layer.path), "-frames:v", "1",
                "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1",
            ], timeout_s=30, binary=True).stdout
            captured[layer.key] = (layer, np.frombuffer(raw, np.uint8).reshape(
                layer.height, layer.width, 4))
        return layers

    monkeypatch.setattr(render, "render_layers", capture)
    report = render.render_treatments(media.plate, plan, out, matte_dir=media.matte, words=words)
    info = ffmpeg.probe(out, count_frames=True)
    assert info.video_frames == FRAMES and info.fps == FPS and info.has_audio
    assert audio_hash(out) == audio_hash(media.plate)
    plate = luma(media.plate, 0).astype(int)

    # Every captured word glyph under the ellipse is restored from the plate;
    # glyphs outside the ellipse still contribute visible pixels.
    layer, pixels = captured["word/word0"]
    ys, xs = slice(layer.y, layer.y + layer.height), slice(layer.x, layer.x + layer.width)
    ink = pixels[..., 3] >= 230
    person = media.person[ys, xs]
    assert np.count_nonzero(ink & person) > 1000
    assert np.count_nonzero(ink & ~person) > 1000
    diff = np.abs(luma(out, 45).astype(int) - plate)[ys, xs]
    assert np.quantile(diff[ink & person], 0.99) <= 4
    assert np.count_nonzero(diff[ink & ~person] > 30) > 1000

    # A short reveal is front on frame 74 and behind from frame 75, exactly.
    before = np.abs(luma(out, 74).astype(int) - plate)
    after = np.abs(luma(out, 75).astype(int) - plate)
    assert np.count_nonzero(before[media.person] > 30) > 1000
    assert np.quantile(after[media.person], 0.999) <= 4
    assert np.count_nonzero(after[~media.person] > 30) > 1000

    box_layer = captured["box/line0"][0]
    bx, by, bw, bh = box_layer.box
    for frame in (14, 45):
        diff = np.abs(luma(out, frame).astype(int) - plate)
        assert diff[by:by + bh, bx:bx + bw].max() <= 4
    for frame in (15, 44):
        diff = np.abs(luma(out, frame).astype(int) - plate)
        assert np.count_nonzero(diff[by:by + bh, bx:bx + bw] > 30) > 1000
        outside = diff.copy()
        outside[box_layer.y:box_layer.y + box_layer.height,
                box_layer.x:box_layer.x + box_layer.width] = 0
        assert np.quantile(outside, 0.999) <= 4
    for frame in (0, 105, 119):
        assert np.abs(luma(out, frame).astype(int) - plate).max() <= 4

    assert report == json.loads(Path(f"{out}.treatments.json").read_text())
    assert report["schema"] == render.RECEIPT_SCHEMA
    assert report["captions"] == "not burned" and report["grounded"] is True
    assert report["plan"] == {"path": str(plan), "sha256": sha256_file(plan)}
    assert report["plate"] == {"path": str(media.plate), "sha256": sha256_file(media.plate),
                               "frames": FRAMES, "fps": "30"}
    assert report["output"] == {"path": str(out), "sha256": sha256_file(out), "frames": FRAMES}
    assert report["matte_sha256"] == sha256_file(media.matte / "matte.mkv")
    assert [beat["id"] for beat in report["beats"]] == ["box", "word", "reveal"]
    assert [beat["look"] for beat in report["beats"]] == ["white_box", None, None]
    records = [layer for beat in report["beats"] for layer in beat["layers"]]
    ordered = sorted(records, key=lambda layer: layer["draw_order"])
    assert [layer["id"] for layer in ordered] == [
        "word/word0@45", "reveal/text@75", "box/line0@15", "reveal/text@60"]
    assert [layer["placement"] for layer in ordered] == [
        "behind_head", "behind_head", "front", "front"]
    assert [(w["start_frame"], w["end_frame"]) for beat in report["beats"]
            for w in beat["frame_windows"]] == [(15, 45), (45, 60), (60, 75), (75, 105)]
    for record in records:
        source = captured[record["key"]][0]
        assert record["box"] == list(source.box)
        assert record["painted"] == list(source.painted)
        assert record["fonts"] == list(source.fonts) and record["fonts"]
        assert record["size_px"] == source.size_px
        assert source.path.exists() is False
        if record["placement"] == "behind_head":
            assert 0.5 <= record["worst_visible_share"] < 1
        else:
            assert record["worst_visible_share"] is None
    assert set(tmp_path.iterdir()) == {plan, words, out, Path(f"{out}.treatments.json")}


@pytest.mark.parametrize("beat", [behind_word(), reveal()])
@pytest.mark.parametrize("matte_state", ["missing", "unavailable", "wrong_hash", "wrong_frames"])
@needs_libass
def test_refuse_bad_matte_before_layers(
    media: Media, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, beat: dict, matte_state: str,
) -> None:
    plan = write_plan(tmp_path, [beat])
    out = tmp_path / "out.mp4"
    folder = None
    if matte_state != "missing":
        folder = tmp_path / "matte"
        shutil.copytree(media.matte, folder)
        data = json.loads((folder / "matte.json").read_text())
        if matte_state == "unavailable":
            data.update(status="unavailable", reason="no backend", backend={}, matte=None,
                        times=None, end_time=None, coverage=None)
        elif matte_state == "wrong_hash":
            data["video"]["sha256"] = "0" * 64
        else:
            data["video"]["frames"] -= 1
            data["times"] = data["times"][:-1]
            data["coverage"] = data["coverage"][:-1]
        (folder / "matte.json").write_text(json.dumps(data))

    def unexpected(*args, **kwargs):
        pytest.fail("layers must not render before matte validation")

    monkeypatch.setattr(render, "render_layers", unexpected)
    with pytest.raises(ValidationError, match="matte"):
        render.render_treatments(media.plate, plan, out, matte_dir=folder)
    assert not out.exists() and not Path(f"{out}.treatments.json").exists()
    assert not list(tmp_path.glob(".treatments-*"))


@needs_libass
def test_fully_hidden_word_is_refused_and_output_removed(media: Media, tmp_path: Path) -> None:
    plan = write_plan(tmp_path, [behind_word("I")])
    out = tmp_path / "out.mp4"
    with pytest.raises(ValidationError, match="worst visible share.*below 0.5") as error:
        render.render_treatments(media.plate, plan, out, matte_dir=media.matte)
    assert error.value.parameter == "beats[0].words[0]"
    assert "Move y" in error.value.suggested_action
    assert set(tmp_path.iterdir()) == {plan}


@needs_libass
def test_compositor_fallback_is_refused(
    media: Media, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = write_plan(tmp_path, [behind_word()])
    out = tmp_path / "out.mp4"
    original = render.composite_video

    def fallback(*args, **kwargs):
        return replace(original(*args, **kwargs), matte_used=False)

    monkeypatch.setattr(render, "composite_video", fallback)
    with pytest.raises(ValidationError, match="did not use"):
        render.render_treatments(media.plate, plan, out, matte_dir=media.matte)
    assert set(tmp_path.iterdir()) == {plan}


@pytest.mark.parametrize(("text", "tokens", "passes"), [
    ("ONE, idea!", [("One", 0), ("idea.", 0.1)], True),
    ("can't stop", [("Can't", 0), ("stop!", 0.1)], True),
    ("well-known", [("well", 0), ("known", 0.1)], True),
    ("well-known", [("well-known", 0)], True),
    ("10 ideas", [("ten", 0), ("ideas", 0.1)], True),
    ("$10", [("ten", 0), ("dollars", 0.1)], True),
    ("Novel idea", [("One", 0), ("idea", 0.1)], False),
    ("11 ideas", [("ten", 0), ("ideas", 0.1)], False),
    ("$10", [("ten", 0)], False),
    ("r2d2", [("idea", 0)], False),
    ("well-known", [("well", 0)], False),
    ("cant", [("can't", 0)], False),
])
def test_ground_lines(tmp_path: Path, text: str, tokens: list, passes: bool) -> None:
    plan = load_plan(write_plan(tmp_path, [text_box(text)]))
    words = write_words(tmp_path, tokens)
    if passes:
        render._ground(plan, words)
    else:
        with pytest.raises(ValidationError, match="not in the transcript") as error:
            render._ground(plan, words)
        assert error.value.parameter == "beats[0].lines[0]"


@pytest.mark.parametrize(("text", "tokens", "passes"), [
    ("idea", [("Idea!", 0.5)], True),
    ("idea", [("idea", 2.5)], True),
    ("idea", [("idea", 0.49)], False),
    ("idea", [("idea", 2.51)], False),
    ("novel", [("idea", 1.5)], False),
    ("10", [("ten", 1.5)], True),
    ("10", [("ten", 3)], False),
    ("well-known", [("well", 1.4), ("known", 1.6)], True),
    ("well-known", [("well", 1.4), ("known", 3)], False),
    ("idea", [("idea", 0), ("idea", 1.5)], True),
])
def test_ground_behind_word_timing(tmp_path: Path, text: str, tokens: list, passes: bool) -> None:
    plan = load_plan(write_plan(tmp_path, [behind_word(text)]))
    words = write_words(tmp_path, tokens)
    if passes:
        render._ground(plan, words)
    else:
        with pytest.raises(ValidationError) as error:
            render._ground(plan, words)
        assert error.value.parameter == "beats[0].words[0]"
        assert text in error.value.detail


@pytest.mark.parametrize("beat", [text_box(), behind_word(), reveal()])
@pytest.mark.parametrize("json_output", [False, True])
def test_cli_check_requires_libass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
    beat: dict, json_output: bool,
) -> None:
    monkeypatch.setattr(layers, "_has_libass", lambda: False)
    monkeypatch.setattr(ffmpeg, "run", lambda *a, **k: pytest.fail("must not render text"))
    plan = write_plan(tmp_path, [beat])
    assert main(["treatments", "check", str(plan),
                 *(["--json"] if json_output else [])]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "hook treatments need an ffmpeg built with libass (the ass filter)" in captured.err
    assert "homebrew-ffmpeg/ffmpeg/ffmpeg, then run the command again" in captured.err
    if json_output:
        assert json.loads(captured.err)["error"]["code"] == "invalid_input"


@pytest.mark.parametrize("json_output", [False, True])
def test_empty_check_without_libass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
    json_output: bool,
) -> None:
    checks = []

    def unavailable() -> bool:
        checks.append("libass")
        return False

    monkeypatch.setattr(layers, "_has_libass", unavailable)
    monkeypatch.setattr(render, "verify_font", lambda *a: pytest.fail("must not touch fonts"))
    plan = write_plan(tmp_path, [])
    report = render.check_treatments(plan)
    assert report["valid"] and report["beats"] == 0
    assert main(["treatments", "check", str(plan),
                 *(["--json"] if json_output else [])]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert "plan has no beats; nothing to render" in captured.out
    if json_output:
        assert json.loads(captured.out) == report
    assert checks == []


@pytest.mark.parametrize("json_output", [False, True])
@needs_libass
def test_cli_check_and_empty_render(
    media: Media, tmp_path: Path, capsys: pytest.CaptureFixture, json_output: bool,
) -> None:
    plan = write_plan(tmp_path, [text_box()])
    words = write_words(tmp_path, [("One", 0), ("idea", 0.1)])
    flags = ["--json"] if json_output else []
    assert main(["treatments", "check", str(plan), "--plate", str(media.plate),
                 "--words", str(words), *flags]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    if json_output:
        report = json.loads(captured.out)
        assert report["valid"] and report["grounded"]
        assert report["frame_windows"][0]["start_frame"] == 15
    else:
        assert "plan valid" in captured.out
    write_plan(tmp_path, [text_box("missing")])
    assert main(["treatments", "check", str(plan), "--words", str(words), *flags]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "beats[0].lines[0]" in captured.err
    if json_output:
        assert json.loads(captured.err)["error"]["code"] == "invalid_parameter"
    write_plan(tmp_path, [])
    assert main(["treatments", "check", str(plan), *flags]) == 0
    assert "no beats" in capsys.readouterr().out
    out = tmp_path / "out.mp4"
    assert main(["treatments", "render", str(media.plate), str(plan), "--out", str(out),
                 *flags]) == 2
    assert "plan has no beats; nothing to render" in capsys.readouterr().err
    assert not out.exists()
    plan.write_text("{}")
    assert main(["treatments", "check", str(plan), *flags]) == 2
    assert "schema" in capsys.readouterr().err


@needs_libass
def test_render_default_style_without_style_block(media: Media, tmp_path: Path) -> None:
    plan = write_plan(tmp_path, [text_box(), behind_word(), reveal()])
    document = json.loads(plan.read_text())
    del document["style"]
    plan.write_text(json.dumps(document))
    assert render.check_treatments(plan, plate=media.plate)["valid"]
    out = tmp_path / "default.mp4"
    report = render.render_treatments(media.plate, plan, out, matte_dir=media.matte)
    assert ffmpeg.probe(out, count_frames=True).video_frames == FRAMES
    assert np.count_nonzero(np.abs(luma(out, 15).astype(int) -
                                   luma(media.plate, 15).astype(int)) > 30) > 1000
    assert [beat["layers"][0]["fonts"] for beat in report["beats"]] == [
        ["Avenir Next.ttc"], ["Georgia.ttf"], ["Avenir Next.ttc"],
    ]


@pytest.mark.parametrize(("style_key", "beat"), [
    ("box_font", text_box()), ("word_font", behind_word()), ("reveal_font", reveal()),
])
@pytest.mark.parametrize("with_plate", [False, True])
@needs_libass
def test_check_refuses_missing_used_font(
    media: Media, tmp_path: Path, style_key: str, beat: dict, with_plate: bool,
) -> None:
    plan = write_plan(tmp_path, [beat])
    document = json.loads(plan.read_text())
    document["style"][style_key] = "No Such Font Family 123"
    plan.write_text(json.dumps(document))
    with pytest.raises(ValidationError) as error:
        render.check_treatments(plan, plate=media.plate if with_plate else None)
    assert error.value.parameter == f"style.{style_key}"
    assert (f"install No Such Font Family 123 or set style.{style_key} to an installed font"
            in str(error.value))
    assert set(tmp_path.iterdir()) == {plan}


@needs_libass
def test_check_only_verifies_used_fonts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = write_plan(tmp_path, [text_box(), text_box(id="second", start_s=2, end_s=3)])
    document = json.loads(plan.read_text())
    document["style"].update(word_font="No Such Font Family 123", reveal_font="Missing")
    plan.write_text(json.dumps(document))
    selected = []
    original = render.verify_font

    def verify(font: str, style_key: str, fps: Fraction) -> str:
        selected.append((font, style_key, fps))
        return original(font, style_key, fps)

    monkeypatch.setattr(render, "verify_font", verify)
    assert render.check_treatments(plan)["valid"]
    assert selected == [("Helvetica", "box_font", FPS)]
    assert set(tmp_path.iterdir()) == {plan}


@needs_libass
def test_check_plate_bounds_without_layer_movies(
    media: Media, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = write_plan(tmp_path, [text_box(end_s=5)])
    monkeypatch.setattr(render, "render_layers",
                        lambda *a, **k: pytest.fail("check must not encode layer movies"))
    assert render.check_treatments(plan)["valid"]
    with pytest.raises(ValidationError, match="past total_frames"):
        render.check_treatments(plan, plate=media.plate)
    assert set(tmp_path.iterdir()) == {plan}


@pytest.mark.parametrize("json_output", [False, True])
@needs_libass
def test_cli_render_front_only_custom_receipt(
    media: Media, tmp_path: Path, capsys: pytest.CaptureFixture, json_output: bool,
) -> None:
    plan = write_plan(tmp_path, [text_box()])
    out, receipt = tmp_path / "new" / "front.mp4", tmp_path / "receipt.json"
    assert main(["treatments", "render", str(media.plate), str(plan), "--out", str(out),
                 "--caption-top", "1400", "--receipt", str(receipt),
                 *(["--json"] if json_output else [])]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    report = json.loads(receipt.read_text())
    assert report["matte_sha256"] is None and report["grounded"] is False
    if json_output:
        assert json.loads(captured.out) == report
    else:
        assert f"Wrote {out}" in captured.out and f"Wrote {receipt}" in captured.out
    assert set(out.parent.iterdir()) == {out}


@pytest.mark.parametrize("target", ["plan", "plate", "words", "out", "existing"])
@needs_libass
def test_receipt_path_safety(
    media: Media, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str,
) -> None:
    plan = write_plan(tmp_path, [text_box()])
    words = write_words(tmp_path, [("One", 0), ("idea", 0.1)])
    out = tmp_path / "out.mp4"
    existing = tmp_path / "existing.json"
    existing.write_text('{"user": "data"}')
    destinations = {"plan": plan, "plate": media.plate, "words": words,
                    "out": out, "existing": existing}
    before = {path: path.read_bytes() for path in (plan, words, media.plate, existing)}
    monkeypatch.setattr(render, "render_layers", lambda *a, **k: pytest.fail("unsafe render"))
    with pytest.raises(OutputPathError):
        render.render_treatments(media.plate, plan, out, matte_dir=None, words=words,
                                 receipt=destinations[target])
    assert not out.exists()
    assert all(path.read_bytes() == data for path, data in before.items())


@needs_libass
def test_cli_output_error_exit_three(media: Media, tmp_path: Path, capsys) -> None:
    plan = write_plan(tmp_path, [text_box()])
    out = tmp_path / "existing.mp4"
    out.write_bytes(b"keep this")
    assert main(["treatments", "render", str(media.plate), str(plan), "--out", str(out),
                 "--json"]) == 3
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "unsafe_path"
    assert out.read_bytes() == b"keep this"
