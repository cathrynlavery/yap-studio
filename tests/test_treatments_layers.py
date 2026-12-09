"""Real libass alpha layers checked through decoded RGBA pixels and metadata."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from yap_studio import ffmpeg
from yap_studio.errors import InputError, ProcessingError, ValidationError, YapError
from yap_studio.treatments import layers
from yap_studio.treatments.layers import TextLayer, render_layers
from yap_studio.treatments.model import (
    BehindWord,
    BehindWordsBeat,
    CutoutRevealBeat,
    LayerWindow,
    Plan,
    Style,
    TextBoxBeat,
    frame_windows,
)

FPS = Fraction(30000, 1001)
STYLE = Style(box_font="Helvetica", word_font="Georgia", reveal_font="Helvetica")


try:
    _libass_available = ffmpeg.has_filters(["ass"])["ass"]
except (YapError, OSError):
    _libass_available = False
needs_libass = pytest.mark.skipif(
    not _libass_available, reason="ffmpeg lacks libass (ass filter)",
)


def render(plan: Plan, out_dir: Path, **kwargs: object) -> tuple[TextLayer, ...]:
    return render_layers(plan, frame_windows(plan, FPS, 300), width=1080, height=1920,
                         fps=FPS, out_dir=out_dir, **kwargs)


def decode(layer: TextLayer) -> np.ndarray:
    raw = ffmpeg.run(
        ["ffmpeg", "-v", "error", "-i", str(layer.path), "-map", "0:v:0",
         "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"],
        timeout_s=30, binary=True,
    ).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, layer.height, layer.width, 4)
    ys, xs = np.nonzero(frames[0, :, :, 3])
    assert layer.painted == (layer.x + int(xs.min()), layer.y + int(ys.min()),
                             int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1)
    px, py, pw, ph = layer.painted
    bx, by, bw, bh = layer.box
    assert layer.x < px <= bx and bx + bw <= px + pw < layer.x + layer.width
    assert layer.y < py <= by and by + bh <= py + ph < layer.y + layer.height
    return frames


def box_pixels(layer: TextLayer, frame: np.ndarray) -> np.ndarray:
    x, y, w, h = layer.box
    return frame[y-layer.y:y-layer.y+h, x-layer.x:x-layer.x+w]


@needs_libass
def test_white_box_pixels_and_movie_contract(tmp_path: Path) -> None:
    beat = TextBoxBeat("hook", 0, 1, ("H H",))
    plan = Plan((beat,), STYLE)
    (layer,) = render(plan, tmp_path)
    frames = decode(layer)
    info = ffmpeg.probe(layer.path, count_frames=True)
    assert info.video_codec == "qtrle" and info.pix_fmt == "argb"
    assert (info.width, info.height) == (layer.width, layer.height)
    assert info.video_frames == len(frames) == layer.frames == 30
    assert info.fps == FPS
    assert all(value % 2 == 0 for value in (layer.x, layer.y, layer.width, layer.height))
    assert layer.key == "hook/line0" and layer.beat_id == "hook"
    assert layer.path.name == "hook__line0.mov"
    assert layer.fonts and all(Path(font).name == font for font in layer.fonts)
    assert layer.size_px == 58
    assert layer.box[2] < layer.width and layer.box[3] < layer.height
    np.testing.assert_array_equal(frames[0], frames[-1])
    pixels = box_pixels(layer, frames[0])
    assert all(pixels[y, x, 3] == 0 for y in (0, pixels.shape[0]-1)
               for x in (0, pixels.shape[1]-1))
    np.testing.assert_array_equal(pixels[pixels.shape[0]//2, pixels.shape[1]//2],
                                  [255, 255, 255, 255])
    assert np.any(np.all(pixels[:, :, :3] < 30, axis=2) & (pixels[:, :, 3] == 255))
    outside = frames[0, :, :, 3].copy()
    x, y, w, h = layer.box
    outside[y-layer.y:y-layer.y+h, x-layer.x:x-layer.x+w] = 0
    assert not np.any(outside)
    record = layer.to_dict()
    assert json.loads(json.dumps(record)) == record
    assert record["path"] == str(layer.path)
    assert record["box"] == list(layer.box) and record["fonts"] == list(layer.fonts)
    assert record["painted"] == list(layer.painted)


@pytest.mark.parametrize(("look", "rgb", "alpha"), [
    ("black_box", (0, 0, 0), 209),
    ("accent_box", (247, 89, 31), 255),
])
@needs_libass
def test_box_palette_and_opacity(tmp_path: Path, look: str,
                                 rgb: tuple[int, ...], alpha: int) -> None:
    (layer,) = render(Plan((TextBoxBeat("hook", 0, 1, ("HI",), look=look),), STYLE), tmp_path)
    pixels = box_pixels(layer, decode(layer)[0])
    np.testing.assert_array_equal(pixels[3, pixels.shape[1]//2], (*rgb, alpha))
    assert np.any(np.all(pixels[:, :, :3] == 255, axis=2) & (pixels[:, :, 3] == 255))


@needs_libass
def test_outline_has_no_rectangle(tmp_path: Path) -> None:
    (layer,) = render(Plan((TextBoxBeat("hook", 0, 1, ("I     I",), look="outline"),), STYLE),
                      tmp_path)
    pixels = box_pixels(layer, decode(layer)[0])
    assert np.all(pixels[:, pixels.shape[1] // 2, 3] == 0)
    assert np.any(pixels[:, :, 3] == 255)
    assert np.any((pixels[:, :, 3] > 0) & (pixels[:, :, 3] < 255))
    assert np.any(np.all(pixels[:, :, :3] == 0, axis=2) & (pixels[:, :, 3] > 100))


@needs_libass
def test_staggered_boxes_and_first_seen_order(tmp_path: Path) -> None:
    beat = TextBoxBeat("stack", 0, 2, ("One", "Second", "Three"),
                       line_starts_s=(0, .5, 1))
    plan = Plan((beat,), STYLE)
    windows = frame_windows(plan, FPS, 300)
    result = render_layers(plan, (windows[2], windows[0], windows[1]), width=1080,
                           height=1920, fps=FPS, out_dir=tmp_path)
    assert [layer.key for layer in result] == ["stack/line2", "stack/line0", "stack/line1"]
    ordered = sorted(result, key=lambda layer: layer.key)
    bh = int(np.ceil(round(1.18 * 58) + 2 * .22 * 58))
    assert all(layer.box[3] == bh for layer in ordered)
    assert [layer.box[1] for layer in ordered] == [round(300 + k * (bh + .12 * 58))
                                                 for k in range(3)]
    assert [layer.frames for layer in ordered] == [60, 45, 30]


@needs_libass
def test_behind_words_fit_color_italic_and_centre(tmp_path: Path) -> None:
    beat = BehindWordsBeat("words", 1, (BehindWord("GO", 0),
                                      BehindWord("EVERYONE", .5, accent=True, italic=True)))
    short, long = render(Plan((beat,), STYLE), tmp_path)
    assert 160 <= long.size_px < short.size_px == 360
    for layer in (short, long):
        x, y, w, h = layer.box
        assert w <= 950 and abs(x + w / 2 - 540) <= .5
        assert abs(y + h / 2 - beat.y) <= .5
        pixels = decode(layer)[0]
        assert np.any(pixels[:, :, 3] == 255)
        assert np.any((pixels[:, :, 3] > 0) & (pixels[:, :, 3] < 255))
    pixels = decode(long)[0]
    assert np.any(np.all(pixels[:, :, :3] == (247, 89, 31), axis=2)
                  & (pixels[:, :, 3] == 255))
    assert any("Italic" in font for font in long.fonts)
    # Prove that the next whole pixel no longer fits, using the same real renderer.
    renderer = layers._Renderer("Georgia", "word_font", tmp_path, FPS)
    ink = renderer.measure(("EVERYONE",), long.size_px + 1, True, "beats[0]", "words")
    painted = renderer.measure(("EVERYONE",), long.size_px + 1, True, "beats[0]", "words",
                               shadow=True)
    left = round((1080 - ink[2]) / 2) + painted[0] - ink[0]
    assert left < 65 or left + painted[2] > 1015


@needs_libass
def test_behind_word_too_wide_at_minimum(tmp_path: Path) -> None:
    beat = BehindWordsBeat("wide", 1, (BehindWord("W" * 14, 0),))
    with pytest.raises(ValidationError, match=r"beats\[0\].*wide.*shorten the line"):
        render(Plan((beat,), STYLE), tmp_path)
    assert not list(tmp_path.glob("*.mov"))


@needs_libass
def test_shadow_prevents_word_fitting_at_minimum(tmp_path: Path) -> None:
    renderer = layers._Renderer("Georgia", "word_font", tmp_path, FPS)
    assert renderer.measure(("EVERYTHING",), 160, True, "beats[0]", "wide")[2] <= 950
    beat = BehindWordsBeat("wide", 1, (BehindWord("EVERYTHING", 0, italic=True),))
    with pytest.raises(ValidationError, match=r"beats\[0\].*wide.*shorten the line"):
        render(Plan((beat,), STYLE), tmp_path)
    assert not list(tmp_path.glob("*.mov"))


@needs_libass
def test_soft_shadow_stays_black(tmp_path: Path) -> None:
    beat = BehindWordsBeat("shadow", 1, (BehindWord("GO", 0),))
    (layer,) = render(Plan((beat,), replace(STYLE, text_color="#000000")), tmp_path)
    pixels = decode(layer)[0]
    assert np.all(pixels[:, :, :3] == 0)
    alpha = pixels[:, :, 3].copy()
    x, y, w, h = layer.box
    alpha[y-layer.y:y-layer.y+h, x-layer.x:x-layer.x+w] = 0
    assert np.any((alpha > 0) & (alpha < 115))


@needs_libass
def test_cutout_fits_and_reuses_longest_window(tmp_path: Path) -> None:
    beat = CutoutRevealBeat("reveal", 0, 4, ("LONGER HEADLINE", "SECOND LINE"), reveal_s=1)
    plan = Plan((beat,), STYLE)
    windows = frame_windows(plan, FPS, 300)
    assert len(windows) == 2 and windows[0].layer_key == windows[1].layer_key
    (layer,) = render(plan, tmp_path)
    assert 110 <= layer.size_px < 200
    assert layer.frames == max(w.end_frame-w.start_frame for w in windows) == 90
    assert len(decode(layer)) == 90
    assert layer.box[2] <= 950
    assert abs(layer.box[1] + layer.box[3] / 2 - beat.y) <= .5
    renderer = layers._Renderer("Helvetica", "reveal_font", tmp_path, FPS)
    for line in beat.lines:
        assert renderer.measure((line,), layer.size_px, False, "beats[0]", beat.id)[2] <= 950


@needs_libass
def test_cutout_refuses_at_minimum(tmp_path: Path) -> None:
    beat = CutoutRevealBeat("wide", 0, 3, ("W" * 40,))
    with pytest.raises(ValidationError, match="wide.*shorten the line"):
        render(Plan((beat,), STYLE), tmp_path)


@pytest.mark.parametrize("style_key", ["box_font", "word_font", "reveal_font"])
@needs_libass
def test_missing_font_refused(tmp_path: Path, style_key: str) -> None:
    beat = {"box_font": TextBoxBeat("font", 0, 1, ("Hello",)),
            "word_font": BehindWordsBeat("font", 1, (BehindWord("Hello", 0),)),
            "reveal_font": CutoutRevealBeat("font", 0, 3, ("Hello",))}[style_key]
    style = replace(STYLE, **{style_key: "No Such Font Family 123"})
    with pytest.raises(ValidationError) as error:
        render(Plan((beat,), style), tmp_path)
    assert error.value.parameter == f"style.{style_key}"
    assert f"install No Such Font Family 123 or set style.{style_key}" in str(error.value)


@pytest.mark.parametrize(("beat", "fix"), [
    (TextBoxBeat("low", 0, 1, ("Hello",), y=1450), "move y up or shorten"),
    (TextBoxBeat("high", 0, 1, ("Hello",), y=268), "move y down"),
    (TextBoxBeat("wide", 0, 1, ("W" * 40,)), "shorten the line"),
    (TextBoxBeat("padded", 0, 1, ("W" * 20,)), "shorten the line"),
    (BehindWordsBeat("high-word", 1, (BehindWord("GO", 0),), y=280), "move y down"),
    (CutoutRevealBeat("low-reveal", 0, 3, ("HELLO",), y=1479), "move y up or shorten"),
])
@needs_libass
def test_geometry_refusals(tmp_path: Path, beat: object, fix: str) -> None:
    with pytest.raises(ValidationError) as error:
        render(Plan((beat,), STYLE), tmp_path)
    assert error.value.parameter == "beats[0]"
    assert beat.id in str(error.value) and fix in str(error.value)
    assert not list(tmp_path.glob("*.mov"))


@needs_libass
def test_validate_all_geometry_before_encoding(tmp_path: Path) -> None:
    plan = Plan((TextBoxBeat("good", 0, 1, ("Good",)),
                 TextBoxBeat("bad", 1, 2, ("Bad",), y=1480)), STYLE)
    with pytest.raises(ValidationError, match=r"beats\[1\].*bad.*move y up"):
        render(plan, tmp_path)
    assert not list(tmp_path.glob("*.mov"))


@needs_libass
def test_caption_override_and_scaling(tmp_path: Path) -> None:
    plan = Plan((TextBoxBeat("scale", 0, 1, ("Scale me",), y=1400),), STYLE)
    with pytest.raises(ValidationError, match="move y up"):
        render(plan, tmp_path, caption_top=1450)
    (full,) = render(plan, tmp_path / "full", caption_top=1600)
    (small,) = render_layers(plan, frame_windows(plan, FPS, 300), width=720, height=1280,
                             fps=FPS, out_dir=tmp_path / "small", caption_top=1600)
    assert small.size_px == round(full.size_px * 2 / 3) == 39
    assert small.box[1] == round(1400 * 2 / 3)
    assert small.box[2] == pytest.approx(full.box[2] * 2 / 3, abs=3)
    assert small.box[3] == pytest.approx(full.box[3] * 2 / 3, abs=2)
    assert decode(small).shape[1:3] == (small.height, small.width)
    assert small.box[1] + small.box[3] <= 1600 * 2 / 3


@pytest.mark.parametrize(("width", "height"), [(1920, 1080), (1080, 1080), (0, 0)])
def test_non_vertical_refused(tmp_path: Path, width: int, height: int) -> None:
    with pytest.raises(ValidationError, match="vertical 9:16"):
        render_layers(Plan(), (), width=width, height=height, fps=FPS, out_dir=tmp_path)


@needs_libass
def test_auto_sizes_scale_on_720_plate(tmp_path: Path) -> None:
    plan = Plan((BehindWordsBeat("word", 1, (BehindWord("GO", 0),)),
                 CutoutRevealBeat("reveal", 1, 4, ("HI",))), STYLE)
    word, reveal = render_layers(plan, frame_windows(plan, FPS, 300), width=720, height=1280,
                                 fps=FPS, out_dir=tmp_path)
    assert word.size_px == 240 and reveal.size_px == 133
    for layer, centre in ((word, 560), (reveal, 640)):
        x, y, w, h = layer.box
        assert w <= 950 * 2 / 3
        assert abs(x + w / 2 - 360) <= .5
        assert abs(y + h / 2 - centre * 2 / 3) <= .5
        assert np.any(decode(layer)[0, :, :, 3])


@needs_libass
def test_exact_safe_top_and_caption_bottom(tmp_path: Path) -> None:
    bh = int(np.ceil(round(1.18 * 58) + 2 * .22 * 58))
    plan = Plan((TextBoxBeat("top", 0, 1, ("Top",), y=269),
                 TextBoxBeat("bottom", 1, 2, ("Bottom",), y=1480-bh)), STYLE)
    top, bottom = render(plan, tmp_path)
    assert top.box[1] == 269
    assert bottom.box[1] + bottom.box[3] == 1480


@pytest.mark.parametrize("beat", [
    BehindWordsBeat("word", 1, (BehindWord("GO", 0),)),
    CutoutRevealBeat("reveal", 0, 1, ("GO",), reveal_s=.5),
    TextBoxBeat("outline", 0, 1, ("GO",), look="outline", y=560),
])
@needs_libass
def test_shadow_cannot_cross_caption_top(tmp_path: Path, beat: object) -> None:
    plan = Plan((beat,), STYLE)
    (reference,) = render(plan, tmp_path / "reference")
    decode(reference)
    caption_top = reference.box[1] + reference.box[3]
    shadow_extent = reference.painted[1] + reference.painted[3] - caption_top
    assert shadow_extent > 0
    with pytest.raises(ValidationError, match=r"beats\[0\].*move y up or shorten"):
        render(plan, tmp_path / "rejected", caption_top=caption_top)
    assert not list((tmp_path / "rejected").glob("*.mov"))
    moved = Plan((replace(beat, y=beat.y - shadow_extent),), STYLE)
    (accepted,) = render(moved, tmp_path / "accepted", caption_top=caption_top)
    decode(accepted)
    assert accepted.box[1] + accepted.box[3] == caption_top - shadow_extent
    assert accepted.painted[1] + accepted.painted[3] == caption_top


@needs_libass
def test_shadow_cannot_cross_safe_top(tmp_path: Path) -> None:
    beat = BehindWordsBeat("word", 1, (BehindWord("GO", 0),))
    (reference,) = render(Plan((beat,), STYLE), tmp_path / "reference")
    assert reference.painted[1] < reference.box[1]
    moved = replace(beat, y=beat.y + 269 - reference.box[1])
    with pytest.raises(ValidationError, match="move y down"):
        render(Plan((moved,), STYLE), tmp_path / "rejected")


def test_empty_windows_and_unknown_key(tmp_path: Path) -> None:
    assert render_layers(Plan(), (), width=1080, height=1920, fps=FPS, out_dir=tmp_path) == ()
    with pytest.raises(ValidationError, match="layer key does not belong"):
        render_layers(Plan(), (LayerWindow("missing", "missing/text", 0, 30, "front"),),
                      width=1080, height=1920, fps=FPS, out_dir=tmp_path)


@pytest.mark.parametrize("available", [False, True])
def test_libass_availability_is_cached(monkeypatch: pytest.MonkeyPatch, available: bool) -> None:
    calls = []

    def has_filters(names: list[str]) -> dict[str, bool]:
        calls.append(names)
        return {"ass": available}

    monkeypatch.setattr(ffmpeg, "has_filters", has_filters)
    layers._has_libass.cache_clear()
    try:
        assert layers._has_libass() is available
        assert layers._has_libass() is available
        assert calls == [["ass"]]
    finally:
        layers._has_libass.cache_clear()


@pytest.mark.parametrize("operation", ["require_libass", "verify_font", "render_layers"])
def test_missing_libass_refused_before_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    monkeypatch.setattr(layers, "_has_libass", lambda: False)
    monkeypatch.setattr(ffmpeg, "run", lambda *a, **k: pytest.fail("must not render text"))
    with pytest.raises(InputError) as error:
        if operation == "require_libass":
            layers.require_libass()
        elif operation == "verify_font":
            layers.verify_font("Helvetica", "box_font", FPS)
        else:
            render(Plan((TextBoxBeat("hook", 0, 1, ("Hi",)),), STYLE), tmp_path / "layers")
    assert error.value.path == "ffmpeg"
    assert error.value.reason == (
        "hook treatments need an ffmpeg built with libass (the ass filter); install "
        "one, for example homebrew-ffmpeg/ffmpeg/ffmpeg, then run the command again"
    )
    assert not list(tmp_path.iterdir())


def test_empty_windows_do_not_require_libass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(layers, "_has_libass", lambda: pytest.fail("must not check libass"))
    plan = Plan((TextBoxBeat("hook", 0, 1, ("Hi",)),), STYLE)
    assert render_layers(plan, (), width=1080, height=1920, fps=FPS,
                         out_dir=tmp_path / "layers") == ()
    assert not list(tmp_path.iterdir())


@needs_libass
def test_ass_escapes_user_text_and_filter_path(tmp_path: Path) -> None:
    text = r"{\bord99} A\NB"
    (layer,) = render(Plan((TextBoxBeat("literal", 0, 1, (text,)),), STYLE),
                      tmp_path / "quote'colon:comma,bracket[]")
    assert layer.box[2] > 200
    assert layer.box[3] < 110
    assert np.any(decode(layer)[0, :, :, 3])
    assert layers._escape(text) == "\\{\\\u2060bord99\\} A\\\u2060NB"


@pytest.mark.parametrize("log", [b"", b"fontselect: (Helvetica, 400, 0) -> /font.ttf, 0, Arial"])
@needs_libass
def test_font_selection_log_is_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       log: bytes) -> None:
    original = ffmpeg.run

    def without_selection(*args: object, **kwargs: object) -> object:
        result = original(*args, **kwargs)
        result.stderr = log
        return result

    monkeypatch.setattr(ffmpeg, "run", without_selection)
    with pytest.raises(ValidationError, match=r"style.box_font.*install Helvetica"):
        render(Plan((TextBoxBeat("font", 0, 1, ("Hi",)),), STYLE), tmp_path)


@needs_libass
def test_measurement_requires_complete_raw_frame(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    original = ffmpeg.run

    def truncated(*args: object, **kwargs: object) -> object:
        result = original(*args, **kwargs)
        result.stdout = result.stdout[:-4]
        return result

    monkeypatch.setattr(ffmpeg, "run", truncated)
    with pytest.raises(ProcessingError, match="incomplete RGBA measurement"):
        render(Plan((TextBoxBeat("truncated", 0, 1, ("Hi",)),), STYLE), tmp_path)
