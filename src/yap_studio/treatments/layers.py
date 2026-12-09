"""Measured libass hook text rendered as cropped, transparent QuickTime layers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from yap_studio import ffmpeg
from yap_studio.errors import InputError, ProcessingError, ValidationError
from yap_studio.treatments.model import (
    BehindWordsBeat,
    LayerWindow,
    Plan,
    TextBoxBeat,
)


@lru_cache(maxsize=1)
def _has_libass() -> bool:
    return ffmpeg.has_filters(["ass"])["ass"]


def require_libass() -> None:
    """Refuse text rendering when ffmpeg lacks the libass ass filter."""
    if not _has_libass():
        raise InputError(
            "ffmpeg",
            "hook treatments need an ffmpeg built with libass (the ass filter); install "
            "one, for example homebrew-ffmpeg/ffmpeg/ffmpeg, then run the command again",
        )


@dataclass(frozen=True)
class TextLayer:
    """One static alpha movie and its plate-space placement and measured bounds."""

    key: str
    beat_id: str
    path: Path
    x: int
    y: int
    width: int
    height: int
    frames: int
    size_px: int
    box: tuple[int, int, int, int]
    painted: tuple[int, int, int, int]
    fonts: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible fields, including the selected font basenames."""
        return {**asdict(self), "path": str(self.path),
                "box": list(self.box), "painted": list(self.painted), "fonts": list(self.fonts)}


def _even(value: float) -> int:
    return 2 * ceil(value / 2)


def _color(value: str) -> str:
    return f"&H00{value[5:7]}{value[3:5]}{value[1:3]}&"


def _paint(channel: int, value: str, opacity: float = 1) -> str:
    return rf"\{channel}c{_color(value)}\{channel}a&H{round(255*(1-opacity)):02X}&"


def _escape(text: str) -> str:
    # A word joiner stops literal backslashes becoming ASS escapes such as \N.
    return text.replace("\\", "\\\u2060").replace("{", r"\{").replace("}", r"\}")


def _event(text: str, x: float, y: float, tags: str = "", layer: int = 1) -> tuple[int, str]:
    return layer, rf"{{\an5\pos({x:.3f},{y:.3f}){tags}}}" + text


def _script(width: int, height: int, font: str, size: int,
            events: Sequence[tuple[int, str]], duration: Fraction) -> str:
    centiseconds = ceil(duration * 100) + 1
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    seconds, cs = divmod(remainder, 100)
    end = f"{hours}:{minutes:02}:{seconds:02}.{cs:02}"
    return (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 2\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {width}\nPlayResY: {height}\nYCbCr Matrix: None\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,"
        "0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n"
        + "".join(f"Dialogue: {layer},0:00:00.00,{end},Default,,0,0,0,,{text}\n"
                  for layer, text in events)
    )


class _Renderer:
    def __init__(self, font: str, style_key: str, scratch: Path, fps: Fraction) -> None:
        if any(ch in font for ch in ",\r\n\x00"):
            raise ValidationError(f"style.{style_key}", "expected a single ASS font family")
        self.font = font
        self.style_key = style_key
        self.scratch = scratch
        self.fps = fps
        self.fonts: list[str] = []

    def render(self, width: int, height: int, size: int,
               events: Sequence[tuple[int, str]], *, frames: int = 1,
               path: Path | None = None) -> np.ndarray | None:
        ass = self.scratch / "text.ass"
        duration = Fraction(frames, 1) / self.fps
        ass.write_text(_script(width, height, self.font, size, events, duration), encoding="utf-8")
        # Escape both filter-option and filtergraph parsing, without shell quoting.
        def filter_path(source: Path) -> str:
            filename = str(source.absolute())
            filename = "".join("\\" + ch if ch in "\\':" else ch for ch in filename)
            return "".join("\\" + ch if ch in "\\'[],;" else ch for ch in filename)

        # Use the movie's true coverage for measurements, including faint shadow pixels.
        mask = self.scratch / "mask.ass"
        mask_events = [(layer, re.sub(
            r"\\([134])c&H[0-9A-Fa-f]+&", lambda m: rf"\{m[1]}c&H00FFFFFF&", text,
        )) for layer, text in events]
        mask.write_text(_script(width, height, self.font, size, mask_events, duration),
                        encoding="utf-8")
        unpremultiply = ""
        if path is not None:
            straight = ":".join(
                f"{channel}='if(gt(alpha(X,Y),0),255*{channel}(X,Y)/alpha(X,Y)+0.5,0)'"
                for channel in "rgb"
            )
            unpremultiply = f",geq={straight}:a='alpha(X,Y)'"
        # libavfilter squares translucent ASS alpha; white-on-black gives true coverage.
        filters = ["-filter_complex",
                   "[0:v]split[rgb][mask];"
                   f"[rgb]ass=filename={filter_path(ass)}:alpha=1[color];"
                   f"[mask]ass=filename={filter_path(mask)}:alpha=1,extractplanes=r[alpha];"
                   f"[color][alpha]alphamerge{unpremultiply}[out]", "-map", "[out]"]
        command = [
            "ffmpeg", "-y", "-loglevel", "verbose", "-f", "lavfi", "-i",
            f"color=c=black@0.0:s={width}x{height}:r={self.fps},format=rgba",
            *filters, "-an", "-frames:v", str(frames),
        ]
        command += (["-c:v", "qtrle", "-pix_fmt", "argb", str(path)] if path else
                    ["-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
        result = ffmpeg.run(command, timeout_s=120, binary=True)
        log = result.stderr.decode("utf-8", errors="replace")
        selected = re.findall(
            r"fontselect:\s*\((.+),\s*-?\d+,\s*-?\d+\)\s*->\s*(.*),\s*-?\d+,\s*(.+)",
            log,
        )
        def normalize(value: str) -> str:
            return re.sub(r"[\s_-]", "", value).lower()

        if not selected or len(selected) != log.count("fontselect:") or any(
            not normalize(postscript.strip()).startswith(normalize(self.font))
            or not normalize(postscript.strip()).startswith(normalize(requested))
            for requested, _, postscript in selected
        ):
            raise ValidationError(
                f"style.{self.style_key}",
                f"install {self.font} or set style.{self.style_key} to an installed font",
            )
        for _, filename, _ in selected:
            basename = Path(filename.strip()).name
            if basename not in self.fonts:
                self.fonts.append(basename)
        if path is not None:
            return None
        if len(result.stdout) != width * height * 4:
            raise ProcessingError("render treatment text", -1, "incomplete RGBA measurement")
        return np.frombuffer(result.stdout, dtype=np.uint8).reshape(height, width, 4)

    def measure(self, lines: tuple[str, ...], size: int, italic: bool,
                location: str, beat_id: str, *, shadow: bool = False,
                scale: float = 1) -> tuple[int, int, int, int]:
        width, height = _even(max(2048, size * 8)), _even(max(1024, len(lines) * size * 2))
        while True:
            events = _text_events(lines, size, width / 2, height / 2, italic=italic,
                                  shadow=shadow, scale=scale)
            rgba = self.render(width, height, size, events)
            assert rgba is not None
            ys, xs = np.nonzero(rgba[:, :, 3])
            if not len(xs):
                raise ValidationError(location, f"beat {beat_id!r}: text has no visible ink")
            left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(
                ys.max()) + 1
            if left > size and right < width - size:
                return left - width // 2, top - height // 2, right - left, bottom - top
            width *= 2


def verify_font(font: str, style_key: str, fps: Fraction) -> str:
    """Select an installed font through libass, refusing substitution as rendering does."""
    require_libass()
    if not isinstance(fps, Fraction) or fps <= 0:
        raise ValidationError("fps", "expected a positive Fraction")
    with TemporaryDirectory(prefix=".font-") as scratch:
        renderer = _Renderer(font, style_key, Path(scratch), fps)
        renderer.render(64, 64, 16, _text_events(("Ag",), 16, 32, 32))
        return renderer.fonts[0]


def _text_events(lines: tuple[str, ...], size: int, x: float, y: float, *,
                 italic: bool = False, color: str = "#FFFFFF", scale: float = 1,
                 shadow: bool = False, outline: bool = False) -> list[tuple[int, str]]:
    events = []
    for k, line in enumerate(lines):
        cy = y + (k - (len(lines) - 1) / 2) * 1.05 * size
        text = _escape(line)
        italic_tag = rf"\i{int(italic)}"
        if shadow:
            events.append(_event(text, x + 3 * scale, cy + 4 * scale,
                                 italic_tag + _paint(1, "#000000", .45) +
                                 rf"\blur{5 * scale:.3f}", layer=0))
        tags = italic_tag + _paint(1, color)
        if outline:
            tags += rf"\bord{4 * scale:.3f}" + _paint(3, "#000000", .85)
        events.append(_event(text, x, cy, tags))
    return events


def _rounded_box(x: float, y: float, w: int, h: int, radius: float,
                 color: str, opacity: float) -> tuple[int, str]:
    r = min(radius, w / 2, h / 2)
    c = .55228475 * r
    drawing = (
        f"m {r:.3f} 0 l {w-r:.3f} 0 "
        f"b {w-r+c:.3f} 0 {w:.3f} {r-c:.3f} {w:.3f} {r:.3f} "
        f"l {w:.3f} {h-r:.3f} "
        f"b {w:.3f} {h-r+c:.3f} {w-r+c:.3f} {h:.3f} {w-r:.3f} {h:.3f} "
        f"l {r:.3f} {h:.3f} "
        f"b {r-c:.3f} {h:.3f} 0 {h-r+c:.3f} 0 {h-r:.3f} l 0 {r:.3f} "
        f"b 0 {r-c:.3f} {r-c:.3f} 0 {r:.3f} 0"
    )
    return 0, (rf"{{\an7\pos({x:.3f},{y:.3f})\p1\bord0\shad0"
               rf"\clip({x:.3f},{y:.3f},{x+w:.3f},{y+h:.3f})"
               + _paint(1, color, opacity) + "}" + drawing + r"{\p0}")


def _fit(renderer: _Renderer, lines: tuple[str, ...], maximum: int, minimum: int,
         limit: float, italic: bool, location: str, beat_id: str, scale: float
         ) -> tuple[int, tuple[int, int, int, int]]:
    def measure(size: int) -> tuple[tuple[int, int, int, int], int]:
        ink = renderer.measure(lines, size, italic, location, beat_id)
        painted = renderer.measure(lines, size, italic, location, beat_id, shadow=True, scale=scale)
        # Ink stays centred, so reserve the larger shadow overhang on both sides.
        overhang = max(ink[0] - painted[0], painted[0] + painted[2] - ink[0] - ink[2])
        return ink, ink[2] + 2 * overhang

    reference, extent = measure(maximum)
    size = max(minimum, min(maximum, floor(maximum * limit / extent)))
    bounds, extent = (reference, extent) if size == maximum else measure(size)
    while extent > limit:
        if size <= minimum:
            raise ValidationError(location, f"beat {beat_id!r}: shorten the line")
        size -= 1
        bounds, extent = measure(size)
    # Raster rounding can make the linear estimate one pixel too conservative.
    while size < maximum:
        larger, extent = measure(size + 1)
        if extent > limit:
            break
        size, bounds = size + 1, larger
    return size, bounds


def _check_box(box: tuple[int, int, int, int], scale: float,
               caption_top: float, location: str, beat_id: str) -> None:
    x, y, w, h = box
    fix = None
    if x < 65 * scale or x + w > 1015 * scale:
        fix = "shorten the line"
    elif y < 269 * scale:
        fix = "move y down"
    elif y + h > caption_top:
        fix = "move y up or shorten"
    if fix:
        raise ValidationError(location, f"beat {beat_id!r}: {fix}")


def render_layers(plan: Plan, windows: Sequence[LayerWindow], *, width: int,
                  height: int, fps: Fraction, out_dir: Path,
                  caption_top: int | None = None) -> tuple[TextLayer, ...]:
    """Fit, validate, and render one qtrle alpha movie per distinct window key.

    Geometry is checked for every requested layer before encoding any movies.
    Plan coordinates and caption_top are expressed on the 1080x1920 canvas.
    """
    if not isinstance(plan, Plan):
        raise ValidationError("plan", "expected a Plan")
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
            or width * 16 != height * 9):
        raise ValidationError("width/height", "expected a vertical 9:16 plate")
    if not isinstance(fps, Fraction) or fps <= 0:
        raise ValidationError("fps", "expected a positive Fraction")
    if caption_top is not None and (type(caption_top) is not int or not 0 < caption_top <= 1920):
        raise ValidationError("caption_top", "expected an integer in 1..1920")
    scale = width / 1080
    caption = (1480 if caption_top is None else caption_top) * scale
    sources = {}
    for index, beat in enumerate(plan.beats):
        if isinstance(beat, TextBoxBeat):
            keys = [f"{beat.id}/line{k}" for k in range(len(beat.lines))]
        elif isinstance(beat, BehindWordsBeat):
            keys = [f"{beat.id}/word{k}" for k in range(len(beat.words))]
        else:
            keys = [f"{beat.id}/text"]
        for k, key in enumerate(keys):
            sources[key] = (index, beat, k)
    lengths: dict[str, int] = {}
    filenames: set[str] = set()
    for index, window in enumerate(windows):
        if not isinstance(window, LayerWindow):
            raise ValidationError(f"windows[{index}]", "expected a LayerWindow")
        if window.layer_key not in sources or sources[window.layer_key][1].id != window.beat_id:
            raise ValidationError(f"windows[{index}]", "layer key does not belong to the beat")
        if window.layer_key not in lengths:
            filename = window.layer_key.replace("/", "__") + ".mov"
            if "\x00" in filename or "\\" in filename or filename in filenames:
                raise ValidationError(f"windows[{index}]", "layer filename is unsafe or duplicated")
            filenames.add(filename)
        lengths[window.layer_key] = max(
            lengths.get(window.layer_key, 0), window.end_frame - window.start_frame)
    if not lengths:
        return ()
    require_libass()
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared = []
    with TemporaryDirectory(prefix=".layers-", dir=out_dir) as scratch:
        for key, frames in lengths.items():
            index, beat, k = sources[key]
            location = f"beats[{index}]"
            italic = False
            if isinstance(beat, TextBoxBeat):
                lines, style_key = (beat.lines[k],), "box_font"
            elif isinstance(beat, BehindWordsBeat):
                word = beat.words[k]
                lines, style_key, italic = (word.text,), "word_font", word.italic
            else:
                lines, style_key = beat.lines, "reveal_font"
            if any(any(ord(ch) < 32 for ch in line) for line in lines):
                raise ValidationError(location, f"beat {beat.id!r}: remove control characters")
            renderer = _Renderer(getattr(plan.style, style_key), style_key, Path(scratch), fps)
            if isinstance(beat, TextBoxBeat):
                size = max(1, round(beat.size_px * scale))
                bounds = renderer.measure(lines, size, False, location, beat.id)
                if bounds[2] > 950 * scale:
                    raise ValidationError(location, f"beat {beat.id!r}: shorten the line")
                bw = ceil(bounds[2] + 2 * .42 * size)
                bh = ceil(round(1.18 * size) + 2 * .22 * size)
                box = (round((width - bw) / 2), round(beat.y * scale + k * (
                    bh + .12 * size)), bw, bh)
            else:
                maximum, minimum = (360, 160) if isinstance(beat, BehindWordsBeat) else (200, 110)
                size, bounds = _fit(renderer, lines, floor(maximum * scale), ceil(minimum * scale),
                                    950 * scale, italic, location, beat.id, scale)
                bw, bh = bounds[2:]
                box = (round((width - bw) / 2), round(beat.y * scale - bh / 2), bw, bh)
            color = plan.style.text_color
            outline = isinstance(beat, TextBoxBeat) and beat.look == "outline"
            boxed = isinstance(beat, TextBoxBeat) and not outline
            if outline:
                bx, by, bw, bh = box
                # Outline has no rectangle: retain the ink bounds at the padded line's centre.
                box = (round(bx + (bw - bounds[2]) / 2), round(by + (bh - bounds[3]) / 2),
                       bounds[2], bounds[3])
            bx, by, bw, bh = box
            if isinstance(beat, BehindWordsBeat) and beat.words[k].accent:
                color = plan.style.accent_color
            padding = max(2, _even(16 * scale))
            while True:
                x, y = 2 * floor((bx - padding) / 2), 2 * floor((by - padding) / 2)
                cw, ch = _even(bx + bw + padding - x), _even(by + bh + padding - y)
                cx = bx - x + bw / 2 - (bounds[0] + bounds[2] / 2)
                cy = by - y + bh / 2 - (bounds[1] + bounds[3] / 2)
                events = []
                if boxed:
                    box_color, color, opacity = {
                        "white_box": ("#FFFFFF", plan.style.ink_color, 1),
                        "black_box": ("#000000", "#FFFFFF", .82),
                        "accent_box": (plan.style.accent_color, "#FFFFFF", 1),
                    }[beat.look]
                    events.append(_rounded_box(bx - x, by - y, bw, bh, .28 * size,
                                               box_color, opacity))
                events.extend(_text_events(lines, size, cx, cy, italic=italic, color=color,
                                           scale=scale, shadow=not boxed, outline=outline))
                rgba = renderer.render(cw, ch, size, events)
                assert rgba is not None
                ys, xs = np.nonzero(rgba[:, :, 3])
                if not len(xs):
                    raise ValidationError(location, f"beat {beat.id!r}: text has no visible ink")
                left, top = int(xs.min()), int(ys.min())
                right, bottom = int(xs.max()) + 1, int(ys.max()) + 1
                if left > 0 and top > 0 and right < cw and bottom < ch:
                    break
                padding *= 2
            painted = (x + left, y + top, right - left, bottom - top)
            _check_box(painted, scale, caption, location, beat.id)
            layer = TextLayer(key, beat.id, out_dir / f"{key.replace('/', '__')}.mov",
                              x, y, cw, ch, frames, size, box, painted, tuple(renderer.fonts))
            prepared.append((layer, renderer, events))
        layers = []
        for layer, renderer, events in prepared:
            renderer.render(layer.width, layer.height, layer.size_px, events,
                            frames=layer.frames, path=layer.path)
            layers.append(replace(layer, fonts=tuple(renderer.fonts)))
    return tuple(layers)
