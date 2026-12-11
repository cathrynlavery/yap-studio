"""Validated cover parts, HTML composition, and cached portrait renders."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import unicodedata
from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from weakref import WeakValueDictionary

from yap_studio import ffmpeg
from yap_studio.errors import ValidationError, YapError

_ID = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
_PNG = b"\x89PNG\r\n\x1a\n"
_RENDERS = threading.BoundedSemaphore(2)
_LOCK = threading.Lock()
_KEYS: WeakValueDictionary = WeakValueDictionary()


@dataclass(frozen=True)
class CoverLook:
    id: str
    label: str
    template: Path
    words: str | None


@dataclass(frozen=True)
class CoverWords:
    id: str
    lines: tuple[str, ...]


@dataclass(frozen=True)
class CoverFeed:
    image: Path
    tile: tuple[int, int, int, int]
    width: int
    height: int


@dataclass(frozen=True)
class CoverParts:
    looks: tuple[CoverLook, ...]
    words: tuple[CoverWords, ...]
    feed: tuple[CoverFeed, ...]
    selected: tuple[str, str]

    def choice(self, value: object) -> tuple[CoverLook, str | None, tuple[str, ...]]:
        """Resolve exactly one saved wording or a custom set of lines."""
        if not isinstance(value, dict) or set(value) not in ({"look", "words"}, {"look", "lines"}):
            raise ValidationError("cover_choice", "choose a look and either words or lines")
        look = next((item for item in self.looks if item.id == value["look"]), None)
        if look is None:
            raise ValidationError("look", "unknown cover look")
        if "lines" in value:
            return look, None, validate_lines(value["lines"])
        words = next((item for item in self.words if item.id == value["words"]), None)
        if words is None:
            raise ValidationError("words", "unknown cover words")
        return look, words.id, words.lines


class RenderError(RuntimeError):
    """Report an unavailable or failed cover renderer."""


def valid_id(value: object) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def validate_lines(value: object) -> tuple[str, ...]:
    """Normalize headline lines at the sidecar and HTTP trust boundaries."""
    if not isinstance(value, list) or not 1 <= len(value) <= 4:
        raise ValidationError("lines", "use 1 to 4 lines of up to 80 characters each")
    result = []
    for line in value:
        if (
            not isinstance(line, str)
            or not line.strip()
            or len(line.strip()) > 80
            or any(unicodedata.category(c) in {"Cc", "Cs"} or c in "\u2028\u2029" for c in line)
        ):
            raise ValidationError(
                "lines", "use non-empty lines of up to 80 characters, without controls"
            )
        result.append(line.strip())
    return tuple(result)


class _Template(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__(convert_charrefs=True)
        self.text = text
        self.count = 0
        self.head = None
        self.html = None
        self.body_end = None
        self.feed(text)
        self.close()

    def _offset(self) -> int:
        row, col = self.getpos()
        return sum(len(line) + 1 for line in self.text.split("\n")[: row - 1]) + col

    def handle_starttag(self, tag, attrs) -> None:
        if any(key == "data-cover-words" for key, _ in attrs):
            self.count += 1
        if tag == "head" and self.head is None:
            self.head = self._offset() + len(self.get_starttag_text())
        if tag == "html" and self.html is None:
            self.html = self._offset() + len(self.get_starttag_text())

    def handle_endtag(self, tag) -> None:
        if tag == "body":
            self.body_end = self._offset()


def _template(path: Path, content: bytes | None = None) -> tuple[str, _Template]:
    text = content.decode("utf-8") if content is not None else path.read_text(encoding="utf-8")
    parsed = _Template(text)
    if parsed.count != 1:
        raise ValidationError("template", "expected exactly one data-cover-words element")
    return text, parsed


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) != 24 or header[:8] != _PNG or header[8:16] != b"\0\0\0\rIHDR":
        raise ValueError("expected a PNG with an IHDR header")
    return struct.unpack(">II", header[16:24])


def _image_size(path: Path) -> tuple[int, int]:
    if path.suffix.lower() == ".png":
        return png_size(path)
    info = ffmpeg.probe(path, count_frames=False)
    if not info.width or not info.height:
        raise ValueError("cannot read feed image dimensions")
    return info.width, info.height


def _file(directory: Path, value: object, suffixes: set[str]) -> Path:
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError("expected a file path")
    target = (directory / value).resolve()
    if target.suffix.lower() not in suffixes or not target.is_file():
        raise ValueError("expected an existing regular " + "/".join(sorted(suffixes)) + " file")
    return target


def _entries(value: object, maximum: int, name: str) -> list[dict]:
    if not isinstance(value, list) or not 1 <= len(value) <= maximum:
        raise ValueError(f"{name} must have 1 to {maximum} entries")
    ids = set()
    for item in value:
        if not isinstance(item, dict) or not valid_id(item.get("id")) or item["id"] in ids:
            raise ValueError(f"{name} needs unique ids of 1 to 64 letters, digits, ., _ or -")
        ids.add(item["id"])
    return value


def load_parts(cover_path: str | Path) -> CoverParts | None:
    """Read an optional sidecar, raising ValidationError for every invalid sidecar."""
    sidecar = Path(cover_path).with_suffix(".parts.json")
    try:
        raw = sidecar.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise ValidationError("cover.parts", f"cannot read {sidecar.name}") from exc
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("schema") != "yap-studio/cover-parts@1":
            raise ValueError("expected schema yap-studio/cover-parts@1")
        words = tuple(
            CoverWords(item["id"], validate_lines(item.get("lines")))
            for item in _entries(data.get("words"), 80, "words")
        )
        word_ids = {item.id for item in words}
        looks = []
        for item in _entries(data.get("looks"), 40, "looks"):
            label = item.get("label")
            if not isinstance(label, str) or not label.strip() or len(label) > 80:
                raise ValueError("look label must have 1 to 80 characters")
            if "words" in item and (
                not isinstance(item["words"], str) or item["words"] not in word_ids
            ):
                raise ValueError("look words must name a words id")
            template = _file(sidecar.parent, item.get("template"), {".html"})
            _template(template)
            looks.append(CoverLook(item["id"], label, template, item.get("words")))
        feed_data = data.get("feed", [])
        if not isinstance(feed_data, list) or len(feed_data) > 6:
            raise ValueError("feed must have at most 6 entries")
        feed = []
        for item in feed_data:
            if not isinstance(item, dict):
                raise ValueError("expected feed entry")
            image = _file(sidecar.parent, item.get("image"), {".png", ".jpg", ".jpeg"})
            width, height = _image_size(image)
            tile = item.get("tile")
            if (
                not isinstance(tile, list)
                or len(tile) != 4
                or any(type(n) is not int for n in tile)
                or not (0 <= tile[0] < tile[2] <= width and 0 <= tile[1] < tile[3] <= height)
            ):
                raise ValueError("feed tile must be an integer box inside the image")
            feed.append(CoverFeed(image, tuple(tile), width, height))
        selected = data.get(
            "selected", {"look": looks[0].id, "words": looks[0].words or words[0].id}
        )
        parts = CoverParts(tuple(looks), words, tuple(feed), ("", ""))
        look, words_id, _ = parts.choice(selected)
        if words_id is None:
            raise ValueError("selected must name a look and words id")
        return CoverParts(parts.looks, words, parts.feed, (look.id, words_id))
    except (OSError, UnicodeError, ValueError, TypeError, RuntimeError,
            AssertionError, YapError) as exc:
        raise ValidationError("cover.parts", f"invalid {sidecar.name}: {exc}") from exc


def lines_json(lines: tuple[str, ...]) -> str:
    return json.dumps(lines, ensure_ascii=False, separators=(",", ":"))


def compose_html(template: Path, lines: tuple[str, ...], *, content: bytes | None = None) -> str:
    """Insert a local asset base and a text-only headline fitting script."""
    text, parsed = _template(template, content)
    encoded = (
        lines_json(lines).replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    )
    script = r"""<script>
(async () => {
  const headline = document.querySelector('[data-cover-words]');
  const lines = LINES;
  const spans = [];
  headline.replaceChildren();
  lines.forEach((line, index) => {
    if (index) headline.append(document.createElement('br'));
    const span = document.createElement('span');
    span.textContent = line;
    spans.push(span);
    headline.append(span);
  });
  const fit = () => {
    let size = parseFloat(getComputedStyle(headline).fontSize);
    const width = /^\d+$/.test(headline.dataset.fitWidth || '')
      ? Number(headline.dataset.fitWidth) : 960;
    const height = /^\d+$/.test(headline.dataset.fitHeight || '')
      ? Number(headline.dataset.fitHeight) : Infinity;
    while (size > 24) {
      const tooWide = spans.some(span => span.getClientRects().length > 1
        || span.getBoundingClientRect().width > width);
      const tooTall = height !== Infinity && headline.getBoundingClientRect().height > height;
      if (!tooWide && !tooTall) break;
      size = Math.max(24, size * 0.97);
      headline.style.fontSize = `${size}px`;
    }
  };
  fit();
  try {
    await document.fonts.load(getComputedStyle(headline).font, lines.join(' '));
  } catch { /* Keep fitting when the requested font cannot load. */ }
  await document.fonts.ready;
  fit();
})();
</script>""".replace("LINES", encoded)
    end = parsed.body_end if parsed.body_end is not None else len(text)
    text = text[:end] + script + text[end:]
    base = '<base href="' + escape(template.resolve().parent.as_uri() + "/", quote=True) + '">'
    if parsed.head is not None:
        return text[: parsed.head] + base + text[parsed.head :]
    start = parsed.html if parsed.html is not None else 0
    return text[:start] + "<head>" + base + "</head>" + text[start:]


def find_chrome() -> str:
    override = os.environ.get("YAP_STUDIO_CHROME")
    candidates = [
        override,
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        *(shutil.which(name) for name in (
            "google-chrome", "google-chrome-stable", "chromium", "chromium-browser")),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise RenderError("Mix and match needs Chrome or Chromium; set YAP_STUDIO_CHROME")


def cache_key(template: bytes, look_id: str, lines: tuple[str, ...], template_path: Path) -> str:
    return hashlib.sha256(
        str(template_path.resolve()).encode() + b"\0" + template + b"\0"
        + look_id.encode() + b"\0" + lines_json(lines).encode()
    ).hexdigest()


def render_parts(look: CoverLook, lines: tuple[str, ...], root: Path | None = None) -> Path:
    """Share one atomic render per key, with at most two Chrome processes at once."""
    from yap_studio.review.store import data_dir

    try:
        template = look.template.read_bytes()
        key = cache_key(template, look.id, lines, look.template)
        directory = ((root if root is not None else data_dir()) / "cover-parts").resolve()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{key}.png"
        with _LOCK:
            key_lock = _KEYS.setdefault(str(target.resolve()), threading.Lock())
        with key_lock:
            if target.is_file() and png_size(target) == (1080, 1920):
                return target
            with _RENDERS, tempfile.TemporaryDirectory(dir=directory) as temp:
                folder = Path(temp)
                page = folder / "composed.html"
                page.write_text(compose_html(look.template, lines, content=template),
                                encoding="utf-8")
                output = folder / "cover.png"
                result = subprocess.run(
                    [
                        find_chrome(),
                        "--headless=new",
                        "--disable-gpu",
                        "--hide-scrollbars",
                        "--force-device-scale-factor=1",
                        "--window-size=1080,1920",
                        "--virtual-time-budget=5000",
                        f"--user-data-dir={folder / 'profile'}",
                        f"--screenshot={output}",
                        page.as_uri(),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=60,
                )
                if result.returncode:
                    raise RenderError("Mix and match Chrome render failed")
                if png_size(output) != (1080, 1920):
                    raise RenderError("Mix and match render must be a 1080x1920 PNG")
                os.replace(output, target)
        return target
    except (OSError, ValueError, subprocess.SubprocessError, YapError) as exc:
        raise RenderError(f"Mix and match render failed: {exc}") from exc


def save_choice(
    cover: Path, look: CoverLook, words_id: str | None, lines: tuple[str, ...], root: Path
) -> dict:
    """Publish portrait and square picks before recording an approval."""
    rendered = render_parts(look, lines, root)
    directory = cover.resolve().with_suffix(".picks")
    try:
        portrait_bytes = rendered.read_bytes()
        name = look.id + "--" + hashlib.sha256(portrait_bytes).hexdigest()[:16]
        png = directory / f"{name}.png"
        square = directory / f"{name}-square.png"
        need_png = not png.exists()
        need_square = not square.exists()
        if need_png or need_square:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=directory) as temp:
                portrait_tmp = Path(temp) / "portrait.png"
                portrait_tmp.write_bytes(portrait_bytes)
                if need_square:
                    square_tmp = Path(temp) / "square.png"
                    ffmpeg.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-i",
                            str(portrait_tmp),
                            "-vf",
                            "crop=1080:1080:0:420",
                            "-frames:v",
                            "1",
                            str(square_tmp),
                        ],
                        timeout_s=60,
                    )
                    if png_size(square_tmp) != (1080, 1080):
                        raise RenderError("Mix and match square render must be a 1080x1080 PNG")
                if need_png and not png.exists():
                    os.replace(portrait_tmp, png)
                if need_square and not square.exists():
                    os.replace(square_tmp, square)
    except (OSError, ValueError, YapError) as exc:
        raise RenderError(f"Mix and match could not save the approved cover: {exc}") from exc
    return {
        "look": look.id,
        "look_label": look.label,
        "words": words_id,
        "lines": list(lines),
        "png": str(png),
        "square": str(square),
    }


def validate_choice_record(value: object) -> None:
    """Keep persisted approval records strict without depending on a current sidecar."""
    if (
        not isinstance(value, dict)
        or set(value) != {"look", "look_label", "words", "lines", "png", "square"}
        or not valid_id(value["look"])
        or not isinstance(value["look_label"], str)
        or not value["look_label"].strip()
        or len(value["look_label"]) > 80
        or (value["words"] is not None and not valid_id(value["words"]))
        or any(
            not isinstance(value[key], str)
            or "\0" in value[key]
            or not Path(value[key]).is_absolute()
            for key in ("png", "square")
        )
    ):
        raise ValidationError("cover_choice", "invalid saved cover choice")
    validate_lines(value["lines"])
