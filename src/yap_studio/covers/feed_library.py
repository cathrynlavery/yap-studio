"""Local library of Discover screenshots and Explore tile detection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from yap_studio import ffmpeg
from yap_studio.covers.parts import CoverFeed, valid_id
from yap_studio.errors import InputError, ProcessingError, ValidationError, YapError
from yap_studio.style.library import config_root

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
_MAX_IMAGE_BYTES = 40 * 1024 * 1024
_MAX_IMAGE_PIXELS = 40_000_000
_MIN_WIDTH = 150
_MIN_HEIGHT = 300
_MANUAL_TILE_HINT = "pass --tile X0,Y0,X1,Y1 to set it by hand"
_FEED_REF_RE = re.compile(r"[0-9a-f]{16}\Z")


class TileError(ValueError):
    """Report why an image does not yield a usable Explore tile."""


@dataclass(frozen=True)
class LibraryImage:
    """One Discover screenshot in the library and its tile state."""

    name: str
    path: Path
    tile: tuple[int, int, int, int] | None
    source: str | None
    width: int | None
    height: int | None
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "tile": list(self.tile) if self.tile is not None else None,
            "source": self.source,
            "width": self.width,
            "height": self.height,
            "error": self.error,
        }


def library_dir() -> Path:
    """Return the Discover library folder without creating it."""
    return config_root() / "discover"


def sidecar_path(image: Path) -> Path:
    """Return the tile sidecar path beside an image."""
    return image.with_name(f"{image.name}.tile.json")


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp = Path(raw)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp = Path(raw)
    try:
        with source.open("rb") as src, os.fdopen(fd, "wb") as dst:
            shutil.copyfileobj(src, dst)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_sidecar(
    image: Path,
    *,
    tile: tuple[int, int, int, int] | None,
    source: str,
    width: int | None,
    height: int | None,
    error: str | None,
) -> None:
    payload = {
        "tile": list(tile) if tile is not None else None,
        "source": source,
        "width": width,
        "height": height,
        "error": error,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_bytes(sidecar_path(image), text.encode("utf-8"))


def read_pixels(path: str | os.PathLike[str]) -> np.ndarray:
    """Probe dimensions and decode an image to an HxWx3 uint8 RGB array via ffmpeg."""
    source = Path(path)
    info = ffmpeg.probe(source, count_frames=False)
    if not info.has_video or not info.width or not info.height:
        raise InputError(str(source), "cannot read image dimensions")
    if info.width * info.height > _MAX_IMAGE_PIXELS:
        raise InputError(str(source), "image is larger than 40 megapixels")
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-frames:v",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    expected = info.width * info.height * 3
    storage = bytearray()
    with closing(ffmpeg.run_stream(command, timeout_s=ffmpeg.PROBE_TIMEOUT_S)) as chunks:
        for chunk in chunks:
            if len(storage) + len(chunk) > expected:
                raise InputError(str(source), "image decode exceeded expected byte count")
            storage.extend(chunk)
    if len(storage) != expected:
        raise InputError(str(source), "image decode ended with unexpected byte count")
    return np.frombuffer(storage, dtype=np.uint8).reshape(info.height, info.width, 3).copy()


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return contiguous (start, end) ranges where a 1D boolean mask is True."""
    if not mask.size:
        return []
    padded = np.empty(mask.size + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = mask
    padded[-1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)]


def detect_tile(pixels: np.ndarray) -> tuple[int, int, int, int]:
    """Detect one regular Explore grid tile box (x0, y0, x1, y1) with exclusive ends."""
    if not isinstance(pixels, np.ndarray) or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise TileError("expected an HxWx3 RGB image")
    if pixels.dtype != np.uint8:
        raise TileError("expected uint8 RGB pixels")
    height, width, _ = pixels.shape
    if height <= width:
        raise TileError("image must be portrait")
    if width < _MIN_WIDTH or height < _MIN_HEIGHT:
        raise TileError(f"image must be at least {_MIN_WIDTH}x{_MIN_HEIGHT}")

    band = pixels[int(height * 0.30) : int(height * 0.70)].astype(np.float32)
    col_median = np.median(band, axis=0).astype(np.float32)
    col_flat = np.mean(np.all(np.abs(band - col_median) <= 12.0, axis=2), axis=0) >= 0.98

    left = 0
    right = width
    margin_limit = 0.05 * width
    max_v_gutter = max(2.0, 0.02 * width)
    gutters: list[tuple[int, int]] = []
    for start, end in _runs(col_flat):
        span = end - start
        if start == 0 and span <= margin_limit:
            left = end
            continue
        if end == width and span <= margin_limit:
            right = start
            continue
        if span <= max_v_gutter:
            gutters.append((start, end))

    tol_x = 0.04 * width
    t1 = width / 3.0
    t2 = 2.0 * width / 3.0
    g1_candidates = [r for r in gutters if abs((r[0] + r[1]) / 2.0 - t1) <= tol_x]
    g2_candidates = [r for r in gutters if abs((r[0] + r[1]) / 2.0 - t2) <= tol_x]
    if not g1_candidates or not g2_candidates:
        raise TileError("could not find 3-column vertical gutters")
    g1 = min(g1_candidates, key=lambda r: abs((r[0] + r[1]) / 2.0 - t1))
    g2 = min(g2_candidates, key=lambda r: abs((r[0] + r[1]) / 2.0 - t2))

    columns = [(left, g1[0]), (g1[1], g2[0]), (g2[1], right)]
    col_widths = [x1 - x0 for x0, x1 in columns]
    if min(col_widths) <= 4:
        raise TileError("columns are too narrow for an Explore grid")
    mean_w = sum(col_widths) / 3.0
    if max(col_widths) - min(col_widths) > 0.04 * mean_w + 2.0:
        raise TileError("columns do not have equal widths")

    gutter_pixels = np.concatenate(
        [band[:, g1[0] : g1[1], :], band[:, g2[0] : g2[1], :]], axis=1
    )
    gutter_colour = np.median(gutter_pixels.reshape(-1, 3), axis=0).astype(np.float32)

    max_thin = max(3.0, 0.004 * height)
    thin_tiles: list[tuple[int, int, int, int, int]] = []
    for col_idx, (x0, x1) in enumerate(columns):
        strip = pixels[:, x0 + 2 : x1 - 2, :].astype(np.float32)
        row_gutter = np.mean(np.all(np.abs(strip - gutter_colour) <= 16.0, axis=2), axis=1) >= 0.98
        h_runs = _runs(row_gutter)
        col_w = x1 - x0
        for (s0, e0), (s1, e1) in zip(h_runs, h_runs[1:], strict=False):
            # Thick runs still split the column; only portrait thin-bounded segments count.
            if (e0 - s0) <= max_thin and (e1 - s1) <= max_thin and 1.0 <= (s1 - e0) / col_w <= 2.0:
                thin_tiles.append((col_idx, x0, e0, x1, s1))

    if not thin_tiles:
        raise TileError("could not find regular tile rows")
    h_star = float(statistics.median(y1 - y0 for _, _, y0, _, y1 in thin_tiles))
    candidates = [t for t in thin_tiles if abs((t[4] - t[2]) - h_star) <= 0.03 * h_star]
    if len(candidates) < 2:
        raise TileError("fewer than 2 regular-height tiles found")

    best = min(
        candidates,
        key=lambda t: (t[0] != 1, abs((t[2] + t[4]) / 2.0 - height / 2.0), t[0], t[2]),
    )
    return (best[1], best[2], best[3], best[4])


def _parse_tile(value: str) -> tuple[int, int, int, int]:
    if not isinstance(value, str):
        raise ValidationError("tile", "use X0,Y0,X1,Y1")
    parts = [piece.strip() for piece in value.split(",")]
    if len(parts) != 4:
        raise ValidationError("tile", "use X0,Y0,X1,Y1")
    try:
        coords = tuple(int(piece) for piece in parts)
    except ValueError as exc:
        raise ValidationError("tile", "use four integers X0,Y0,X1,Y1") from exc
    x0, y0, x1, y1 = coords
    if not (0 <= x0 < x1 and 0 <= y0 < y1):
        raise ValidationError("tile", "require 0 <= X0 < X1 and 0 <= Y0 < Y1")
    return coords


def _validate_person(person: str | None) -> str | None:
    if person is None:
        return None
    if not valid_id(person) or person in {".", ".."}:
        raise ValidationError("person", "use 1 to 64 letters, digits, ., _ or -")
    return person


def _scan_images(root: Path) -> list[tuple[str, Path]]:
    """List non-symlink images up to 40 MiB at the library root or one sub-folder deep."""
    if not root.is_dir():
        return []
    found: list[tuple[str, Path]] = []

    def visit_file(entry: os.DirEntry[str], rel_prefix: str) -> None:
        if entry.is_symlink():
            return
        path = Path(entry.path)
        if path.suffix.lower() not in _IMAGE_SUFFIXES:
            return
        try:
            info = entry.stat(follow_symlinks=False)
        except OSError:
            return
        if info.st_size > _MAX_IMAGE_BYTES:
            return
        name = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
        found.append((name, path))

    try:
        with os.scandir(root) as top:
            top_entries = list(top)
    except OSError:
        return []

    for entry in top_entries:
        if entry.is_symlink():
            continue
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
            is_file = entry.is_file(follow_symlinks=False)
        except OSError:
            continue
        if is_file:
            visit_file(entry, "")
        elif is_dir:
            try:
                with os.scandir(entry.path) as sub:
                    sub_entries = list(sub)
            except OSError:
                continue
            for child in sub_entries:
                if child.is_symlink():
                    continue
                try:
                    if child.is_file(follow_symlinks=False):
                        visit_file(child, entry.name)
                except OSError:
                    continue

    found.sort(key=lambda item: item[0])
    return found


def _load_or_detect(name: str, image: Path) -> LibraryImage:
    sidecar = sidecar_path(image)
    if sidecar.is_symlink():
        return LibraryImage(name, image, None, None, None, None, "invalid sidecar: symlink")
    if not sidecar.exists():
        width: int | None = None
        height: int | None = None
        tile: tuple[int, int, int, int] | None = None
        error: str | None = None
        try:
            pixels = read_pixels(image)
            height, width = int(pixels.shape[0]), int(pixels.shape[1])
            tile = detect_tile(pixels)
        except (TileError, YapError, OSError, ValueError) as exc:
            error = str(exc)
        try:
            _write_sidecar(
                image, tile=tile, source="detected", width=width, height=height, error=error
            )
        except OSError:
            pass
        return LibraryImage(name, image, tile, "detected", width, height, error)

    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        return LibraryImage(name, image, None, None, None, None, f"invalid sidecar: {exc}")
    if not isinstance(data, dict):
        return LibraryImage(name, image, None, None, None, None, "invalid sidecar: expected object")

    source = data.get("source")
    if source not in {"detected", "manual"}:
        return LibraryImage(name, image, None, None, None, None, "invalid sidecar: bad source")
    error = data.get("error")
    if error is not None and not isinstance(error, str):
        return LibraryImage(name, image, None, source, None, None, "invalid sidecar: bad error")
    width = data.get("width")
    height = data.get("height")
    if (width is not None and (type(width) is not int or width < 0)) or (
        height is not None and (type(height) is not int or height < 0)
    ):
        return LibraryImage(name, image, None, source, None, None, "invalid sidecar: bad size")

    raw_tile = data.get("tile")
    if raw_tile is None:
        if not error:
            return LibraryImage(
                name, image, None, source, width, height, "invalid sidecar: missing tile"
            )
        return LibraryImage(name, image, None, source, width, height, error)

    if (
        type(width) is not int
        or type(height) is not int
        or width <= 0
        or height <= 0
        or not isinstance(raw_tile, list)
        or len(raw_tile) != 4
        or any(type(n) is not int for n in raw_tile)
    ):
        return LibraryImage(
            name, image, None, source, width, height, "invalid sidecar: bad tile box"
        )
    x0, y0, x1, y1 = raw_tile
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        return LibraryImage(
            name, image, None, source, width, height, "invalid sidecar: tile outside image"
        )
    return LibraryImage(name, image, (x0, y0, x1, y1), source, width, height, error)


def entries() -> list[LibraryImage]:
    """List every Discover library image sorted by name, detecting missing sidecars."""
    return [_load_or_detect(name, path) for name, path in _scan_images(library_dir())]


def _usable_feeds() -> list[tuple[str, CoverFeed]]:
    return [
        (entry.name, CoverFeed(entry.path, entry.tile, entry.width, entry.height))
        for entry in entries()
        if entry.tile is not None
        and entry.error is None
        and entry.width is not None
        and entry.height is not None
        and entry.width > 0
        and entry.height > 0
    ]


def feed_ref(feed: CoverFeed) -> str:
    """Return a 16-hex ref over a screenshot's resolved path, stat, tile, and size."""
    resolved = feed.image.resolve()
    stat = resolved.stat()
    x0, y0, x1, y1 = feed.tile
    meta = f"\0{stat.st_size}\0{stat.st_mtime_ns}\0{x0},{y0},{x1},{y1}\0{feed.width}x{feed.height}"
    return hashlib.sha256(os.fsencode(resolved) + meta.encode("ascii")).hexdigest()[:16]


def find(ref: str) -> CoverFeed | None:
    """Return the usable library screenshot whose feed_ref matches ref, else None."""
    if not isinstance(ref, str) or _FEED_REF_RE.fullmatch(ref) is None:
        return None
    try:
        for _, feed in _usable_feeds():
            try:
                if feed_ref(feed) == ref:
                    return feed
            except OSError:
                continue
        return None
    except (OSError, ValueError):
        return None


def pick(cover_sha256: str, count: int = 3) -> list[CoverFeed]:
    """Deterministically pick up to count usable library screenshots for a cover hash."""
    if count <= 0:
        return []
    try:
        usable = _usable_feeds()
        usable.sort(
            key=lambda item: hashlib.sha256(f"{cover_sha256}\0{item[0]}".encode()).hexdigest()
        )
        return [feed for _, feed in usable[:count]]
    except (OSError, ValueError):
        return []


def add(
    paths: Sequence[str | os.PathLike[str]],
    person: str | None = None,
    tile: str | None = None,
) -> dict[str, Any]:
    """Copy Discover screenshots into the library with detected or manual tiles."""
    if isinstance(paths, (str, os.PathLike)) or not isinstance(paths, Sequence) or not paths:
        raise ValidationError("paths", "provide at least one image path")
    folder_person = _validate_person(person)
    manual_tile = _parse_tile(tile) if tile is not None else None

    root = library_dir()
    dest_dir = root / folder_person if folder_person is not None else root
    if folder_person is not None and dest_dir.is_symlink():
        raise ValidationError("person", f"{folder_person} is a symlink in the Discover library")
    added: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for raw in paths:
        if not isinstance(raw, (str, os.PathLike)):
            raise ValidationError("paths", "each path must be a string")
        raw_str = os.fspath(raw)
        if not raw_str or "\0" in raw_str:
            raise ValidationError("paths", "expected valid file paths")
        source = Path(raw_str).expanduser()

        def skip(reason: str, src: Path = source) -> None:
            skipped.append({"path": str(src), "reason": reason, "hint": _MANUAL_TILE_HINT})

        if not source.name or source.name in {".", ".."} or not source.is_file():
            skip("no regular file at this path")
            continue
        if source.suffix.lower() not in _IMAGE_SUFFIXES:
            skip("expected a .png, .jpg or .jpeg image")
            continue
        try:
            if source.stat().st_size > _MAX_IMAGE_BYTES:
                skip("file exceeds 40 MiB limit")
                continue
        except OSError as exc:
            skip(str(exc))
            continue

        try:
            pixels = read_pixels(source)
        except (InputError, ProcessingError, YapError, OSError, ValueError) as exc:
            skip(str(exc))
            continue

        height, width = int(pixels.shape[0]), int(pixels.shape[1])
        if manual_tile is not None:
            x0, y0, x1, y1 = manual_tile
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                skip(f"tile {tile} is outside {width}x{height} image")
                continue
            chosen_tile = manual_tile
            tile_source = "manual"
        else:
            try:
                chosen_tile = detect_tile(pixels)
            except TileError as exc:
                skip(str(exc))
                continue
            tile_source = "detected"

        dest = dest_dir / source.name
        _atomic_copy_file(source, dest)
        _write_sidecar(
            dest, tile=chosen_tile, source=tile_source, width=width, height=height, error=None
        )
        rel_name = f"{folder_person}/{source.name}" if folder_person is not None else source.name
        entry = LibraryImage(rel_name, dest, chosen_tile, tile_source, width, height, None)
        added.append(entry.to_dict())

    return {"library": str(root), "added": added, "skipped": skipped}


def remove(name: str) -> dict[str, Any]:
    """Delete one library image, its sidecar, and an emptied person folder."""
    if (
        not isinstance(name, str)
        or not name
        or "\0" in name
        or "\\" in name
        or name.startswith("/")
        or name.endswith("/")
    ):
        raise ValidationError("name", f"invalid Discover image name: {name!r}")
    parts = name.split("/")
    if len(parts) not in {1, 2} or any(part in {"", ".", ".."} for part in parts):
        raise ValidationError("name", f"invalid Discover image name: {name!r}")

    root = library_dir()
    if not root.is_dir():
        raise ValidationError("name", f"unknown Discover image: {name}")

    parent = root / parts[0] if len(parts) == 2 else root
    if len(parts) == 2 and (parent.is_symlink() or not parent.is_dir()):
        raise ValidationError("name", f"unknown Discover image: {name}")

    target = root.joinpath(*parts)
    if target.is_symlink() or not target.is_file() or target.suffix.lower() not in _IMAGE_SUFFIXES:
        raise ValidationError("name", f"unknown Discover image: {name}")
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValidationError("name", f"invalid Discover image name: {name!r}")

    target.unlink()
    sidecar_path(target).unlink(missing_ok=True)
    if len(parts) == 2:
        try:
            parent.rmdir()
        except OSError:
            pass
    return {"library": str(root), "removed": name}


def discover(
    action: Literal["add", "list", "remove"],
    paths: list[str] | None = None,
    person: str | None = None,
    name: str | None = None,
    tile: str | None = None,
) -> dict:
    """Manage Discover feed screenshots stored in the local library.

    Args:
        action: Library action to perform: add, list, or remove.
        paths: Screenshot file paths to import when action is add.
        person: Optional sub-folder name (letters, digits, ., _, -) when action is add.
        name: Relative POSIX image name in the library when action is remove.
        tile: Optional manual tile box X0,Y0,X1,Y1 overriding detection when action is add.
    """
    if action == "list":
        if paths is not None or person is not None or name is not None or tile is not None:
            raise ValidationError("action", "list does not accept paths, person, name or tile")
        return {
            "library": str(library_dir()),
            "images": [entry.to_dict() for entry in entries()],
        }
    if action == "add":
        if name is not None:
            raise ValidationError("name", "only used with action='remove'")
        if paths is None:
            raise ValidationError("paths", "provide at least one image path")
        return add(paths, person=person, tile=tile)
    if action == "remove":
        if paths is not None or person is not None or tile is not None:
            raise ValidationError("action", "remove only accepts name")
        if name is None:
            raise ValidationError("name", "provide the library image name to remove")
        return remove(name)
    raise ValidationError("action", "choose add, list or remove")


def _format_entry(item: dict[str, Any]) -> str:
    tile = item["tile"]
    if tile is not None and item["error"] is None:
        box = ",".join(str(n) for n in tile)
        return (
            f"{item['name']}  {item['width']}x{item['height']}  tile {box} ({item['source']})"
        )
    return f"{item['name']}  error: {item['error']}"


def _run_cli(args: argparse.Namespace) -> int:
    command = args.discover_command
    try:
        if command == "add":
            result = discover("add", paths=args.paths, person=args.person, tile=args.tile)
        elif command == "list":
            result = discover("list")
        else:
            result = discover("remove", name=args.name)
    except YapError as exc:
        if args.json:
            print(
                json.dumps({"error": exc.to_dict()}, ensure_ascii=False, allow_nan=False),
                file=sys.stderr,
            )
        else:
            print(f"error: {exc.message}", file=sys.stderr)
            if exc.suggested_action:
                print(f"fix: {exc.suggested_action}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    elif command == "list":
        if not result["images"]:
            print("No Discover screenshots.")
        else:
            for item in result["images"]:
                print(_format_entry(item))
    elif command == "add":
        for item in result["added"]:
            print(f"added {_format_entry(item)}")
        for item in result["skipped"]:
            print(f"skipped {item['path']}: {item['reason']} ({item['hint']})")
    else:
        print(f"removed {result['removed']}")
    return 1 if command == "add" and result["skipped"] else 0


def add_discover_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the Discover screenshot library commands."""
    parser = subparsers.add_parser("discover", help="manage Discover feed screenshots")
    commands = parser.add_subparsers(dest="discover_command", required=True)

    add_parser = commands.add_parser("add", help="add screenshots to the Discover library")
    add_parser.add_argument("paths", nargs="+", metavar="PATH")
    add_parser.add_argument("--person", metavar="NAME")
    add_parser.add_argument("--tile", metavar="X0,Y0,X1,Y1")
    add_parser.add_argument("--json", action="store_true")
    add_parser.set_defaults(func=_run_cli)

    list_parser = commands.add_parser("list", help="list screenshots in the Discover library")
    list_parser.add_argument("--json", action="store_true")
    list_parser.set_defaults(func=_run_cli)

    remove_parser = commands.add_parser(
        "remove", help="remove a screenshot from the Discover library"
    )
    remove_parser.add_argument("name", metavar="NAME")
    remove_parser.add_argument("--json", action="store_true")
    remove_parser.set_defaults(func=_run_cli)
