"""Synthetic tests for the Discover screenshot library, tile detection, and CLI."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from yap_studio import ffmpeg
from yap_studio.cli import main
from yap_studio.covers import feed_library
from yap_studio.covers.feed_library import (
    TileError,
    add,
    detect_tile,
    discover,
    entries,
    library_dir,
    pick,
    read_pixels,
    remove,
    sidecar_path,
)
from yap_studio.covers.parts import CoverFeed
from yap_studio.errors import InputError, ValidationError
from yap_studio.watch.images import png_bytes


def _make_explore_grid(
    width: int,
    height: int,
    *,
    gutter: int = 3,
    tile_h: int,
    top_h: int,
    bottom_h: int,
    dark: bool = False,
    tall_top_left: bool = True,
    solid_tile: tuple[int, int] | None = (2, 1),
    solid_colour: tuple[int, int, int] = (40, 110, 210),
    margin: int = 0,
    white_band_rows: int = 0,
    seed: int = 42,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Build a synthetic 3-column Explore grid and return (pixels, middle-col target box)."""
    rng = np.random.default_rng(seed)
    bg = np.array([0, 0, 0] if dark else [255, 255, 255], dtype=np.uint8)
    chrome_fg = np.array([220, 220, 220] if dark else [45, 45, 45], dtype=np.uint8)
    pill_colour = np.array([38, 38, 38] if dark else [232, 232, 232], dtype=np.uint8)

    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :] = bg

    inner_w = width - 2 * margin
    col_w = (inner_w - 2 * gutter) // 3
    x0 = margin
    x1 = x0 + col_w
    x2 = x1 + gutter
    x3 = x2 + col_w
    x4 = x3 + gutter
    x5 = x4 + col_w
    cols = [(x0, x1), (x2, x3), (x4, x5)]

    # Top status bar + search bar.
    img[int(top_h * 0.15) : int(top_h * 0.30), margin + 20 : margin + 100] = chrome_fg
    img[int(top_h * 0.45) : int(top_h * 0.82), margin + 16 : width - margin - 16] = pill_colour

    # Compute full row spans between top_h and height - bottom_h.
    grid_bottom = height - bottom_h
    rows: list[tuple[int, int]] = []
    y = top_h
    while y + tile_h + gutter <= grid_bottom:
        rows.append((y, y + tile_h))
        y += tile_h + gutter

    # Fill tiles with high-entropy noise plus one solid-colour tile.
    for row_idx, (ry0, ry1) in enumerate(rows):
        for col_idx, (cx0, cx1) in enumerate(cols):
            if tall_top_left and col_idx == 0 and row_idx in (0, 1):
                continue
            if solid_tile == (col_idx, row_idx):
                img[ry0:ry1, cx0:cx1] = solid_colour
            else:
                img[ry0:ry1, cx0:cx1] = rng.integers(
                    25, 230, size=(ry1 - ry0, cx1 - cx0, 3), dtype=np.uint8
                )

    if tall_top_left and len(rows) >= 2:
        ty0, ty1 = rows[0][0], rows[1][1]
        cx0, cx1 = cols[0]
        img[ty0:ty1, cx0:cx1] = rng.integers(
            25, 230, size=(ty1 - ty0, cx1 - cx0, 3), dtype=np.uint8
        )

    # Partial bottom row + floating bottom nav pill.
    if y < height:
        for cx0, cx1 in cols:
            img[y:height, cx0:cx1] = rng.integers(
                25, 230, size=(height - y, cx1 - cx0, 3), dtype=np.uint8
            )
    nav_y0 = height - int(bottom_h * 0.72)
    nav_y1 = height - int(bottom_h * 0.22)
    nav_x0 = width // 8
    nav_x1 = width - width // 8
    img[nav_y0:nav_y1, nav_x0:nav_x1] = pill_colour

    # Middle-column tiles with thin gutters on both sides (skip row 0 if top_h has a thick bar).
    mid_x0, mid_x1 = cols[1]
    middle_candidates = [(mid_x0, ry0, mid_x1, ry1) for ry0, ry1 in rows[1:]]
    if white_band_rows and middle_candidates:
        target = min(middle_candidates, key=lambda b: abs((b[1] + b[3]) / 2.0 - height / 2.0))
        img[target[1] : target[1] + white_band_rows, target[0] : target[2]] = bg
        remaining = [b for b in middle_candidates if b != target]
        expected = min(remaining, key=lambda b: abs((b[1] + b[3]) / 2.0 - height / 2.0))
    else:
        expected = min(middle_candidates, key=lambda b: abs((b[1] + b[3]) / 2.0 - height / 2.0))

    return img, expected


def _write_grid(
    path: Path, *, seed: int = 1, dark: bool = False
) -> tuple[Path, tuple[int, int, int, int]]:
    pixels, expected = _make_explore_grid(
        306, 640, gutter=3, tile_h=134, top_h=72, bottom_h=56, dark=dark, seed=seed
    )
    path.write_bytes(png_bytes(pixels))
    return path, expected


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
@pytest.mark.parametrize(
    ("width", "height", "tile_h", "top_h", "bottom_h"),
    [
        (1206, 2622, 536, 260, 200),
        (1080, 2340, 480, 230, 180),
        (750, 1334, 332, 160, 140),
    ],
    ids=["1206x2622", "1080x2340", "750x1334"],
)
def test_detect_tile_exact_box_across_sizes_and_themes(
    tmp_path: Path,
    width: int,
    height: int,
    tile_h: int,
    top_h: int,
    bottom_h: int,
    dark: bool,
) -> None:
    pixels, expected = _make_explore_grid(
        width, height, gutter=3, tile_h=tile_h, top_h=top_h, bottom_h=bottom_h, dark=dark
    )
    image = tmp_path / f"grid_{width}x{height}_{'dark' if dark else 'light'}.png"
    image.write_bytes(png_bytes(pixels))

    decoded = read_pixels(image)
    assert decoded.shape == (height, width, 3)
    assert decoded.dtype == np.uint8
    assert detect_tile(decoded) == expected


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
def test_detect_tile_ignores_short_thin_header_segments(dark: bool) -> None:
    """Thin gutter-coloured lines across header chrome must not drag H* below real tiles."""
    pixels, expected = _make_explore_grid(
        1206, 2622, gutter=3, tile_h=536, top_h=460, bottom_h=200, dark=dark
    )
    gutter_colour = np.array([0, 0, 0] if dark else [255, 255, 255], dtype=np.uint8)
    stripe_colour = np.array([180, 180, 180] if dark else [60, 60, 60], dtype=np.uint8)
    # Paint many alternating 1-3 row gutter lines and 2-12 row contrasting bands across the header.
    y = 40
    for index in range(18):
        g_rows = 1 + (index % 3)
        band_rows = 2 + (index * 3) % 11
        pixels[y : y + g_rows, :] = gutter_colour
        y += g_rows
        pixels[y : y + band_rows, :] = stripe_colour
        y += band_rows
    pixels[y : y + 2, :] = gutter_colour
    assert y + 2 < 460
    assert detect_tile(pixels) == expected


def test_detect_tile_skips_white_content_band_and_handles_margins(tmp_path: Path) -> None:
    # A 15-row gutter-coloured band inside the centre tile makes its top run thick (> 0.4% H).
    pixels, expected = _make_explore_grid(
        1206, 2622, gutter=3, tile_h=536, top_h=260, bottom_h=200, white_band_rows=15
    )
    assert detect_tile(pixels) == expected

    # A 60-row white content band is also ignored cleanly.
    pixels_60, expected_60 = _make_explore_grid(
        1206, 2622, gutter=3, tile_h=536, top_h=260, bottom_h=200, white_band_rows=60
    )
    assert detect_tile(pixels_60) == expected_60

    # Side margins <= 5% of width are trimmed from outer columns.
    margin_pixels, margin_expected = _make_explore_grid(
        330, 640, gutter=3, tile_h=134, top_h=72, bottom_h=56, margin=12
    )
    assert detect_tile(margin_pixels) == margin_expected

    # Lossy JPEG round-trip on smooth gradient tiles still detects the exact box.
    png_path = tmp_path / "grid.png"
    jpg_path = tmp_path / "grid.jpg"
    h, w, g, th, top_h = 640, 306, 3, 134, 72
    smooth = np.full((h, w, 3), 255, dtype=np.uint8)
    cols = [(0, 100), (103, 203), (206, 306)]
    for ri, y0 in enumerate(range(top_h, h - 56 - th, th + g)):
        for ci, (cx0, cx1) in enumerate(cols):
            yy = np.linspace(40 + ri * 30, 180 + ci * 20, th)[:, None]
            xx = np.linspace(30 + ci * 40, 210 - ri * 20, cx1 - cx0)[None, :]
            smooth[y0 : y0 + th, cx0:cx1, 0] = np.clip(yy, 0, 255)
            smooth[y0 : y0 + th, cx0:cx1, 1] = np.clip(xx, 0, 255)
            smooth[y0 : y0 + th, cx0:cx1, 2] = (50 + ri * 40 + ci * 50) % 220
    png_path.write_bytes(png_bytes(smooth))
    ffmpeg.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(png_path), "-q:v", "2", str(jpg_path)],
        timeout_s=30,
    )
    assert detect_tile(read_pixels(jpg_path)) == (103, top_h + th + g, 203, top_h + 2 * th + g)


def test_detect_tile_rejects_bad_images() -> None:
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 256, size=(640, 306, 3), dtype=np.uint8)
    with pytest.raises(TileError):
        detect_tile(noise)

    solid = np.full((640, 306, 3), 200, dtype=np.uint8)
    with pytest.raises(TileError):
        detect_tile(solid)

    landscape = rng.integers(0, 256, size=(306, 640, 3), dtype=np.uint8)
    with pytest.raises(TileError, match="portrait"):
        detect_tile(landscape)

    too_small = rng.integers(0, 256, size=(280, 140, 3), dtype=np.uint8)
    with pytest.raises(TileError, match="150x300"):
        detect_tile(too_small)

    # Vertical gutters exist but no horizontal gutters.
    stripes = rng.integers(25, 230, size=(640, 306, 3), dtype=np.uint8)
    stripes[:, 100:103] = 255
    stripes[:, 203:206] = 255
    with pytest.raises(TileError):
        detect_tile(stripes)

    # Only tall 2-row tiles (aspect ratio > 2.0) are rejected.
    tall_only = np.full((640, 306, 3), 255, dtype=np.uint8)
    for cx0, cx1 in ((0, 100), (103, 203), (206, 306)):
        tall_only[20:260, cx0:cx1] = rng.integers(25, 230, size=(240, 100, 3), dtype=np.uint8)
        tall_only[263:503, cx0:cx1] = rng.integers(25, 230, size=(240, 100, 3), dtype=np.uint8)
        tall_only[506:620, cx0:cx1] = rng.integers(25, 230, size=(114, 100, 3), dtype=np.uint8)
    with pytest.raises(TileError):
        detect_tile(tall_only)


def test_add_skips_bad_images_without_copying_and_reports_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    rng = np.random.default_rng(11)

    good, expected = _write_grid(tmp_path / "good.png", seed=1)
    noise = tmp_path / "noise.png"
    noise.write_bytes(png_bytes(rng.integers(0, 256, size=(640, 306, 3), dtype=np.uint8)))
    solid = tmp_path / "solid.png"
    solid.write_bytes(png_bytes(np.full((640, 306, 3), 120, dtype=np.uint8)))
    landscape = tmp_path / "landscape.png"
    landscape.write_bytes(png_bytes(rng.integers(0, 256, size=(306, 640, 3), dtype=np.uint8)))
    not_image = tmp_path / "corrupt.png"
    not_image.write_text("definitely not an image", encoding="utf-8")

    result = add([good, noise, solid, landscape, not_image])
    assert result["library"] == str(library_dir())
    assert len(result["added"]) == 1
    assert result["added"][0]["name"] == "good.png"
    assert result["added"][0]["tile"] == list(expected)
    assert result["added"][0]["source"] == "detected"
    assert result["added"][0]["error"] is None

    assert len(result["skipped"]) == 4
    skipped_by_name = {Path(item["path"]).name: item for item in result["skipped"]}
    assert set(skipped_by_name) == {"noise.png", "solid.png", "landscape.png", "corrupt.png"}
    for item in result["skipped"]:
        assert item["reason"]
        assert item["hint"] == "pass --tile X0,Y0,X1,Y1 to set it by hand"

    # Skipped files were never copied into the library.
    assert sorted(p.name for p in library_dir().iterdir()) == ["good.png", "good.png.tile.json"]


def test_manual_tile_wins_over_detection_and_replaces_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    rng = np.random.default_rng(12)

    # Pure noise fails detection, but manual --tile succeeds.
    noise = tmp_path / "shot.png"
    noise.write_bytes(png_bytes(rng.integers(0, 256, size=(640, 306, 3), dtype=np.uint8)))
    first = add([noise], person="alex", tile="10,20,110,180")
    assert first["skipped"] == []
    assert first["added"][0]["name"] == "alex/shot.png"
    assert first["added"][0]["tile"] == [10, 20, 110, 180]
    assert first["added"][0]["source"] == "manual"
    assert first["added"][0]["width"] == 306
    assert first["added"][0]["height"] == 640

    # Manual --tile outside image dimensions skips that file without overwriting or raising,
    # while earlier fitting files in the same batch still succeed.
    bigger = tmp_path / "bigger.png"
    bigger.write_bytes(png_bytes(rng.integers(0, 256, size=(700, 420, 3), dtype=np.uint8)))
    mixed = add([bigger, noise], person="alex", tile="0,0,400,640")
    assert [item["name"] for item in mixed["added"]] == ["alex/bigger.png"]
    assert mixed["added"][0]["tile"] == [0, 0, 400, 640]
    assert len(mixed["skipped"]) == 1
    assert Path(mixed["skipped"][0]["path"]).name == "shot.png"
    assert "outside" in mixed["skipped"][0]["reason"]
    assert json.loads(sidecar_path(library_dir() / "alex" / "shot.png").read_text())["tile"] == [
        10, 20, 110, 180
    ]

    # Invalid --tile string still raises before copying anything.
    untouched = tmp_path / "untouched.png"
    untouched.write_bytes(png_bytes(rng.integers(0, 256, size=(640, 306, 3), dtype=np.uint8)))
    with pytest.raises(ValidationError):
        add([untouched], person="alex", tile="not-a-tile")
    assert not (library_dir() / "alex" / "untouched.png").exists()

    # Replacing with the same name updates both image and sidecar.
    replacement, expected = _write_grid(tmp_path / "shot.png", seed=9)
    second = add([replacement], person="alex")
    assert second["added"][0]["tile"] == list(expected)
    assert second["added"][0]["source"] == "detected"
    stored = library_dir() / "alex" / "shot.png"
    assert stored.read_bytes() == replacement.read_bytes()
    assert json.loads(sidecar_path(stored).read_text())["tile"] == list(expected)

    # Invalid person names (including dot traversal) are rejected.
    for bad_person in ("", ".", "..", "a/b", "bad space", "x" * 65):
        with pytest.raises(ValidationError):
            add([replacement], person=bad_person)


def test_sidecar_autodetect_once_and_invalid_sidecar_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    lib = library_dir()
    lib.mkdir(parents=True)

    # Drop a valid grid and a bad noise image directly without sidecars.
    good_img, expected = _write_grid(lib / "direct.PNG", seed=2)
    rng = np.random.default_rng(99)
    bad_img = lib / "bad.png"
    bad_img.write_bytes(png_bytes(rng.integers(0, 256, size=(640, 306, 3), dtype=np.uint8)))

    # Symlink, file > 40 MiB, and deeply nested file must be skipped.
    (lib / "link.png").symlink_to(good_img)
    huge = lib / "huge.png"
    with huge.open("wb") as handle:
        handle.truncate(40 * 1024 * 1024 + 1)
    nested = lib / "a" / "b"
    nested.mkdir(parents=True)
    _write_grid(nested / "too_deep.png", seed=3)

    first = {e.name: e for e in entries()}
    assert sorted(first) == ["bad.png", "direct.PNG"]
    assert first["direct.PNG"].tile == expected
    assert first["direct.PNG"].source == "detected"
    assert first["direct.PNG"].error is None
    assert first["bad.png"].tile is None
    assert first["bad.png"].error is not None
    assert sidecar_path(bad_img).is_file()

    # Second entries() call must not retry detection for either file.
    monkeypatch.setattr(
        feed_library, "read_pixels", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError())
    )
    second = {e.name: e for e in entries()}
    assert second["direct.PNG"].tile == expected
    assert second["bad.png"].tile is None
    assert second["bad.png"].error == first["bad.png"].error

    # Corrupt sidecar and out-of-bounds manual sidecar get errors and are left untouched.
    bad_json_raw = "{not valid json"
    sidecar_path(bad_img).write_text(bad_json_raw, encoding="utf-8")
    oob_payload = json.dumps(
        {"tile": [0, 0, 999, 999], "source": "manual", "width": 306, "height": 640, "error": None}
    )
    sidecar_path(good_img).write_text(oob_payload, encoding="utf-8")

    third = {e.name: e for e in entries()}
    assert third["bad.png"].tile is None and third["bad.png"].error is not None
    assert third["direct.PNG"].tile is None and third["direct.PNG"].error is not None
    assert sidecar_path(bad_img).read_text(encoding="utf-8") == bad_json_raw
    assert sidecar_path(good_img).read_text(encoding="utf-8") == oob_payload
    assert pick("cover-hash-1") == []


def test_pick_deterministic_spread_and_ignores_unusable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    # Missing library never raises.
    assert pick("anything") == []

    # Add 6 valid images (mix of top-level and person sub-folders).
    for index in range(6):
        src, _ = _write_grid(tmp_path / f"img_{index}.png", seed=100 + index)
        person = f"creator{index % 2}" if index >= 3 else None
        res = add([src], person=person)
        assert not res["skipped"]

    # Add 1 failed sidecar and 1 manual-invalid sidecar directly in the library.
    lib = library_dir()
    failed_img, _ = _write_grid(lib / "failed.png", seed=200)
    sidecar_path(failed_img).write_text(
        json.dumps(
            {"tile": None, "source": "detected", "width": 306, "height": 640, "error": "no grid"}
        )
    )
    invalid_img, _ = _write_grid(lib / "invalid.png", seed=201)
    sidecar_path(invalid_img).write_text(
        json.dumps(
            {"tile": [0, 0, 400, 640], "source": "manual", "width": 306, "height": 640,
             "error": None}
        )
    )

    first_picks: set[Path] = set()
    for i in range(20):
        cover_hash = f"{i:064x}"
        chosen = pick(cover_hash)
        assert chosen == pick(cover_hash)
        assert len(chosen) == 3
        assert len({item.image for item in chosen}) == 3
        for item in chosen:
            assert isinstance(item, CoverFeed)
            assert item.image.name not in {"failed.png", "invalid.png"}
            assert item.width == 306 and item.height == 640
        first_picks.add(chosen[0].image)

    assert len(first_picks) >= 3
    assert len(pick("cover-hash", count=2)) == 2
    assert pick("cover-hash", count=0) == []


def test_remove_deletes_image_sidecar_empty_person_and_refuses_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    outside = tmp_path / "config" / "secret.png"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"keep me")

    src1, _ = _write_grid(tmp_path / "one.png", seed=10)
    src2, _ = _write_grid(tmp_path / "two.png", seed=11)
    add([src1], person="sam")
    add([src2], person="sam")
    add([src1])

    # Removing one of two images keeps the person folder.
    removed = remove("sam/one.png")
    assert removed == {"library": str(library_dir()), "removed": "sam/one.png"}
    assert not (library_dir() / "sam" / "one.png").exists()
    assert not sidecar_path(library_dir() / "sam" / "one.png").exists()
    assert (library_dir() / "sam").is_dir()

    # Removing the last image deletes the now-empty person folder.
    remove("sam/two.png")
    assert not (library_dir() / "sam").exists()

    # Removing top-level image works.
    remove("one.png")
    assert entries() == []

    # Symlinked files and symlinked person folders are refused without touching targets.
    (library_dir() / "sym.png").symlink_to(outside)
    ext_dir = tmp_path / "ext_person"
    ext_dir.mkdir()
    ext_file = ext_dir / "keep.png"
    ext_file.write_bytes(b"keep dir file")
    (library_dir() / "sym_person").symlink_to(ext_dir)
    for bad_link in ("sym.png", "sym_person/keep.png"):
        with pytest.raises(ValidationError):
            remove(bad_link)
    assert outside.read_bytes() == b"keep me"
    assert ext_file.read_bytes() == b"keep dir file"

    # Unknown names and traversal attempts raise ValidationError without touching outside files.
    for bad in (
        "missing.png",
        "../secret.png",
        "sam/../secret.png",
        str(outside),
        "/etc/passwd",
        "a/b/c.png",
        "sam\\one.png",
        "./one.png",
        "one.png.tile.json",
        "",
    ):
        with pytest.raises(ValidationError):
            remove(bad)
    assert outside.read_bytes() == b"keep me"


def test_cli_add_list_remove_plain_json_and_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    good, expected = _write_grid(tmp_path / "feed1.png", seed=31)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")

    # Empty list (plain and json).
    assert main(["discover", "list"]) == 0
    assert capsys.readouterr().out.strip() == "No Discover screenshots."
    assert main(["discover", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"library": str(library_dir()), "images": []}

    # Add good image (plain -> 1 line, exit 0).
    assert main(["discover", "add", str(good), "--person", "cat"]) == 0
    add_lines = capsys.readouterr().out.strip().splitlines()
    assert len(add_lines) == 1
    assert "cat/feed1.png" in add_lines[0]
    assert ",".join(map(str, expected)) in add_lines[0]

    # Add with a skipped file -> exit 1 in both plain and json modes.
    assert main(["discover", "add", str(bad)]) == 1
    skip_out = capsys.readouterr().out
    assert "skipped" in skip_out
    assert "pass --tile X0,Y0,X1,Y1 to set it by hand" in skip_out

    assert main(["discover", "add", str(bad), "--json"]) == 1
    skip_json = json.loads(capsys.readouterr().out)
    assert skip_json["added"] == []
    assert len(skip_json["skipped"]) == 1
    assert skip_json["skipped"][0]["hint"] == "pass --tile X0,Y0,X1,Y1 to set it by hand"

    # List with one image (plain -> 1 line, json -> full entry dict).
    assert main(["discover", "list"]) == 0
    list_lines = capsys.readouterr().out.strip().splitlines()
    assert len(list_lines) == 1
    assert "cat/feed1.png" in list_lines[0]

    assert main(["discover", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed["images"]) == 1
    assert set(listed["images"][0]) == {
        "name", "path", "tile", "source", "width", "height", "error",
    }
    assert listed["images"][0]["tile"] == list(expected)

    # Remove (json + plain error exit 2).
    assert main(["discover", "remove", "cat/feed1.png", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "library": str(library_dir()),
        "removed": "cat/feed1.png",
    }

    assert main(["discover", "remove", "../escape.png"]) == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "fix:" in err

    assert main(["discover", "remove", "missing.png", "--json"]) == 2
    err_json = json.loads(capsys.readouterr().err)
    assert err_json["error"]["type"] == "validation_error"


def test_discover_registry_op_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    good, expected = _write_grid(tmp_path / "op.png", seed=55)

    added = discover("add", paths=[str(good)], person="team")
    assert added["added"][0]["name"] == "team/op.png"
    assert added["added"][0]["tile"] == list(expected)

    listed = discover("list")
    assert [img["name"] for img in listed["images"]] == ["team/op.png"]

    removed = discover("remove", name="team/op.png")
    assert removed == {"library": str(library_dir()), "removed": "team/op.png"}
    assert discover("list")["images"] == []

    with pytest.raises(ValidationError):
        discover("add")
    with pytest.raises(ValidationError):
        discover("remove")
    with pytest.raises(ValidationError):
        discover("list", name="team/op.png")
    # Also verify symlinked directories are never entered when scanning.
    ext = tmp_path / "external"
    ext.mkdir()
    _write_grid(ext / "outside.png", seed=56)
    library_dir().mkdir(parents=True, exist_ok=True)
    os.symlink(ext, library_dir() / "linked_dir")
    assert entries() == []


def test_read_pixels_refuses_oversized_dimensions_without_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    oversized = tmp_path / "oversized.png"
    ffmpeg.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=8000x6000:d=1",
            "-frames:v",
            "1",
            str(oversized),
        ],
        timeout_s=30,
    )
    assert oversized.stat().st_size < feed_library._MAX_IMAGE_BYTES

    def fail_run_stream(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("ffmpeg.run_stream must not be called for oversized images")

    monkeypatch.setattr(ffmpeg, "run_stream", fail_run_stream)

    with pytest.raises(InputError, match="megapixels"):
        read_pixels(oversized)

    result = add([oversized])
    assert result["added"] == []
    assert len(result["skipped"]) == 1
    assert "megapixels" in result["skipped"][0]["reason"]


def test_read_pixels_stops_stream_when_decoded_bytes_exceed_expected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    small = tmp_path / "small.png"
    small.write_bytes(png_bytes(np.zeros((16, 16, 3), dtype=np.uint8)))
    expected = 16 * 16 * 3

    yielded = 0
    exhausted = False

    def fake_run_stream(*_args: object, **_kwargs: object):
        nonlocal yielded, exhausted
        for chunk in (b"\x00" * expected, b"\x00", b"\x00" * 64):
            yielded += 1
            yield chunk
        exhausted = True

    monkeypatch.setattr(ffmpeg, "run_stream", fake_run_stream)

    with pytest.raises(InputError):
        read_pixels(small)
    assert yielded == 2
    assert not exhausted


def test_feed_ref_and_find(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    assert feed_library.find("0" * 16) is None

    src_a, _ = _write_grid(tmp_path / "a.png", seed=1)
    src_b, _ = _write_grid(tmp_path / "b.png", seed=2)
    assert not add([src_a])["skipped"]
    assert not add([src_b], person="sam")["skipped"]

    # Unusable entries must never be returned by find().
    bad_img, _ = _write_grid(library_dir() / "broken.png", seed=3)
    sidecar_path(bad_img).write_text(
        json.dumps({"tile": None, "source": "detected", "width": 306, "height": 640, "error": "x"})
    )

    picked = pick("a" * 64, count=2)
    assert len(picked) == 2
    by_name = {item.image.name: item for item in picked}
    item_a = by_name["a.png"]
    item_b = by_name["b.png"]

    ref_a = feed_library.feed_ref(item_a)
    ref_b = feed_library.feed_ref(item_b)
    assert re.fullmatch(r"[0-9a-f]{16}", ref_a)
    assert re.fullmatch(r"[0-9a-f]{16}", ref_b)
    assert ref_a == feed_library.feed_ref(item_a)
    assert ref_a != ref_b

    assert feed_library.find(ref_a) == item_a
    assert feed_library.find(ref_b) == item_b
    for bad_ref in ("", "unknown", "0" * 16, ref_a.upper() if ref_a != ref_a.upper() else "A" * 16):
        assert feed_library.find(bad_ref) is None

    # Replacing a screenshot changes its ref so the old ref stops matching.
    replacement, _ = _write_grid(tmp_path / "a.png", seed=99, dark=True)
    assert not add([replacement])["skipped"]
    refreshed_a = next(item for item in pick("a" * 64, count=2) if item.image.name == "a.png")
    new_ref_a = feed_library.feed_ref(refreshed_a)
    assert re.fullmatch(r"[0-9a-f]{16}", new_ref_a)
    assert new_ref_a != ref_a
    assert feed_library.find(ref_a) is None
    assert feed_library.find(new_ref_a) == refreshed_a

    # Removing a screenshot makes find() return None.
    remove("a.png")
    assert feed_library.find(new_ref_a) is None
    assert feed_library.find(ref_b) == item_b

    # find() never raises on OSError or ValueError.
    monkeypatch.setattr(
        feed_library, "entries", lambda: (_ for _ in ()).throw(OSError("disk error"))
    )
    assert feed_library.find(ref_b) is None
    monkeypatch.setattr(
        feed_library, "entries", lambda: (_ for _ in ()).throw(ValueError("bad value"))
    )
    assert feed_library.find(ref_b) is None
