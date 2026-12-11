"""Synthetic sidecars and a stand-in Chrome executable; no browser installation needed."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from yap_studio.covers import parts
from yap_studio.errors import ValidationError


def write_png(path: Path, width=1080, height=1920, *, fill=b"\x80") -> Path:
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\0" + fill * width * 3) * height))
        + chunk(b"IEND", b"")
    )
    return path


def sidecar(cover: Path) -> dict:
    template = cover.parent / "look.html"
    template.write_text(
        "<html><head><title>Cover</title></head><body>"
        '<h1 data-cover-words data-fit-width="960">Headline</h1></body></html>'
    )
    feed = write_png(cover.parent / "feed.png", 400, 600)
    data = {
        "schema": "yap-studio/cover-parts@1",
        "looks": [
            {"id": "a", "label": "Bold boxes", "template": template.name, "words": "w2"},
            {"id": "b", "label": "Plain", "template": str(template)},
        ],
        "words": [
            {"id": "w1", "lines": ["First headline"]},
            {"id": "w2", "lines": ["Another", "headline"]},
        ],
        "feed": [{"image": feed.name, "tile": [40, 90, 240, 490]}],
    }
    cover.with_suffix(".parts.json").write_text(json.dumps(data))
    return data


def fake_chrome(directory: Path) -> Path:
    image = write_png(directory / "render-source.png")
    executable = directory / "fake-chrome"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, shutil, sys\n"
        "args = sys.argv[1:]\n"
        'out = next(arg.split("=", 1)[1] for arg in args if arg.startswith("--screenshot="))\n'
        'assert "--window-size=1080,1920" in args\n'
        'assert "--headless=new" in args\n'
        'assert "--virtual-time-budget=5000" in args\n'
        'profile = next(arg.split("=", 1)[1] for arg in args\n'
        '               if arg.startswith("--user-data-dir="))\n'
        "assert not pathlib.Path(profile).exists()\n"
        f"shutil.copyfile({str(image)!r}, out)\n"
    )
    executable.chmod(0o700)
    return executable


@pytest.fixture
def cover(tmp_path):
    image = tmp_path / "option.png"
    sidecar(image)
    return image


def test_missing_and_defaults(cover):
    loaded = parts.load_parts(cover)
    assert loaded.selected == ("a", "w2")
    assert loaded.feed[0].width == 400
    assert loaded.feed[0].height == 600
    assert loaded.looks[1].template.is_absolute()
    with pytest.raises(FrozenInstanceError):
        loaded.selected = ("b", "w1")
    data = json.loads(cover.with_suffix(".parts.json").read_text())
    data["selected"] = {"look": "b", "words": "w1"}
    cover.with_suffix(".parts.json").write_text(json.dumps(data))
    assert parts.load_parts(cover).selected == ("b", "w1")
    del data["selected"]
    del data["feed"]
    del data["looks"][0]["words"]
    cover.with_suffix(".parts.json").write_text(json.dumps(data))
    assert parts.load_parts(cover).selected == ("a", "w1")
    cover.with_suffix(".parts.json").unlink()
    assert parts.load_parts(cover) is None


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(schema="wrong"),
        lambda d: d.update(looks=[]),
        lambda d: d.update(looks=d["looks"] * 21),
        lambda d: d.update(words=[]),
        lambda d: d.update(words=d["words"] * 41),
        lambda d: d.update(looks=None),
        lambda d: d.update(words={}),
        lambda d: d["looks"][0].update(id="../a"),
        lambda d: d["looks"][0].update(id="x" * 65),
        lambda d: d["looks"][0].update(id=True),
        lambda d: d["looks"][0].update(id="b"),
        lambda d: d["words"][0].update(id="w2"),
        lambda d: d["words"][0].update(id=""),
        lambda d: d["words"][0].update(id=[]),
        lambda d: d["looks"][0].update(label=""),
        lambda d: d["looks"][0].update(label="  "),
        lambda d: d["looks"][0].update(label="x" * 81),
        lambda d: d["looks"][0].update(label=None),
        lambda d: d["looks"][0].update(template="absent.html"),
        lambda d: d["looks"][0].update(template="feed.png"),
        lambda d: d["looks"][0].update(template="."),
        lambda d: d["looks"][0].update(template="a\0.html"),
        lambda d: d["looks"][0].update(words="absent"),
        lambda d: d["looks"][0].update(words=[]),
        lambda d: d["words"][0].update(lines=[]),
        lambda d: d["words"][0].update(lines=["x"] * 5),
        lambda d: d["words"][0].update(lines=["  "]),
        lambda d: d["words"][0].update(lines=["x" * 81]),
        lambda d: d["words"][0].update(lines=[None]),
        lambda d: d["words"][0].update(lines="text"),
        lambda d: d["words"][0].update(lines=["has\x00control"]),
        lambda d: d["words"][0].update(lines=["has\nnewline"]),
        lambda d: d["words"][0].update(lines=["has\x7fcontrol"]),
        lambda d: d.update(selected={"look": "absent", "words": "w1"}),
        lambda d: d.update(selected={"look": "a", "words": "absent"}),
        lambda d: d.update(selected={"look": "a", "lines": ["x"]}),
        lambda d: d.update(selected=None),
        lambda d: d.update(feed=[d["feed"][0]] * 7),
        lambda d: d.update(feed={}),
        lambda d: d.update(feed=[None]),
        lambda d: d["feed"][0].update(image="absent.png"),
        lambda d: d["feed"][0].update(image="look.html"),
        lambda d: d["feed"][0].update(tile=[0, 0, 401, 600]),
        lambda d: d["feed"][0].update(tile=[0, 0, 400, 601]),
        lambda d: d["feed"][0].update(tile=[-1, 0, 10, 10]),
        lambda d: d["feed"][0].update(tile=[0, -1, 10, 10]),
        lambda d: d["feed"][0].update(tile=[10, 0, 10, 10]),
        lambda d: d["feed"][0].update(tile=[0, 10, 10, 10]),
        lambda d: d["feed"][0].update(tile=[True, 0, 10, 10]),
        lambda d: d["feed"][0].update(tile=[0, 0, 10.5, 10]),
        lambda d: d["feed"][0].update(tile=[0, 0, 10]),
    ],
)
def test_invalid_sidecar(cover, change):
    target = cover.with_suffix(".parts.json")
    data = json.loads(target.read_text())
    change(data)
    target.write_text(json.dumps(data))
    with pytest.raises(ValidationError):
        parts.load_parts(cover)


@pytest.mark.parametrize("raw", ["{", "null", "[]", '"value"'])
def test_bad_json(cover, raw):
    cover.with_suffix(".parts.json").write_text(raw)
    with pytest.raises(ValidationError):
        parts.load_parts(cover)


@pytest.mark.parametrize(
    "text", ["<h1>Missing</h1>", "<h1 data-cover-words></h1><p data-cover-words></p>"]
)
def test_template_contract_at_load(cover, text):
    (cover.parent / "look.html").write_text(text)
    with pytest.raises(ValidationError, match="exactly one"):
        parts.load_parts(cover)


@pytest.mark.parametrize("head", ["<html><head></head><body>", '<html lang="en"><body>', ""])
def test_template_injection_escaping(tmp_path, head):
    template = tmp_path / "look.html"
    template.write_text(head + "<h1 data-cover-words></h1></body></html>")
    text = parts.compose_html(template, ("</script><b>&", '"quoted"'))
    assert text.count("</script>") == 1
    assert r"\u003c/script\u003e\u003cb\u003e\u0026" in text
    assert "span.textContent = line" in text
    assert "innerHTML" not in text
    assert text.index("<base ") == text.index("<head>") + len("<head>")
    assert template.parent.as_uri() + "/" in text
    assert text.index("<script>") < text.index("</body>")


def test_chrome_lookup(tmp_path, monkeypatch):
    chrome = fake_chrome(tmp_path)
    original = Path.is_file
    monkeypatch.setattr(
        Path, "is_file", lambda p: False if str(p).startswith("/Applications/") else original(p)
    )
    monkeypatch.setattr(parts.shutil, "which", lambda _: None)
    monkeypatch.setenv("YAP_STUDIO_CHROME", str(chrome))
    assert parts.find_chrome() == str(chrome)
    monkeypatch.setenv("YAP_STUDIO_CHROME", str(tmp_path / "missing"))
    with pytest.raises(parts.RenderError, match="set YAP_STUDIO_CHROME"):
        parts.find_chrome()
    monkeypatch.delenv("YAP_STUDIO_CHROME")
    monkeypatch.setattr(
        parts.shutil, "which", lambda name: str(chrome) if name == "chromium" else None
    )
    assert parts.find_chrome() == str(chrome)
    monkeypatch.setattr(parts.shutil, "which", lambda _: None)
    with pytest.raises(parts.RenderError):
        parts.find_chrome()


def test_cache_and_fake_render(cover, monkeypatch, tmp_path):
    monkeypatch.setenv("YAP_STUDIO_CHROME", str(fake_chrome(tmp_path)))
    loaded = parts.load_parts(cover)
    look = loaded.looks[0]
    lines = loaded.words[0].lines
    root = tmp_path / "data"
    output = parts.render_parts(look, lines, root)
    assert parts.png_size(output) == (1080, 1920)
    expected = parts.cache_key(look.template.read_bytes(), look.id, lines, look.template)
    assert output == root / "cover-parts" / f"{expected}.png"
    stamp = output.stat().st_mtime_ns
    monkeypatch.setenv("YAP_STUDIO_CHROME", "missing")
    assert parts.render_parts(look, lines, root).stat().st_mtime_ns == stamp
    assert expected != parts.cache_key(
        look.template.read_bytes() + b" ", look.id, lines, look.template
    )
    assert expected != parts.cache_key(look.template.read_bytes(), "b", lines, look.template)
    assert expected != parts.cache_key(
        look.template.read_bytes(), look.id, ("Different",), look.template
    )


def test_cache_key_includes_resolved_template_path(tmp_path):
    templates = [tmp_path / project / "look.html" for project in ("first", "second")]
    for template in templates:
        template.parent.mkdir()
        template.write_text('<h1 data-cover-words>Headline</h1><img src="local.png">')
    first, second = templates
    key = parts.cache_key(first.read_bytes(), "a", ("Same words",), first)
    assert key != parts.cache_key(second.read_bytes(), "a", ("Same words",), second)
    assert key == parts.cache_key(
        first.read_bytes(), "a", ("Same words",), first.parent / ".." / "first" / first.name
    )


def test_same_key_waits_and_global_limit(cover, tmp_path, monkeypatch):
    loaded = parts.load_parts(cover)
    look = loaded.looks[0]
    mutex = threading.Lock()
    both_started = threading.Event()
    release = threading.Event()
    calls = active = maximum = 0

    def run(argv, **kwargs):
        nonlocal calls, active, maximum
        assert kwargs["timeout"] == 60
        with mutex:
            calls += 1
            active += 1
            maximum = max(maximum, active)
            if calls == 2:
                both_started.set()
        assert release.wait(5)
        output = Path(next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--screenshot=")))
        write_png(output)
        with mutex:
            active -= 1
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(parts, "find_chrome", lambda: "fake")
    monkeypatch.setattr(parts.subprocess, "run", run)
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [
            pool.submit(parts.render_parts, look, (word,), tmp_path / "cache")
            for word in ("Same", "Same", "Other", "Third", "Fourth")
        ]
        try:
            assert both_started.wait(5)
            assert active == 2
        finally:
            release.set()
        results = [job.result() for job in jobs]
    assert results[0] == results[1]
    assert calls == 4
    assert maximum == 2


@pytest.mark.parametrize("failure", ["exit", "size", "png", "timeout"])
def test_render_failures(cover, tmp_path, monkeypatch, failure):
    def run(argv, **kwargs):
        if failure == "timeout":
            raise parts.subprocess.TimeoutExpired(argv, 60)
        output = Path(next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--screenshot=")))
        if failure == "png":
            output.write_bytes(b"not a PNG")
        else:
            write_png(output, width=10)
        return type("Result", (), {"returncode": int(failure == "exit")})()

    monkeypatch.setattr(parts, "find_chrome", lambda: "fake")
    monkeypatch.setattr(parts.subprocess, "run", run)
    with pytest.raises(parts.RenderError):
        parts.render_parts(parts.load_parts(cover).looks[0], ("Words",), tmp_path / "data")
    assert not list((tmp_path / "data" / "cover-parts").glob("*.png"))


def test_jpeg_feed_uses_probe(cover, monkeypatch):
    data = sidecar(cover)
    feed = cover.parent / "feed.jpg"
    feed.write_bytes(b"synthetic probe fixture")
    data["feed"][0]["image"] = str(feed)
    cover.with_suffix(".parts.json").write_text(json.dumps(data))
    monkeypatch.setattr(
        parts.ffmpeg, "probe", lambda *a, **k: type("Info", (), {"width": 400, "height": 600})()
    )
    assert parts.load_parts(cover).feed[0].image == feed


def test_invalid_template_markup_and_symlink_loop_are_validation_errors(cover):
    template = cover.parent / "look.html"
    template.write_text('<h1 data-cover-words')
    with pytest.raises(ValidationError):
        parts.load_parts(cover)
    template.unlink()
    template.symlink_to(template.name)
    with pytest.raises(ValidationError):
        parts.load_parts(cover)


def test_maximum_entry_counts(cover):
    target = cover.with_suffix(".parts.json")
    data = json.loads(target.read_text())
    data["looks"] = [{**data["looks"][0], "id": f"look-{i}"} for i in range(40)]
    data["words"] = [{"id": f"w{i}", "lines": ["Headline"]} for i in range(80)]
    data["feed"] *= 6
    target.write_text(json.dumps(data))
    loaded = parts.load_parts(cover)
    assert len(loaded.looks) == 40 and len(loaded.words) == 80 and len(loaded.feed) == 6


@pytest.mark.parametrize("font_failure", [False, True])
@pytest.mark.parametrize("scenario,width,wrap_above,height,width_limit,max_size", [
    ("short", 200, 1000, None, None, 100),
    ("wide", 1200, 1000, None, None, 80),
    ("wrapped", 200, 80, None, None, 80),
    ("tall", 200, 1000, 100, None, 50),
    ("custom-width", 800, 1000, None, 500, 62.5),
    ("floor", 10000, 1000, None, None, 24),
])
def test_fit_measures_lines_in_full_width_block(
    tmp_path, scenario, width, wrap_above, height, width_limit, max_size, font_failure,
):
    template = tmp_path / "look.html"
    template.write_text('<html><head><style>h1 {position:absolute; left:0; right:0; '
                        'text-align:center; font-size:100px}</style></head><body>'
                        '<h1 data-cover-words>Short words</h1></body></html>')
    composed = parts.compose_html(template, ("Short", "words"))
    script = composed.split("<script>", 1)[1].split("</script>", 1)[0]
    assert "span.getClientRects().length > 1" in script
    assert "span.getBoundingClientRect().width" in script
    assert "headline.getBoundingClientRect().width" not in script
    assert script.count(r"/^\d+$/") == 2
    assert r"/^\\d+$/" not in script
    config = json.dumps({"width": width, "wrapAbove": wrap_above, "height": height,
                         "widthLimit": width_limit, "fontFailure": font_failure,
                         "maxSize": max_size, "short": scenario == "short"})
    harness = """
import assert from 'node:assert/strict';
const config = CONFIG;
let size = 100;
let fits = 0;
const events = [];
const headline = {
  dataset: {
    ...(config.height === null ? {} : {fitHeight: String(config.height)}),
    ...(config.widthLimit === null ? {} : {fitWidth: String(config.widthLimit)}),
  },
  style: {set fontSize(value) { size = parseFloat(value); }},
  replaceChildren() {}, append() {},
  getBoundingClientRect: () => ({
    get width() { throw new Error('The full-width block must not be measured for width'); },
    height: size * 2,
  }),
};
const document = {
  querySelector: () => headline,
  createElement: () => ({
    getClientRects: () => ({length: size > config.wrapAbove ? 2 : 1}),
    getBoundingClientRect: () => ({width: config.width * size / 100}),
  }),
  fonts: {
    async load(font, text) {
      assert.equal(font, '100px sans-serif');
      assert.equal(text, 'Short words');
      events.push('load');
      if (config.fontFailure) throw new Error('Font unavailable');
    },
    get ready() { events.push('ready'); return Promise.resolve(); },
  },
};
const getComputedStyle = () => ({
  font: '100px sans-serif',
  get fontSize() { fits++; events.push('fit'); return String(size) + 'px'; },
});
""".replace("CONFIG", config)
    checks = """
await finished;
assert.equal(fits, 2, 'Fit immediately and again after fonts load');
assert.deepEqual(events, ['fit', 'load', 'ready', 'fit']);
assert.ok(size >= 24 && size <= config.maxSize);
if (config.short) assert.equal(size, 100, 'Short words retain the template font size');
"""
    result = subprocess.run(["node", "--input-type=module"],
                            input=harness + "\nconst finished = " + script + checks,
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("env_dir", "root"), [(None, Path("data")), ("./data", None)])
def test_render_parts_with_relative_data_dir(cover, monkeypatch, tmp_path, env_dir, root):
    monkeypatch.setenv("YAP_STUDIO_CHROME", str(fake_chrome(tmp_path)))
    if env_dir is None:
        monkeypatch.delenv("YAP_STUDIO_DATA_DIR", raising=False)
    else:
        monkeypatch.setenv("YAP_STUDIO_DATA_DIR", env_dir)
    monkeypatch.chdir(tmp_path)
    loaded = parts.load_parts(cover)
    output = parts.render_parts(loaded.looks[0], loaded.words[0].lines, root)
    assert output.is_absolute()
    assert output.parent == (tmp_path / "data" / "cover-parts").resolve()
    assert parts.png_size(output) == (1080, 1920)


def test_save_choice_and_compose_html_with_relative_paths(cover, monkeypatch, tmp_path):
    monkeypatch.setenv("YAP_STUDIO_CHROME", str(fake_chrome(tmp_path)))
    monkeypatch.chdir(tmp_path)
    loaded = parts.load_parts(cover)
    record = parts.save_choice(
        cover, loaded.looks[0], loaded.words[0].id, loaded.words[0].lines, Path("data")
    )
    parts.validate_choice_record(record)
    png, square = Path(record["png"]), Path(record["square"])
    assert png.is_absolute() and parts.png_size(png) == (1080, 1920)
    assert square.is_absolute() and parts.png_size(square) == (1080, 1080)
    composed = parts.compose_html(Path("look.html"), ("Headline",))
    assert f'<base href="{tmp_path.resolve().as_uri()}/">' in composed


def test_save_choice_never_overwrites_approved_picks(cover, monkeypatch, tmp_path):
    monkeypatch.setenv("YAP_STUDIO_CHROME", str(fake_chrome(tmp_path)))
    root = tmp_path / "data"
    loaded = parts.load_parts(cover)
    look, words = loaded.looks[0], loaded.words[0]

    first = parts.save_choice(cover, look, words.id, words.lines, root)
    first_png, first_square = Path(first["png"]), Path(first["square"])
    first_png_bytes = first_png.read_bytes()
    first_square_bytes = first_square.read_bytes()
    expected_hash = hashlib.sha256(first_png_bytes).hexdigest()[:16]
    assert first_png.name == f"{look.id}--{expected_hash}.png"
    assert first_square.name == f"{look.id}--{expected_hash}-square.png"

    os.utime(first_png, (1_000_000_000, 1_000_000_000))
    os.utime(first_square, (1_000_000_000, 1_000_000_000))
    first_mtimes = (first_png.stat().st_mtime_ns, first_square.stat().st_mtime_ns)
    repeat = parts.save_choice(cover, look, words.id, words.lines, root)
    assert repeat == first
    assert (first_png.stat().st_mtime_ns, first_square.stat().st_mtime_ns) == first_mtimes

    first_square.unlink()
    repaired = parts.save_choice(cover, look, words.id, words.lines, root)
    assert repaired == first
    assert first_png.stat().st_mtime_ns == first_mtimes[0]
    assert first_square.read_bytes() == first_square_bytes

    look.template.write_text(look.template.read_text() + "<!-- revised -->")
    write_png(tmp_path / "render-source.png", fill=b"\x40")
    second = parts.save_choice(cover, look, words.id, words.lines, root)
    second_png, second_square = Path(second["png"]), Path(second["square"])
    assert second_png != first_png and second_square != first_square
    assert first_png.read_bytes() == first_png_bytes
    assert first_square.read_bytes() == first_square_bytes
    assert parts.png_size(second_png) == (1080, 1920)
    assert parts.png_size(second_square) == (1080, 1080)
    assert second_png.read_bytes() != first_png_bytes
    assert second_square.read_bytes() != first_square_bytes
