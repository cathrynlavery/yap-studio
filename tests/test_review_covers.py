"""Cover discovery boundaries, folder labels and still-image page behavior."""

import base64
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from yap_studio import ffmpeg
from yap_studio.cli import _prepare_review, _review_media_paths
from yap_studio.errors import InputError
from yap_studio.review.covers_view import cover_group_name, cover_mockups
from yap_studio.taste.covers import is_cover

# Minimal valid lossless VP8L WebP fallback when neither ffmpeg nor cwebp can encode WebP.
_MINIMAL_WEBP = base64.b64decode("UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQ//73v/+BiOh/AAA=")


def _make_cover_image(path: Path, color: str) -> None:
    if path.suffix.lower() == ".webp":
        encoders = ffmpeg.run(["ffmpeg", "-encoders"], timeout_s=10).stdout
        encoder = next(
            (
                name
                for name in ("libwebp", "webp", "libwebp_anim")
                if re.search(rf"^\s*V\S*\s+{name}\s", encoders, re.MULTILINE)
            ),
            None,
        )
        if encoder:
            ffmpeg.run(
                [
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=108x192",
                    "-frames:v", "1", "-c:v", encoder, str(path),
                ],
                timeout_s=30,
            )
            return
        if shutil.which("cwebp") is not None:
            temp_png = path.with_suffix(".tmp.png")
            ffmpeg.run(
                [
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=108x192",
                    "-frames:v", "1", str(temp_png),
                ],
                timeout_s=30,
            )
            subprocess.run(
                ["cwebp", "-quiet", str(temp_png), "-o", str(path)],
                stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=30,
            )
            temp_png.unlink()
            return
        path.write_bytes(_MINIMAL_WEBP)
        return
    ffmpeg.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=108x192",
            "-frames:v", "1", str(path),
        ],
        timeout_s=30,
    )


def test_review_cli_accepts_all_cover_image_formats_and_keeps_dir_expansion_video_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    covers = []
    for name, color in (
        ("one.png", "red"), ("two.jpg", "green"), ("three.jpeg", "blue"), ("four.webp", "yellow"),
    ):
        target = tmp_path / name
        _make_cover_image(target, color)
        covers.append(target)

    args = SimpleNamespace(
        allow_host=[], public_base=None, versions=False,
        media=[str(path) for path in covers], reviewer=None,
    )
    _, videos, _ = _prepare_review(args)
    assert [video.media.name for video in videos] == [path.name for path in covers]
    assert all(is_cover(video.media.path) for video in videos)
    assert all(video.media.width and video.media.height for video in videos)

    # Directory expansion stays video-only so feed mockups beside covers never become review items.
    with pytest.raises(InputError, match="no video files"):
        _review_media_paths([str(tmp_path)])
    clip = tmp_path / "clip.mp4"
    ffmpeg.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip),
        ],
        timeout_s=30,
    )
    assert _review_media_paths([str(tmp_path)]) == [clip.resolve()]


def test_mockups_follow_view_directory_and_extension_order(tmp_path):
    cover = tmp_path / "option.webp"
    feed = tmp_path / "feed-mockups"
    feed.mkdir()
    for directory, name in (
        (tmp_path, "option-feed-1.png"), (feed, "option-feed-1.jpeg"),
        (feed, "option-feed-1.jpg"), (feed, "option-feed-2.png"),
        (tmp_path, "option-feed-2.jpg"), (tmp_path, "option-feed-3.jpeg"),
        (tmp_path, "option-grid.jpg"), (feed, "option-grid.png"),
        (feed, "other-feed-1.png"), (feed, "option-feed-4.png"),
    ):
        (directory / name).touch()
    assert cover_mockups(cover) == [
        ("feed-1", "Feed 1", feed / "option-feed-1.jpg"),
        ("feed-2", "Feed 2", feed / "option-feed-2.png"),
        ("feed-3", "Feed 3", tmp_path / "option-feed-3.jpeg"),
        ("grid", "Profile grid", feed / "option-grid.png"),
    ]


def test_mockups_ignore_directories_external_links_and_broken_links(tmp_path):
    folder = tmp_path / "covers"
    folder.mkdir()
    feed = folder / "feed-mockups"
    feed.mkdir()
    outside = tmp_path / "private.png"
    outside.touch()
    (feed / "option-feed-1.png").symlink_to(outside)
    (folder / "option-feed-1.jpg").touch()
    (feed / "option-feed-2.png").mkdir()
    (feed / "option-feed-3.jpg").symlink_to(folder / "missing.jpg")
    (feed / "option-grid.png").symlink_to("option-grid.png")
    assert cover_mockups(folder / "option.png") == [
        ("feed-1", "Feed 1", folder / "option-feed-1.jpg"),
    ]


def test_mockups_refuse_escaping_feed_directory_symlink(tmp_path):
    folder = tmp_path / "covers"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "option-feed-1.png").touch()
    (folder / "feed-mockups").symlink_to(outside, target_is_directory=True)
    assert cover_mockups(folder / "option.png") == []


@pytest.mark.parametrize(("directory", "expected"), [
    ("episode/covers", "episode"), ("episode/feed-mockups", "episode"),
    ("episode/covers/feed-mockups", "episode"), ("episode/options", "options"),
])
def test_cover_group_labels(directory, expected):
    assert cover_group_name(Path(directory)) == expected


def test_cover_page_uses_token_links_and_untimed_notes():
    from test_review_js import run_node

    result = run_node("--input-type=module", "-e", r"""
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import * as timeline from './src/yap_studio/review/static/timeline.mjs';
class Element {
  constructor() { this.value = ''; this.children = []; this.classList = {add() {}}; }
  setAttribute(name, value) { this[name] = value; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren() { this.children = []; }
}
const nodes = new Map();
const get = (id) => { if (!nodes.has(id)) nodes.set(id, new Element()); return nodes.get(id); };
const source = readFileSync('src/yap_studio/review/static/app.mjs', 'utf8')
  .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/, '')
  .replace(/start\(\);\s*$/, 'globalThis.page = {renderCover, submitCompose};');
const context = vm.createContext({...timeline, URLSearchParams,
  location: new URL('http://localhost/v/2/?t=cover-token'),
  document: {getElementById: get, createElement: () => new Element(), body: new Element()},
  window: {addEventListener() {}}, setInterval() {},
});
vm.runInContext(source, context);
vm.runInContext(`
  review = {cover: {mockups: [{label: 'Feed 1', url: 'api/cover-mockup?view=feed-1'}]},
    media: {name: 'option.png'}};
  displayedTime = 99;
  selection = {inTime: 1, outTime: 2};
  updateComposeSubmit = renderSendBar = renderVersions = closeCompose = clearSelection = () => {};
  postNote = async (fields) => { globalThis.sent = fields; return null; };
`, context);
context.page.renderCover();
assert.equal(get('video').hidden, true);
assert.equal(get('video').src, undefined);
assert.equal(get('cover-image').src, 'media?t=cover-token');
assert.equal(get('cover-image').hidden, false);
const link = get('cover-mockups').children[0];
assert.equal(link.href, 'api/cover-mockup?view=feed-1&t=cover-token');
assert.equal(link.children[0].src, link.href);
assert.equal(link.target, '_blank');
assert.equal(link.rel, 'noopener');
get('compose-text').value = 'Bigger title';
await context.page.submitCompose();
assert.equal(context.sent.start_s, 0);
assert.equal(context.sent.end_s, undefined);
vm.runInContext("fps = parseFps('25/1'); selection = null;", context);
await context.page.submitCompose();
assert.equal(context.sent.start_frame, 0);
assert.equal(context.sent.start_s, undefined);
assert.equal(context.sent.end_frame, undefined);
""")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("change", [
    {"look": "../a"}, {"look_label": ""}, {"look_label": "x" * 81},
    {"words": False}, {"lines": []}, {"lines": ["has\ncontrol"]},
    {"png": "relative.png"}, {"square": None}, {"extra": True},
])
def test_saved_cover_choice_validation(tmp_path, change):
    import json

    from yap_studio.errors import ValidationError
    from yap_studio.review.store import ReviewStore

    store = ReviewStore(tmp_path / "data")
    sha = "a" * 64
    choice = {"look": "a", "look_label": "Plain", "words": None, "lines": ["Headline"],
              "png": str(tmp_path / "pick.png"), "square": str(tmp_path / "pick-square.png")}
    with pytest.raises(ValidationError):
        store.approve_media(sha, cover_choice={**choice, **change})
    assert store.decision(sha)["approved"] is None
    store.approve_media(sha, cover_choice=choice)
    assert ReviewStore(store.root).decision(sha)["approved"]["cover_choice"] == choice
    target = store.root / "decisions" / f"{sha}.json"
    data = json.loads(target.read_text())
    data["approved"]["cover_choice"].update(change)
    target.write_text(json.dumps(data))
    with pytest.raises(InputError):
        ReviewStore(store.root).decision(sha)
