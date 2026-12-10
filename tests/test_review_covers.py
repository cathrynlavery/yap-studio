"""Cover discovery boundaries, folder labels and still-image page behavior."""

from pathlib import Path

import pytest

from yap_studio.review.covers_view import cover_group_name, cover_mockups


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
