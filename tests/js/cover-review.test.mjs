import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import * as timeline from '../../src/yap_studio/review/static/timeline.mjs';

test('renderReview leaves cover mode when selecting the video version, and can return', () => {
  class Element {
    constructor() {
      this.value = '';
      this.children = [];
      const classes = new Set();
      this.classList = {add: (name) => classes.add(name), remove: (name) => classes.delete(name),
        contains: (name) => classes.has(name)};
    }
    setAttribute(name, value) { this[name] = value; }
    removeAttribute(name) { delete this[name]; }
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren() { this.children = []; }
  }
  const nodes = new Map();
  const get = (id) => {
    if (!nodes.has(id)) nodes.set(id, new Element());
    return nodes.get(id);
  };
  const body = new Element();
  const source = readFileSync(new URL('../../src/yap_studio/review/static/app.mjs', import.meta.url), 'utf8')
    .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/, '')
    .replace(/start\(\);\s*$/, 'globalThis.page = {renderReview};');
  const context = vm.createContext({...timeline, URLSearchParams,
    location: new URL('http://review.test/?t=cover-token&version=2'),
    document: {getElementById: get, createElement: () => new Element(), body},
    window: {addEventListener() {}}, setInterval() {},
  });
  vm.runInContext(source, context);
  vm.runInContext(`
    closeCaptionFix = clearPlayerDeadlines = beginPlayerLoad = showStatus = renderHeader =
      renderPrevious = renderMarkers = renderComments = renderVersions = renderThreads =
      renderSendBar = renderRemoved = renderTaste = renderVoiceFixes = renderFindings =
      loadPendingNotes = schedulePoll = updateTimeline = () => {};
    notesLocked = () => false;
  `, context);
  const cover = {media: {name: 'option.png', sha256: 'cover', cfr: false},
    series: {current: 2}, cover: {mockups: [{label: 'Feed 1', url: 'api/cover-mockup?view=feed-1'}]}};
  const video = {media: {name: 'edit.mp4', sha256: 'video', cfr: true, fps: '30/1'},
    series: {current: 1}, cover: null};
  for (let pass = 0; pass < 2; pass += 1) {
    context.page.renderReview(cover);
    assert.equal(body.classList.contains('cover-review'), true);
    assert.equal(get('video').hidden, true);
    assert.equal(get('cover-image').hidden, false);
    assert.equal(get('cover-image').src, 'media?version=2&t=cover-token');
    assert.equal(get('cover-feed').hidden, false);
    assert.equal(get('cover-mockups').children.length, 1);

    context.page.renderReview(video);
    assert.equal(body.classList.contains('cover-review'), false, 'playback controls become visible');
    assert.equal(get('video').hidden, false);
    assert.equal(get('video').src, 'media?version=1&t=cover-token');
    assert.equal(get('cover-image').hidden, true);
    assert.equal(get('cover-image').src, undefined, 'the cover source is removed');
    assert.equal(get('cover-feed').hidden, true);
    assert.equal(get('cover-mockups').children.length, 0);
  }
});
