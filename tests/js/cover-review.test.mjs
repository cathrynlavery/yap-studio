import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import * as timeline from '../../src/yap_studio/review/static/timeline.mjs';
import {tilePercent} from '../../src/yap_studio/review/static/cover-parts.mjs';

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

test('cover mode hides player controls, uses cover wording, opens compose on tap with pin, and renders numbered markers', async () => {
  const staticRoot = new URL('../../src/yap_studio/review/static/', import.meta.url);
  const html = readFileSync(new URL('index.html', staticRoot), 'utf8');
  const css = readFileSync(new URL('app.css', staticRoot), 'utf8');
  const appSource = readFileSync(new URL('app.mjs', staticRoot), 'utf8');

  class Node {
    constructor(tag = 'div', attributes = '') {
      this.tagName = tag.toUpperCase();
      this.hidden = /\bhidden\b/u.test(attributes);
      this.disabled = /\bdisabled\b/u.test(attributes);
      this.value = '';
      this.textContent = '';
      this.dataset = {};
      this.options = [];
      this.children = [];
      this.listeners = {};
      this.style = {
        values: {},
        setProperty(key, value) { this.values[key] = value; },
        removeProperty(key) { delete this.values[key]; },
      };
      const classes = new Set();
      this.classList = {
        add: (name) => classes.add(name),
        remove: (name) => classes.delete(name),
        toggle: (name, force) => (force === undefined
          ? (classes.has(name) ? classes.delete(name) : classes.add(name))
          : (force ? classes.add(name) : classes.delete(name))),
        contains: (name) => classes.has(name),
      };
    }
    addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
    async emit(type, event = {}) {
      for (const fn of this.listeners[type] ?? []) {
        await fn({target: this, preventDefault() {}, stopPropagation() {}, ...event});
      }
    }
    setAttribute(name, value) { this[name] = value; }
    getAttribute(name) { return name in this ? this[name] : null; }
    removeAttribute(name) { delete this[name]; }
    append(...nodes) {
      this.children.push(...nodes);
      for (const node of nodes) node.parent = this;
    }
    replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
    insertBefore(node, before) {
      const index = this.children.indexOf(before);
      if (index < 0) this.append(node);
      else { this.children.splice(index, 0, node); node.parent = this; }
    }
    matches(selector) {
      return selector.startsWith('.') ? this.className?.split(/\s+/).includes(selector.slice(1))
        : selector.startsWith('[data-comment-id="')
          ? `[data-comment-id="${this.dataset.commentId}"]` === selector
          : this.tagName === selector.toUpperCase();
    }
    closest(selector) {
      if (selector.split(',').some((part) => this.matches(part.trim()))) return this;
      return this.parent?.closest(selector) ?? null;
    }
    querySelectorAll(selector) {
      return this.children.flatMap((child) => [
        ...(selector.split(',').some((part) => child.matches(part.trim())) ? [child] : []),
        ...child.querySelectorAll(selector),
      ]);
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
    getBoundingClientRect() { return this.rect ?? {left: 0, top: 0, width: 300, height: 40}; }
    focus() { this.focused = true; }
    scrollIntoView() { this.scrolled = true; }
    setSelectionRange() {}
  }

  const elements = new Map([...html.matchAll(/<([a-z0-9-]+)([^>]*\bid="([^"]+)"[^>]*)>/giu)]
    .map(([, tag, attrs, id]) => [id, new Node(tag, attrs)]));
  const get = (id) => {
    if (!elements.has(id)) elements.set(id, new Node());
    return elements.get(id);
  };
  const wrap = new Node('div');
  wrap.className = 'video-wrap';
  wrap.rect = {left: 20, top: 100, width: 400, height: 600};
  wrap.append(get('video'), get('cover-frame'), get('cover-pins'), get('pin-layer'));
  get('cover-frame').append(get('cover-image'));
  get('pin-layer').append(get('pin-marker'));
  // Letterboxed image inside a 400x600 frame: 1080x1920 image draws at 337.5x600 centered (left 51.25).
  Object.assign(get('cover-image'), {
    rect: {left: 20, top: 100, width: 400, height: 600},
    naturalWidth: 1080,
    naturalHeight: 1920,
  });

  const body = new Node('body');
  const posted = [];
  const state = {
    comments: [
      {id: 'c1', kind: 'fix', target: null, text: 'Bigger title', start_frame: 0, end_frame: null,
        start_s: 0, end_s: null, pin: {x: 0.4, y: 0.3, frame: 0, time_s: 0}},
      {id: 'c2', kind: 'keep', target: null, text: 'General note', start_frame: 0, end_frame: null,
        start_s: 0, end_s: null},
      {id: 'c3', kind: 'fix', target: null, text: 'Handled note', start_frame: 0, end_frame: null,
        start_s: 0, end_s: null, pin: {x: 0.5, y: 0.5, frame: 0, time_s: 0},
        done: {at: '2026-12-10T10:00:00Z', by: 'Editor', note: null}},
      {id: 'c4', kind: 'fix', target: null, text: 'Move badge left', start_frame: 0, end_frame: null,
        start_s: 0, end_s: null, pin: {x: 0.8, y: 0.2, frame: 0, time_s: 0}},
    ],
    decision: {approved: null, scrapped: null, notes_sent: null, previous_approved: false},
    listItems: [
      {number: 1, name: 'option.png', cover: true, status: {state: 'approved'}},
      {number: 2, name: 'option-2.png', cover: true, status: {state: 'approved'}},
    ],
  };

  const doc = {
    title: '',
    body,
    getElementById: get,
    createElement: (tag) => new Node(tag),
    addEventListener() {},
    querySelector: () => new Node(),
    querySelectorAll: () => [],
  };
  const context = vm.createContext({
    ...timeline,
    URL,
    URLSearchParams,
    Element: Node,
    location: new URL('http://review.test/v/1/?t=cover-token#list=abcdefghijklmnopqrstuvwxyz_-12'),
    history: {replaceState() {}},
    document: doc,
    window: {addEventListener() {}},
    setInterval() {},
    setTimeout() { return 1; },
    clearTimeout() {},
    fetch: async (route, options = {}) => {
      if (route === '../../api/list') {
        return {ok: true, status: 200, json: async () => ({videos: state.listItems, list: '?t=list'})};
      }
      if (options.method === 'POST' && route.startsWith('api/comments')) {
        const bodyData = JSON.parse(options.body);
        posted.push(bodyData);
        const created = {
          id: `c${state.comments.length + 1}`,
          kind: bodyData.kind,
          target: bodyData.target ?? null,
          text: bodyData.text,
          start_frame: bodyData.start_frame ?? null,
          end_frame: null,
          start_s: bodyData.start_s ?? 0,
          end_s: null,
          ...(bodyData.pin ? {pin: {...bodyData.pin, time_s: 0}} : {}),
        };
        state.comments.push(created);
        return {ok: true, status: 201, json: async () => created};
      }
      if (options.method === 'POST' && route === 'api/approve') {
        state.decision = {...state.decision, approved: {reviewer: 'Cat'}};
        return {ok: true, status: 200, json: async () => ({decision: state.decision})};
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          cover: {mockups: [{label: 'Feed 1', url: 'api/cover-mockup?view=feed-1'}]},
          media: {name: 'option.png', sha256: 'cover-sha', duration_s: 0.04, cfr: true, fps: '25/1'},
          comments: state.comments,
          previous: null,
          text: 'Feedback on option.png (cover)\n',
          decision: state.decision,
        }),
      };
    },
  });
  const runnable = appSource
    .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/u, '')
    .replace(/start\(\);\s*$/u, 'globalThis.page = {start, submitCompose, openNextVideo};');
  vm.runInContext(runnable, context);
  await context.page.start();

  // Phone frame + no video/speed/frame controls visible state.
  assert.equal(body.classList.contains('cover-review'), true);
  assert.equal(get('cover-frame').hidden, false);
  assert.equal(get('cover-image').hidden, false);
  assert.equal(get('cover-image').alt, 'Cover: option.png');
  for (const id of [
    'video', 'play-pause', 'playback-speed', 'previous-frame', 'next-frame',
    'mark-start', 'mark-end', 'scrubber', 'time-readout', 'shortcut-hint', 'compose-time',
  ]) {
    assert.equal(get(id).hidden, true, `${id} should be hidden in cover mode`);
  }

  // Cover wording everywhere.
  assert.equal(get('review-heading').hidden, false);
  assert.equal(get('review-heading').textContent, 'Review this cover');
  assert.match(doc.title, /Review this cover/);
  assert.match(doc.title, /option\.png/);
  assert.equal(get('media-name').textContent, 'option.png');
  assert.equal(get('media-facts').textContent, 'Cover');
  assert.equal(get('file-approve').textContent, 'Approve this cover');
  assert.equal(get('file-scrap').textContent, 'Scrap this cover');
  assert.equal(get('file-undo').textContent, 'Undo cover approval');
  assert.equal(get('file-unscrap').textContent, 'Undo cover scrap');
  assert.equal(get('all-videos').textContent, 'Back to list');
  assert.equal(get('compose-pin-text').textContent, 'Tap the cover to pin a spot (optional).');
  assert.match(css, /\.cover-frame\s*\{[^}]*aspect-ratio:\s*9\s*\/\s*16/u);
  assert.doesNotMatch(css, /\.cover-review\s+\.compose-pin/u);

  // Numbered markers render for open pinned notes only (1 and 2; done c3 and general c2 skipped).
  const markers = get('cover-pins').children;
  assert.equal(get('cover-pins').hidden, false);
  assert.equal(markers.length, 2);
  assert.deepEqual(markers.map((node) => node.textContent), ['1', '2']);
  assert.deepEqual(markers.map((node) => node['aria-label']), ['Note 1 pin', 'Note 2 pin']);
  assert.equal(markers[0].dataset.commentId, 'c1');
  assert.equal(markers[1].dataset.commentId, 'c4');
  // Marker 1 sits at x=0.4, y=0.3 inside pictureRect (left=51.25, top=100, w=337.5, h=600) relative to wrap (20, 100).
  assert.equal(markers[0].style.values['--pin-left'], `${(51.25 + 0.4 * 337.5) - 20}px`);
  assert.equal(markers[0].style.values['--pin-top'], `${(100 + 0.3 * 600) - 100}px`);

  // Comment rows show matching pin numbers or General, and never 0:00.0.
  const rows = get('comment-list').children;
  assert.equal(rows.length, 3);
  assert.deepEqual(rows.map((row) => row.children[0].children[0].textContent), ['1', 'General', '2']);
  assert.equal(rows.some((row) => row.children[0].children[0].textContent.includes('0:00.0')), false);

  // Clicking marker 2 selects its comment row.
  await markers[1].emit('click');
  assert.equal(get('comment-list').children[2].className.includes('selected'), true);
  assert.equal(get('cover-pins').children[1]['aria-pressed'], 'true');

  // Tapping outside the picture rect (in pillarbox bar at clientX=25) does not open compose.
  await get('cover-image').emit('click', {clientX: 25, clientY: 300});
  assert.equal(get('compose').hidden, true);

  // Tapping inside the cover image opens compose with a pin at that spot and draft number 3.
  const tapX = 51.25 + 0.4 * 337.5;
  const tapY = 100 + 0.3 * 600;
  await get('cover-image').emit('click', {clientX: tapX, clientY: tapY});
  assert.equal(get('compose').hidden, false);
  assert.equal(get('compose-pin-text').textContent, 'Pinned 40% across, 30% down');
  assert.equal(get('compose-pin-remove').hidden, false);
  assert.equal(get('pin-layer').hidden, false);
  assert.equal(get('pin-marker').textContent, '3');
  assert.equal(get('pin-marker').classList.contains('cover-pin-draft'), true);

  // Remove pin clears the draft pin and restores the cover hint.
  await get('compose-pin-remove').emit('click');
  assert.equal(get('compose-pin-remove').hidden, true);
  assert.equal(get('compose-pin-text').textContent, 'Tap the cover to pin a spot (optional).');
  assert.equal(get('pin-layer').hidden, true);

  // Tapping the cover again places a new draft pin and saving sends frame 0 pin body.
  await get('cover-image').emit('click', {clientX: tapX, clientY: tapY});
  get('compose-text').value = 'Tighter crop';
  await context.page.submitCompose();
  assert.equal(posted.length, 1);
  assert.deepEqual(posted[0], {
    kind: 'fix',
    target: null,
    text: 'Tighter crop',
    start_frame: 0,
    pin: {x: 0.4, y: 0.3, frame: 0},
  });
  assert.equal(get('cover-pins').children.length, 3);
  assert.deepEqual(get('cover-pins').children.map((node) => node.textContent), ['1', '2', '3']);

  // Pressing Comment and saving without a pin stores a general note with no pin field.
  await get('new-comment').emit('click');
  assert.equal(get('compose').hidden, false);
  assert.equal(get('pin-layer').hidden, true);
  get('compose-text').value = 'Overall brighter';
  await context.page.submitCompose();
  assert.equal(posted.length, 2);
  assert.deepEqual(posted[1], {
    kind: 'fix',
    target: null,
    text: 'Overall brighter',
    start_frame: 0,
  });
  assert.equal(get('cover-pins').children.length, 3);

  // Image load repositions markers from the updated image bounding box.
  get('cover-image').rect = {left: 20, top: 100, width: 400, height: 800};
  await get('cover-image').emit('load');
  const resized = timeline.pictureRect(get('cover-image').rect, 1080, 1920);
  assert.equal(get('cover-pins').children[0].style.values['--pin-top'],
    `${resized.top + 0.3 * resized.height - 100}px`);

  // Cover decision and next-item text use cover-accurate wording.
  await get('file-approve').emit('click');
  assert.equal(get('file-decision-status').textContent,
    'Cover approved by Cat. Every cover has a decision. Opening the list…');
  state.listItems = [
    {number: 1, name: 'clip.mp4', cover: false, status: {state: 'approved'}},
    {number: 2, name: 'option.png', cover: true, status: {state: 'approved'}},
  ];
  await context.page.openNextVideo();
  assert.equal(get('file-decision-status').textContent,
    'Cover approved by Cat. Every video and cover has a decision. Opening the list…');
});

test('coverPinNumbers, fileDecisionText and allDecidedText helpers handle covers, videos and mixed lists', () => {
  const numbered = timeline.coverPinNumbers([
    {id: 'c2', start_frame: 0, end_frame: null, pin: {x: 0.2, y: 0.3}},
    {id: 'c1', start_frame: 0, end_frame: null, pin: {x: 0.1, y: 0.1}},
    {id: 'c3', start_frame: 0, end_frame: null},
    {id: 'c4', start_frame: 0, end_frame: null, pin: {x: 0.8, y: 0.8}, done: {by: 'Alex'}},
  ]);
  assert.deepEqual([...numbered.entries()], [['c1', 1], ['c2', 2]]);
  assert.equal(timeline.fileDecisionText({approved: {reviewer: 'Cat'}}, true), 'Cover approved by Cat.');
  assert.equal(timeline.fileDecisionText({scrapped: {reviewer: null}}, true),
    "Cover scrapped. It won't be posted.");
  assert.equal(timeline.fileDecisionText({previous_approved: true}, true),
    'An earlier version of this cover was approved. This cover is not approved yet.');
  assert.equal(timeline.allDecidedText([{cover: true}]), 'Every cover has a decision.');
  assert.equal(timeline.allDecidedText([{cover: false}]), 'Every video has a decision.');
  assert.equal(timeline.allDecidedText([{cover: false}, {cover: true}]),
    'Every video and cover has a decision.');
});

test('cover heading names the video when review.cover.for is present', async () => {
  const staticRoot = new URL('../../src/yap_studio/review/static/', import.meta.url);
  const appSource = readFileSync(new URL('app.mjs', staticRoot), 'utf8');
  class Element {
    constructor() {
      this.value = '';
      this.textContent = '';
      this.children = [];
      this.hidden = false;
      this.classList = {add() {}, remove() {}, toggle() {}, contains: () => false};
    }
    setAttribute() {}
    removeAttribute() {}
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren() { this.children = []; }
    addEventListener() {}
  }
  const nodes = new Map();
  const get = (id) => {
    if (!nodes.has(id)) nodes.set(id, new Element());
    return nodes.get(id);
  };
  const source = appSource
    .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/u, '')
    .replace(/start\(\);\s*$/u, 'globalThis.page = {renderHeader, setReview: (value) => { review = value; }};');
  const context = vm.createContext({
    ...timeline,
    URLSearchParams,
    location: new URL('http://review.test/v/2/?t=cover-token'),
    document: {title: '', getElementById: get, createElement: () => new Element(), body: new Element()},
    window: {addEventListener() {}},
    setInterval() {},
  });
  vm.runInContext(source, context);
  context.page.setReview({
    media: {name: 'v1-option-1-photo.png', sha256: 'c1', duration_s: 0.04, cfr: true},
    cover: {mockups: [], for: {name: 'demo-v1.mp4', sha256: 'v1', version: 'v1'}},
    comments: [],
  });
  context.page.renderHeader();
  assert.equal(get('review-heading').hidden, false);
  assert.equal(get('review-heading').textContent, 'Review this cover for demo-v1.mp4');
});

test('pinned cover note returns with the same pin and ignores saved range', async () => {
  const staticRoot = new URL('../../src/yap_studio/review/static/', import.meta.url);
  const html = readFileSync(new URL('index.html', staticRoot), 'utf8');
  const appSource = readFileSync(new URL('app.mjs', staticRoot), 'utf8');

  class Node {
    constructor(tag = 'div', attributes = '') {
      this.tagName = tag.toUpperCase();
      this.hidden = /\bhidden\b/u.test(attributes);
      this.disabled = /\bdisabled\b/u.test(attributes);
      this.value = '';
      this.textContent = '';
      this.dataset = {};
      this.options = [];
      this.children = [];
      this.listeners = {};
      this.style = {
        values: {},
        setProperty(key, value) { this.values[key] = value; },
        removeProperty(key) { delete this.values[key]; },
      };
      const classes = new Set();
      this.classList = {
        add: (name) => classes.add(name),
        remove: (name) => classes.delete(name),
        toggle: (name, force) => (force === undefined
          ? (classes.has(name) ? classes.delete(name) : classes.add(name))
          : (force ? classes.add(name) : classes.delete(name))),
        contains: (name) => classes.has(name),
      };
    }
    addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
    async emit(type, event = {}) {
      for (const fn of this.listeners[type] ?? []) {
        await fn({target: this, preventDefault() {}, stopPropagation() {}, ...event});
      }
    }
    setAttribute(name, value) { this[name] = value; }
    getAttribute(name) { return name in this ? this[name] : null; }
    removeAttribute(name) { delete this[name]; }
    append(...nodes) {
      this.children.push(...nodes);
      for (const node of nodes) node.parent = this;
    }
    replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
    matches(selector) {
      return selector.startsWith('.') ? this.className?.split(/\s+/).includes(selector.slice(1))
        : this.tagName === selector.toUpperCase();
    }
    closest(selector) {
      if (selector.split(',').some((part) => this.matches(part.trim()))) return this;
      return this.parent?.closest(selector) ?? null;
    }
    querySelectorAll() { return []; }
    querySelector() { return null; }
    getBoundingClientRect() { return this.rect ?? {left: 0, top: 0, width: 300, height: 40}; }
    focus() { this.focused = true; }
    setSelectionRange() {}
  }

  const store = new Map([['yap-review-list', 'abcdefghijklmnopqrstuvwxyz_-12']]);
  const storage = {
    getItem: (key) => (store.has(key) ? store.get(key) : null),
    setItem: (key, value) => { store.set(key, String(value)); },
    removeItem: (key) => { store.delete(key); },
  };

  function openCoverPage() {
    const elements = new Map([...html.matchAll(/<([a-z0-9-]+)([^>]*\bid="([^"]+)"[^>]*)>/giu)]
      .map(([, tag, attrs, id]) => [id, new Node(tag, attrs)]));
    const get = (id) => {
      if (!elements.has(id)) elements.set(id, new Node());
      return elements.get(id);
    };
    const wrap = new Node('div');
    wrap.className = 'video-wrap';
    wrap.rect = {left: 20, top: 100, width: 400, height: 600};
    wrap.append(get('video'), get('cover-frame'), get('cover-pins'), get('pin-layer'));
    get('cover-frame').append(get('cover-image'));
    get('pin-layer').append(get('pin-marker'));
    Object.assign(get('cover-image'), {
      rect: {left: 20, top: 100, width: 400, height: 600},
      naturalWidth: 1080,
      naturalHeight: 1920,
    });
    const posted = [];
    const context = vm.createContext({
      ...timeline,
      URL,
      URLSearchParams,
      Element: Node,
      location: new URL('http://review.test/v/1/?t=cover-token'),
      sessionStorage: storage,
      history: {replaceState() {}},
      document: {
        title: '',
        body: new Node('body'),
        getElementById: get,
        createElement: (tag) => new Node(tag),
        addEventListener() {},
        querySelector: () => new Node(),
        querySelectorAll: () => [],
      },
      window: {addEventListener() {}},
      setInterval() {},
      setTimeout() { return 1; },
      clearTimeout() {},
      fetch: async (route, options = {}) => {
        if (options.method === 'POST' && route.startsWith('api/comments')) {
          const bodyData = JSON.parse(options.body);
          posted.push(bodyData);
          return {ok: true, status: 201, json: async () => ({id: 'c1', ...bodyData, end_frame: null, start_s: 0, end_s: null})};
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({
            cover: {mockups: []},
            media: {name: 'option.png', sha256: 'cover-sha', duration_s: 0.04, cfr: true, fps: '25/1'},
            comments: [],
            previous: null,
            text: '',
            decision: {approved: null, scrapped: null, notes_sent: null},
          }),
        };
      },
    });
    const runnable = appSource
      .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/u, '')
      .replace(/start\(\);\s*$/u, 'globalThis.page = {start, submitCompose, selection: () => selection};');
    vm.runInContext(runnable, context);
    return {page: context.page, get, posted};
  }

  const tapX = 51.25 + 0.4 * 337.5;
  const tapY = 100 + 0.3 * 600;
  const first = openCoverPage();
  await first.page.start();
  await first.get('cover-image').emit('click', {clientX: tapX, clientY: tapY});
  first.get('compose-text').value = 'Move badge higher';
  await first.get('all-videos').emit('click');

  const saved = JSON.parse(storage.getItem('yap-review-draft:/v/1/'));
  assert.deepEqual(saved.pin, {x: 0.4, y: 0.3});
  assert.equal(saved.selection, null);
  assert.equal('frame' in saved, false);
  assert.equal('time' in saved, false);

  // Even if a stored cover draft carried a range, cover restore ignores it while keeping the pin.
  storage.setItem('yap-review-draft:/v/1/', JSON.stringify({...saved, selection: {inFrame: 0, outFrame: 1}}));

  const returned = openCoverPage();
  await returned.page.start();
  assert.equal(returned.get('compose').hidden, false);
  assert.equal(returned.get('compose-text').value, 'Move badge higher');
  assert.equal(returned.get('compose-pin-text').textContent, 'Pinned 40% across, 30% down');
  assert.equal(returned.get('compose-pin-remove').hidden, false);
  assert.equal(returned.get('pin-layer').hidden, false);
  assert.equal(returned.get('pin-marker').classList.contains('cover-pin-draft'), true);
  assert.equal(returned.get('pin-marker').textContent, '1');
  assert.equal(returned.get('pin-marker').style.values['--pin-left'], `${tapX - 20}px`);
  assert.equal(returned.get('pin-marker').style.values['--pin-top'], `${tapY - 100}px`);
  assert.equal(returned.page.selection(), null);
  assert.equal(returned.get('selection-readout').hidden, true);

  await returned.page.submitCompose();
  assert.deepEqual(returned.posted[0], {
    kind: 'fix',
    target: null,
    text: 'Move badge higher',
    start_frame: 0,
    pin: {x: 0.4, y: 0.3, frame: 0},
  });
});

test('renderCover shows library Discover strip with cover overlay when no mixer or mockups', () => {
  const staticRoot = new URL('../../src/yap_studio/review/static/', import.meta.url);
  const css = readFileSync(new URL('app.css', staticRoot), 'utf8');
  class Element {
    constructor(tag = 'div') {
      this.tagName = tag.toUpperCase();
      this.value = '';
      this.textContent = '';
      this.children = [];
      this.style = {};
      const classes = new Set();
      this.classList = {
        add: (name) => classes.add(name),
        remove: (name) => classes.delete(name),
        contains: (name) => classes.has(name),
      };
    }
    setAttribute(name, value) { this[name] = value; }
    removeAttribute(name) { delete this[name]; }
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(...nodes) { this.children = [...nodes]; }
  }
  const nodes = new Map();
  const get = (id) => {
    if (!nodes.has(id)) nodes.set(id, new Element());
    return nodes.get(id);
  };
  let mixerMounts = 0;
  const source = readFileSync(new URL('app.mjs', staticRoot), 'utf8')
    .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/u, '')
    .replace(/start\(\);\s*$/u, 'globalThis.page = {renderReview, setOffline};');
  const context = vm.createContext({
    ...timeline, tilePercent, URLSearchParams,
    location: new URL('http://review.test/?t=cover-token&version=2'),
    document: {getElementById: get, createElement: (tag) => new Element(tag), body: new Element('body')},
    window: {addEventListener() {}}, setInterval() {},
    mountCoverParts: () => {
      mixerMounts += 1;
      return {freeze() {}, dispose() {}};
    },
  });
  vm.runInContext(source, context);
  vm.runInContext(`
    closeCaptionFix = clearPlayerDeadlines = beginPlayerLoad = showStatus = renderHeader =
      renderPrevious = renderMarkers = renderComments = renderVersions = renderThreads =
      renderSendBar = renderRemoved = renderTaste = renderVoiceFixes = renderFindings =
      loadPendingNotes = schedulePoll = updateTimeline = renderPin = renderPlayerRecovery =
      updateComposeSubmit = updateTasteControls = updateVoiceFixControls = updateAskControls =
      renderDecision = () => {};
    notesLocked = () => false;
  `, context);

  const feed = [
    {url: 'api/cover-feed?i=0', tile: [103, 209, 203, 343], width: 306, height: 640},
    {url: 'api/cover-feed?i=1', tile: [103, 209, 203, 343], width: 306, height: 640},
    {url: 'api/cover-feed?i=2', tile: [103, 209, 203, 343], width: 306, height: 640},
  ];
  const flatLibraryCover = {
    media: {name: 'option.png', sha256: 'cover-1', cfr: false},
    series: {current: 2},
    cover: {mockups: [], feed},
  };
  context.page.renderReview(flatLibraryCover);
  assert.equal(get('cover-feed').hidden, false);
  const items = get('cover-mockups').children;
  assert.equal(items.length, 3);
  for (const [index, figure] of items.entries()) {
    assert.equal(figure.tagName, 'FIGURE');
    const [frame, caption] = figure.children;
    assert.equal(frame.tagName, 'DIV');
    assert.equal(frame.className, 'cover-parts-feed');
    const [background, overlay] = frame.children;
    assert.equal(background.tagName, 'IMG');
    assert.equal(background.src, `api/cover-feed?i=${index}&version=2&t=cover-token`);
    assert.equal(background.alt, `Discover ${index + 1} feed`);
    assert.equal(background.loading, 'lazy');
    assert.equal(background.width, 306);
    assert.equal(background.height, 640);
    assert.equal(overlay.tagName, 'IMG');
    assert.equal(overlay.className, 'cover-parts-tile');
    assert.equal(overlay.src, 'media?version=2&t=cover-token');
    assert.deepEqual(overlay.style, tilePercent(feed[index]));
    assert.equal(caption.tagName, 'FIGCAPTION');
    assert.equal(caption.textContent, `Discover ${index + 1}`);
  }

  // Own mockups win over library feed if both were ever present.
  context.page.renderReview({
    ...flatLibraryCover,
    media: {name: 'option.png', sha256: 'cover-2', cfr: false},
    cover: {mockups: [{label: 'Feed 1', url: 'api/cover-mockup?view=feed-1'}], feed},
  });
  assert.equal(get('cover-feed').hidden, false);
  assert.equal(get('cover-mockups').children.length, 1);
  assert.equal(get('cover-mockups').children[0].tagName, 'A');

  // Mixer hides the flat "In your feed" strip.
  context.page.renderReview({
    ...flatLibraryCover,
    media: {name: 'option.png', sha256: 'cover-3', cfr: false},
    cover: {mockups: [], parts: {looks: [], words: [], feed}, feed},
  });
  assert.equal(mixerMounts, 1);
  assert.equal(get('cover-feed').hidden, true);
  assert.equal(get('cover-mockups').children.length, 0);

  // Offline flat cover hides uncached library feed until reconnected.
  context.page.setOffline(true);
  context.page.renderReview({
    ...flatLibraryCover,
    media: {name: 'option.png', sha256: 'cover-4', cfr: false},
  });
  assert.equal(get('cover-feed').hidden, true);
  assert.equal(get('cover-mockups').children.length, 0);
  context.page.setOffline(false);
  assert.equal(get('cover-feed').hidden, false);
  assert.equal(get('cover-mockups').children.length, 3);

  // Leaving cover mode clears the strip.
  context.page.renderReview({
    media: {name: 'edit.mp4', sha256: 'video', cfr: true, fps: '30/1'},
    series: {current: 1},
    cover: null,
  });
  assert.equal(get('cover-feed').hidden, true);
  assert.equal(get('cover-mockups').children.length, 0);

  // Mockup 96px thumbnail style is scoped to mockup links so it does not leak onto feed tiles.
  assert.match(css, /\.cover-mockups\s+a\s+img\b/u);
  assert.doesNotMatch(css, /\.cover-mockups\s+img\b/u);
  assert.match(css, /\.cover-mockups\s+figure\s*\{[^}]*flex:\s*0\s+0\s+/u);
});
