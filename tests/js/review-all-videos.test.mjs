import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import * as timeline from '../../src/yap_studio/review/static/timeline.mjs';

const staticRoot = new URL('../../src/yap_studio/review/static/', import.meta.url);
const html = readFileSync(new URL('index.html', staticRoot), 'utf8');
const css = readFileSync(new URL('app.css', staticRoot), 'utf8');
const appSource = readFileSync(new URL('app.mjs', staticRoot), 'utf8');
const listSource = readFileSync(new URL('list.mjs', staticRoot), 'utf8');

const LIST_TOKEN = 'abcdefghijklmnopqrstuvwxyz_-12';

class Element {
  constructor(attributes = '') {
    this.hidden = /\bhidden\b/u.test(attributes);
    this.disabled = /\bdisabled\b/u.test(attributes);
    this.value = '';
    this.textContent = '';
    this.dataset = {};
    this.options = [];
    this.children = [];
    this.listeners = {};
    this.style = {setProperty() {}, removeProperty() {}};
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
  addEventListener(type, listener) { (this.listeners[type] ??= []).push(listener); }
  setAttribute(name, value) { this[name] = value; }
  getAttribute(name) { return name in this ? this[name] : null; }
  removeAttribute(name) { delete this[name]; }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  append(...nodes) {
    this.children.push(...nodes);
    for (const node of nodes) node.parent = this;
  }
  insertBefore(node, before) {
    const index = this.children.indexOf(before);
    if (index < 0) this.append(node);
    else { this.children.splice(index, 0, node); node.parent = this; }
  }
  querySelector(selector) {
    for (const child of this.children) {
      if (selector.startsWith('.') && child.className?.split(/\s+/).includes(selector.slice(1))) return child;
      if (selector.startsWith('[data-comment-id="')
        && `[data-comment-id="${child.dataset?.commentId}"]` === selector) return child;
      const found = child.querySelector(selector);
      if (found) return found;
    }
    return null;
  }
  querySelectorAll() { return []; }
  focus() { this.focused = true; }
  pause() { this.paused = true; }
  setSelectionRange() {}
  getBoundingClientRect() { return {left: 0, top: 0, width: 320, height: 180}; }
  click() {
    for (const listener of this.listeners.click ?? []) {
      listener({target: this, preventDefault() {}, stopPropagation() {}});
    }
  }
}

function memoryStorage(initial = {}) {
  const store = new Map(Object.entries(initial));
  return {
    store,
    getItem: (key) => (store.has(key) ? store.get(key) : null),
    setItem: (key, value) => { store.set(key, String(value)); },
    removeItem: (key) => { store.delete(key); },
  };
}

function throwingStorage() {
  const fail = () => { throw new Error('Storage disabled'); };
  return {getItem: fail, setItem: fail, removeItem: fail};
}

function createReviewPage(url, {storage = memoryStorage(), comments = [], sha256 = 'abc', version = null, cfr = true} = {}) {
  const elements = new Map([...html.matchAll(/<[^>]+\bid="([^"]+)"[^>]*>/gu)]
    .map(([tag, id]) => [id, new Element(tag)]));
  const get = (id) => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const replaced = [];
  const requests = [];
  const locationUrl = new URL(url);
  const context = vm.createContext({
    ...timeline,
    URL,
    URLSearchParams,
    location: locationUrl,
    sessionStorage: storage,
    history: {replaceState(_state, _title, next) { replaced.push(next); }},
    document: {
      getElementById: get,
      createElement: () => new Element(),
      addEventListener() {},
      querySelectorAll: () => [],
      body: new Element(),
    },
    window: {addEventListener() {}},
    setInterval() {},
    setTimeout() { return 1; },
    clearTimeout() {},
    fetch: async (route, options = {}) => {
      if (options.method && options.method !== 'GET') {
        const body = options.body ? JSON.parse(options.body) : null;
        requests.push({method: options.method, route, body});
        return {
          ok: true,
          status: options.method === 'POST' ? 201 : 200,
          json: async () => ({id: 'c-saved', ...body}),
        };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          media: {name: 'clip.mp4', duration_s: 12, cfr, ...(cfr ? {fps: '30/1'} : {}), sha256},
          ...(version === null ? {} : {series: {current: version, newest: version, versions: [{number: version}]}}),
          comments,
          previous: null,
          text: '',
          decision: {approved: null, scrapped: null, notes_sent: null},
        }),
      };
    },
  });
  const runnable = appSource
    .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/u, '')
    .replace(
      /start\(\);\s*$/u,
      'globalThis.page = {start, openCompose, openEdit, seekFrame, seekTime, setDraftPin, submitCompose, saveEdit, state: () => ({composeKind, composeTarget, composePin, selection, editState, displayedTime})};',
    );
  vm.runInContext(runnable, context);
  const page = {
    ...context.page,
    state: () => {
      const current = context.page.state();
      return {
        ...current,
        composePin: current.composePin ? {...current.composePin} : null,
        selection: current.selection ? {...current.selection} : null,
      };
    },
  };
  return {page, get, replaced, requests, storage};
}

function runListPage(url, rows) {
  const replaced = [];
  const locationUrl = new URL(url);
  const context = vm.createContext({
    URL,
    URLSearchParams,
    location: locationUrl,
    history: {replaceState(_state, _title, next) { replaced.push(next); }},
    document: {
      addEventListener() {},
      getElementById: () => new Element(),
      createElement: () => new Element(),
      querySelectorAll: (selector) => (selector === '.review-list li, .cover-grid li' ? rows : []),
    },
    refreshWorker: async () => false,
    mountOfflineTools() {},
    openOutbox: async () => null,
    keepSyncing() {},
    offlineUrls: () => ({}),
  });
  const runnable = listSource
    .replace(/^import \{[\s\S]*?\} from '.\/offline.mjs';/mu, '');
  vm.runInContext(runnable, context);
  return {replaced, listItems: () => Array.from(context.listItems())};
}

function makeListRow(href, {details = null} = {}) {
  const classes = new Set();
  const attrs = {};
  const scrolls = [];
  const link = {href: `http://review.test/${href}`, getAttribute: (name) => (name === 'href' ? href : null)};
  return {
    classes,
    attrs,
    scrolls,
    querySelector: (selector) => (selector === 'a' ? link : null),
    closest: (selector) => (selector === 'details' ? details : null),
    classList: {add: (name) => classes.add(name), contains: (name) => classes.has(name)},
    setAttribute: (name, value) => { attrs[name] = value; },
    scrollIntoView: (options) => { scrolls.push({...options}); },
  };
}

test('All videos link sits in header-actions before Copy notes with 44px touch target', () => {
  const actions = html.match(/<div class="header-actions">([\s\S]*?)<\/div>/u)[1];
  assert.match(actions, /<a id="all-videos" class="button-link" hidden>All videos<\/a>/u);
  assert.ok(actions.indexOf('id="all-videos"') < actions.indexOf('id="copy-feedback"'));
  assert.match(css, /#all-videos\s*\{[^}]*min-height:\s*44px[^}]*white-space:\s*nowrap/u);
  assert.match(css, /\.review-here\s*\{[^}]*outline:/u);
});

test('All videos link is shown with list href when a list token exists and hidden without one', async () => {
  const fromHash = createReviewPage(`http://review.test/v/3/?t=vid-tok#list=${LIST_TOKEN}`);
  await fromHash.page.start();
  assert.equal(fromHash.get('all-videos').hidden, false);
  assert.equal(fromHash.get('all-videos').href, `../../?t=${LIST_TOKEN}#from=3`);
  assert.deepEqual(fromHash.replaced, ['/v/3/?t=vid-tok']);
  assert.equal(fromHash.storage.getItem('yap-review-list'), LIST_TOKEN);

  const fromStorage = createReviewPage('http://review.test/v/4/?t=vid-tok', {storage: fromHash.storage});
  await fromStorage.page.start();
  assert.equal(fromStorage.get('all-videos').hidden, false);
  assert.equal(fromStorage.get('all-videos').href, `../../?t=${LIST_TOKEN}#from=4`);

  const noToken = createReviewPage('http://review.test/v/3/?t=vid-tok');
  await noToken.page.start();
  assert.equal(noToken.get('all-videos').hidden, true);
  assert.equal(noToken.get('all-videos').href, undefined);

  const singleFile = createReviewPage('http://review.test/?t=vid-tok', {storage: fromHash.storage});
  await singleFile.page.start();
  assert.equal(singleFile.get('all-videos').hidden, true);
  assert.equal(singleFile.get('all-videos').href, undefined);

  const privateMode = createReviewPage(`http://review.test/v/2/?t=vid-tok#list=${LIST_TOKEN}`,
    {storage: throwingStorage()});
  await privateMode.page.start();
  assert.equal(privateMode.get('all-videos').hidden, false);
  assert.equal(privateMode.get('all-videos').href, `../../?t=${LIST_TOKEN}#from=2`);
});

test('typed compose draft is saved when leaving through All videos and restored once on return', async () => {
  const storage = memoryStorage({'yap-review-list': LIST_TOKEN});
  const first = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage});
  await first.page.start();
  first.page.openCompose();
  first.get('compose-text').value = 'Trim the first two seconds';
  first.get('all-videos').click();

  assert.deepEqual(JSON.parse(storage.getItem('yap-review-draft:/v/3/')), {
    sha256: 'abc',
    version: null,
    mode: 'compose',
    text: 'Trim the first two seconds',
    kind: 'fix',
    target: null,
    pin: null,
    selection: null,
    spelling: {from: '', to: ''},
    frame: 0,
  });
  assert.equal(storage.getItem('yap-review-list'), LIST_TOKEN, 'list token stays for next-undecided flow');

  const otherVideo = createReviewPage('http://review.test/v/4/?t=vid-tok', {storage});
  await otherVideo.page.start();
  assert.equal(otherVideo.get('compose').hidden, true);
  assert.equal(JSON.parse(storage.getItem('yap-review-draft:/v/3/')).text, 'Trim the first two seconds');

  const returned = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage});
  await returned.page.start();
  assert.equal(returned.get('compose').hidden, false);
  assert.equal(returned.get('compose-text').value, 'Trim the first two seconds');
  assert.equal(returned.get('compose-submit').disabled, false);
  assert.equal(storage.getItem('yap-review-draft:/v/3/'), null);

  const reopened = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage});
  await reopened.page.start();
  assert.equal(reopened.get('compose').hidden, true);
  assert.equal(reopened.get('compose-text').value, '');
});

test('an edit in progress is saved on leaving and an empty draft stores nothing', async () => {
  const storage = memoryStorage({'yap-review-list': LIST_TOKEN});
  const empty = createReviewPage('http://review.test/v/5/?t=vid-tok', {storage});
  await empty.page.start();
  empty.page.openCompose();
  empty.get('compose-text').value = '   ';
  empty.get('all-videos').click();
  assert.equal(storage.getItem('yap-review-draft:/v/5/'), null);

  const comment = {id: 'c1', kind: 'fix', target: null, text: 'Old wording', start_frame: 0, end_frame: null};
  const editing = createReviewPage('http://review.test/v/5/?t=vid-tok', {storage, comments: [comment]});
  await editing.page.start();
  const row = editing.get('comment-list').children[0];
  editing.page.openEdit(comment, row);
  const editBox = row.children.at(-1);
  const textarea = editBox.children[2];
  textarea.value = 'Revised wording while editing';
  editing.get('all-videos').click();
  assert.deepEqual(JSON.parse(storage.getItem('yap-review-draft:/v/5/')), {
    sha256: 'abc',
    version: null,
    mode: 'edit',
    text: 'Revised wording while editing',
    kind: 'fix',
    target: null,
    pin: null,
    selection: null,
    spelling: {from: '', to: ''},
    frame: 0,
    commentId: 'c1',
    pinTouched: false,
  });

  const returned = createReviewPage('http://review.test/v/5/?t=vid-tok', {storage, comments: [comment]});
  await returned.page.start();
  assert.equal(returned.get('compose').hidden, true);
  assert.equal(returned.page.state().editState?.id, 'c1');
  assert.equal(returned.page.state().editState?.textarea.value, 'Revised wording while editing');
  assert.ok(returned.get('comment-list').children[0].querySelector('.edit-box'));
  assert.equal(storage.getItem('yap-review-draft:/v/5/'), null);

  // An edit with modified spelling, pin and range restores all of them on the same comment.
  const richComment = {
    id: 'c2',
    kind: 'fix',
    target: 'caption',
    text: 'Original caption note',
    start_frame: 10,
    end_frame: 41,
    pin: {x: 0.2, y: 0.2, frame: 15},
    request: {type: 'spelling', from: 'old', to: 'new'},
  };
  const richEdit = createReviewPage('http://review.test/v/5/?t=vid-tok', {storage, comments: [richComment]});
  await richEdit.page.start();
  richEdit.page.openEdit(richComment, richEdit.get('comment-list').children[0]);
  const activeEdit = richEdit.page.state().editState;
  activeEdit.textarea.value = 'Updated caption note';
  activeEdit.spelling.wrong.value = 'teh';
  activeEdit.spelling.right.value = 'the';
  richEdit.page.setDraftPin({x: 0.8, y: 0.1});
  richEdit.page.seekFrame(120);
  richEdit.get('mark-end').click();
  richEdit.page.seekFrame(60);
  richEdit.get('mark-start').click();
  richEdit.page.seekFrame(75);
  richEdit.get('all-videos').click();

  const richReturned = createReviewPage('http://review.test/v/5/?t=vid-tok', {storage, comments: [richComment]});
  await richReturned.page.start();
  const restored = richReturned.page.state().editState;
  assert.equal(richReturned.get('compose').hidden, true);
  assert.equal(restored?.id, 'c2');
  assert.equal(restored?.textarea.value, 'Updated caption note');
  assert.equal(restored?.spelling.wrong.value, 'teh');
  assert.equal(restored?.spelling.right.value, 'the');
  assert.equal(restored?.spelling.wrong.required, true);
  assert.deepEqual({...restored?.pin}, {x: 0.8, y: 0.1});
  assert.equal(restored?.pinTouched, true);
  assert.equal(restored?.pinText.textContent, 'Pinned 80% across, 10% down');
  assert.deepEqual(richReturned.page.state().selection, {inFrame: 60, outFrame: 120});
  assert.equal(richReturned.get('selection-text').textContent, 'Marked 0:02.0-0:04.0');
  await richReturned.page.saveEdit();
  assert.equal(richReturned.requests.length, 1);
  assert.deepEqual(richReturned.requests[0].body, {
    text: 'Updated caption note',
    request: {type: 'spelling', from: 'teh', to: 'the'},
    start_frame: 60,
    end_frame: 121,
    pin: {x: 0.8, y: 0.1, frame: 75},
  });
});

test('compose draft keeps kind, target, marked range, pin, playhead and spelling across return', async () => {
  const storage = memoryStorage({'yap-review-list': LIST_TOKEN});
  const first = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage});
  await first.page.start();
  first.page.openCompose({pin: {x: 0.4, y: 0.6}});
  first.get('compose-keep').click();
  first.get('compose-target-story').click();
  first.page.seekFrame(30);
  first.get('mark-start').click();
  first.page.seekFrame(90);
  first.get('mark-end').click();
  first.page.seekFrame(60);
  first.get('compose-text').value = 'Keep this beat and framing';
  first.get('all-videos').click();

  const returned = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage});
  await returned.page.start();
  assert.equal(returned.get('compose').hidden, false);
  assert.equal(returned.get('compose-text').value, 'Keep this beat and framing');
  assert.equal(returned.get('compose-keep')['aria-pressed'], 'true');
  assert.equal(returned.get('compose-fix')['aria-pressed'], 'false');
  assert.equal(returned.get('compose-target-story')['aria-pressed'], 'true');
  assert.deepEqual(returned.page.state().selection, {inFrame: 30, outFrame: 90});
  assert.equal(returned.get('selection').hidden, false);
  assert.equal(returned.get('selection-readout').hidden, false);
  assert.equal(returned.get('selection-text').textContent, 'Marked 0:01.0-0:03.0');
  assert.equal(returned.get('compose-time').textContent, '0:01.0-0:03.0');
  assert.deepEqual(returned.page.state().composePin, {x: 0.4, y: 0.6});
  assert.equal(returned.get('compose-pin-text').textContent, 'Pinned 40% across, 60% down');
  assert.equal(returned.get('compose-pin-remove').hidden, false);
  assert.equal(returned.get('pin-layer').hidden, false);
  await returned.page.submitCompose();
  assert.deepEqual(returned.requests[0].body, {
    kind: 'keep',
    target: 'story',
    text: 'Keep this beat and framing',
    start_frame: 30,
    end_frame: 91,
    pin: {x: 0.4, y: 0.6, frame: 60},
  });

  // Unranged pinned video note at 0:07 keeps its playhead for both start_frame and pin frame.
  const pointFirst = createReviewPage('http://review.test/v/7/?t=vid-tok', {storage});
  await pointFirst.page.start();
  pointFirst.page.seekFrame(210);
  pointFirst.page.openCompose({pin: {x: 0.3, y: 0.7}});
  pointFirst.get('compose-text').value = 'Brighter here';
  pointFirst.get('all-videos').click();

  const pointReturned = createReviewPage('http://review.test/v/7/?t=vid-tok', {storage});
  await pointReturned.page.start();
  assert.equal(pointReturned.get('compose-time').textContent, '0:07.0');
  await pointReturned.page.submitCompose();
  assert.deepEqual(pointReturned.requests[0].body, {
    kind: 'fix',
    target: null,
    text: 'Brighter here',
    start_frame: 210,
    pin: {x: 0.3, y: 0.7, frame: 210},
  });

  // VFR video stores and restores displayedTime instead of a frame number.
  const vfrFirst = createReviewPage('http://review.test/v/8/?t=vid-tok', {storage, cfr: false});
  await vfrFirst.page.start();
  vfrFirst.page.seekTime(7.25);
  vfrFirst.page.openCompose({pin: {x: 0.5, y: 0.5}});
  vfrFirst.get('compose-text').value = 'Check VFR spot';
  vfrFirst.get('all-videos').click();

  const vfrReturned = createReviewPage('http://review.test/v/8/?t=vid-tok', {storage, cfr: false});
  await vfrReturned.page.start();
  await vfrReturned.page.submitCompose();
  assert.deepEqual(vfrReturned.requests[0].body, {
    kind: 'fix',
    target: null,
    text: 'Check VFR spot',
    start_s: 7.25,
    pin: {x: 0.5, y: 0.5, time_s: 7.25},
  });

  const spellingFirst = createReviewPage('http://review.test/v/6/?t=vid-tok', {storage});
  await spellingFirst.page.start();
  spellingFirst.page.openCompose();
  spellingFirst.get('compose-target-caption').click();
  spellingFirst.get('compose-spelling-from').value = 'teh';
  spellingFirst.get('compose-spelling-to').value = 'the';
  spellingFirst.get('compose-text').value = 'Fix caption typo';
  spellingFirst.get('all-videos').click();

  const spellingReturned = createReviewPage('http://review.test/v/6/?t=vid-tok', {storage});
  await spellingReturned.page.start();
  assert.equal(spellingReturned.get('compose-spelling').hidden, false);
  assert.equal(spellingReturned.get('compose-spelling-from').value, 'teh');
  assert.equal(spellingReturned.get('compose-spelling-to').value, 'the');
  assert.equal(spellingReturned.get('compose-spelling-from').required, true);
});

test('draft for another sha256 or version is not restored and is removed', async () => {
  const storage = memoryStorage({'yap-review-list': LIST_TOKEN});
  const first = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage, sha256: 'abc'});
  await first.page.start();
  first.page.openCompose();
  first.get('compose-text').value = 'For old file';
  first.get('all-videos').click();

  const otherSha = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage, sha256: 'def'});
  await otherSha.page.start();
  assert.equal(otherSha.get('compose').hidden, true);
  assert.equal(storage.getItem('yap-review-draft:/v/3/'), null);

  const v1 = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage, version: 1});
  await v1.page.start();
  v1.page.openCompose();
  v1.get('compose-text').value = 'For v1 only';
  v1.get('all-videos').click();

  const v2 = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage, version: 2});
  await v2.page.start();
  assert.equal(v2.get('compose').hidden, true);
  assert.equal(storage.getItem('yap-review-draft:/v/3/'), null);

  storage.setItem('yap-review-draft:/v/3/', '{not valid json');
  const broken = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage});
  await broken.page.start();
  assert.equal(broken.get('compose').hidden, true);
  assert.equal(storage.getItem('yap-review-draft:/v/3/'), null);

  storage.setItem('yap-review-draft:/v/3/', 'Legacy plain string draft');
  const legacy = createReviewPage('http://review.test/v/3/?t=vid-tok', {storage});
  await legacy.page.start();
  assert.equal(legacy.get('compose').hidden, false);
  assert.equal(legacy.get('compose-text').value, 'Legacy plain string draft');
  assert.equal(storage.getItem('yap-review-draft:/v/3/'), null);
});

test('edit draft falls back to compose when its comment is gone or locked', async () => {
  const comment = {
    id: 'c1',
    kind: 'keep',
    target: 'speech',
    text: 'Original',
    start_frame: 30,
    end_frame: 91,
    pin: {x: 0.25, y: 0.75, frame: 45},
  };
  const saveEditDraft = async (storage) => {
    const page = createReviewPage('http://review.test/v/5/?t=vid-tok', {storage, comments: [comment]});
    await page.page.start();
    const row = page.get('comment-list').children[0];
    page.page.openEdit(comment, row);
    page.page.state().editState.textarea.value = 'Keep this edited note';
    page.get('all-videos').click();
  };

  for (const nextComments of [
    [],
    [{...comment, done: {by: 'Editor'}}],
    [{...comment, send: {state: 'sent'}}],
  ]) {
    const storage = memoryStorage({'yap-review-list': LIST_TOKEN});
    await saveEditDraft(storage);
    const returned = createReviewPage('http://review.test/v/5/?t=vid-tok', {storage, comments: nextComments});
    await returned.page.start();
    assert.equal(returned.page.state().editState, null);
    assert.equal(returned.get('compose').hidden, false);
    assert.equal(returned.get('compose-text').value, 'Keep this edited note');
    assert.equal(returned.page.state().composeKind, 'keep');
    assert.equal(returned.page.state().composeTarget, 'speech');
    assert.deepEqual(returned.page.state().selection, {inFrame: 30, outFrame: 90});
    assert.equal(returned.get('compose-pin-text').textContent, 'Pinned 25% across, 75% down');
    assert.equal(storage.getItem('yap-review-draft:/v/5/'), null);
  }
});

test('list marks and scrolls to the #from row and clears the fragment', () => {
  const row1 = makeListRow(`v/1/?t=a#list=${LIST_TOKEN}`);
  const row20 = makeListRow(`v/20/?t=b#list=${LIST_TOKEN}`);
  const row2 = makeListRow(`v/2/?t=c#list=${LIST_TOKEN}`);
  const {replaced} = runListPage(`http://review.test/?t=${LIST_TOKEN}#from=2`, [row1, row20, row2]);
  assert.deepEqual(replaced, [`/?t=${LIST_TOKEN}`]);
  assert.equal(row1.classes.has('review-here'), false);
  assert.equal(row20.classes.has('review-here'), false);
  assert.equal(row2.classes.has('review-here'), true);
  assert.equal(row2.attrs['aria-current'], 'true');
  assert.deepEqual(row2.scrolls, [{block: 'center'}]);

  const details = {open: false};
  const approvedRow = makeListRow(`v/7/?t=d#list=${LIST_TOKEN}`, {details});
  runListPage(`http://review.test/?t=${LIST_TOKEN}#from=7`, [approvedRow]);
  assert.equal(details.open, true);
  assert.equal(approvedRow.classes.has('review-here'), true);
  assert.equal(approvedRow.attrs['aria-current'], 'true');
  assert.deepEqual(approvedRow.scrolls, [{block: 'center'}]);

  const untouched = makeListRow(`v/1/?t=a#list=${LIST_TOKEN}`);
  const noFrom = runListPage(`http://review.test/?t=${LIST_TOKEN}`, [untouched]);
  assert.deepEqual(noFrom.replaced, []);
  assert.equal(untouched.classes.has('review-here'), false);
  assert.deepEqual(untouched.scrolls, []);

  // A cover group wrapper li inside .review-list is skipped so the individual cover li is highlighted.
  const groupWrapper = makeListRow(`v/2/?t=c#list=${LIST_TOKEN}`);
  groupWrapper.classes.add('review-cover-group');
  const coverRow = makeListRow(`v/2/?t=c#list=${LIST_TOKEN}`);
  runListPage(`http://review.test/?t=${LIST_TOKEN}#from=2`, [groupWrapper, coverRow]);
  assert.equal(groupWrapper.classes.has('review-here'), false);
  assert.equal(coverRow.classes.has('review-here'), true);
  assert.equal(coverRow.attrs['aria-current'], 'true');

  // A shorts group wrapper li inside .review-list is skipped so it is neither counted nor highlighted.
  const shortsGroupWrapper = makeListRow(`v/3/?t=e#list=${LIST_TOKEN}`);
  shortsGroupWrapper.classes.add('review-shorts-group');
  const shortRow = makeListRow(`v/3/?t=e#list=${LIST_TOKEN}`);
  const shortsResult = runListPage(`http://review.test/?t=${LIST_TOKEN}#from=3`, [shortsGroupWrapper, shortRow]);
  assert.deepEqual(shortsResult.listItems(), [shortRow]);
  assert.equal(shortsGroupWrapper.classes.has('review-here'), false);
  assert.equal(shortRow.classes.has('review-here'), true);
  assert.equal(shortRow.attrs['aria-current'], 'true');
});
