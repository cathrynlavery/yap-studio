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
  click() {
    for (const listener of this.listeners.click ?? []) listener({target: this, preventDefault() {}});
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

function createReviewPage(url, {storage = memoryStorage(), comments = []} = {}) {
  const elements = new Map([...html.matchAll(/<[^>]+\bid="([^"]+)"[^>]*>/gu)]
    .map(([tag, id]) => [id, new Element(tag)]));
  const get = (id) => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const replaced = [];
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
    fetch: async () => ({
      ok: true,
      status: 200,
      json: async () => ({
        media: {name: 'clip.mp4', duration_s: 12, cfr: true, fps: '30/1', sha256: 'abc'},
        comments,
        previous: null,
        text: '',
        decision: {approved: null, scrapped: null, notes_sent: null},
      }),
    }),
  });
  const runnable = appSource
    .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/u, '')
    .replace(/start\(\);\s*$/u, 'globalThis.page = {start, openCompose, openEdit};');
  vm.runInContext(runnable, context);
  return {page: context.page, get, replaced, storage};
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
  return {replaced};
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

  assert.equal(storage.getItem('yap-review-draft:/v/3/'), 'Trim the first two seconds');
  assert.equal(storage.getItem('yap-review-list'), LIST_TOKEN, 'list token stays for next-undecided flow');

  const otherVideo = createReviewPage('http://review.test/v/4/?t=vid-tok', {storage});
  await otherVideo.page.start();
  assert.equal(otherVideo.get('compose').hidden, true);
  assert.equal(storage.getItem('yap-review-draft:/v/3/'), 'Trim the first two seconds');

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
  assert.equal(storage.getItem('yap-review-draft:/v/5/'), 'Revised wording while editing');

  const returned = createReviewPage('http://review.test/v/5/?t=vid-tok', {storage, comments: [comment]});
  await returned.page.start();
  assert.equal(returned.get('compose').hidden, false);
  assert.equal(returned.get('compose-text').value, 'Revised wording while editing');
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
});
