import assert from 'node:assert/strict';
import test from 'node:test';
import {
  defaultSelection, composeUrl, typedLines, selectionLines, notePrefix, tilePercent, mountCoverParts,
  miniPreviewVisible,
} from '../../src/yap_studio/review/static/cover-parts.mjs';

const parts = {
  looks: [{id: 'a', label: 'Bold boxes', words: 'w2'}, {id: 'b', label: 'Plain', words: null}],
  words: [{id: 'w1', lines: ['First headline']}, {id: 'w2', lines: ['Another', 'headline']}],
  selected: {look: 'a', words: 'w2'},
  feed: [{url: 'api/cover-feed?i=0', tile: [40, 90, 240, 490], width: 400, height: 600}],
  chosen: null,
};

test('defaults use selected, the look default, and the approved choice', () => {
  assert.deepEqual(defaultSelection(parts), {look: 'a', words: 'w2'});
  assert.deepEqual(defaultSelection({...parts, selected: null}), {look: 'a', words: 'w2'});
  assert.deepEqual(defaultSelection({...parts, selected: null,
    looks: [{id: 'b', label: 'Plain'}]}), {look: 'b', words: 'w1'});
  assert.deepEqual(defaultSelection({...parts,
    chosen: {look: 'b', words: null, lines: ['Custom']}}), {look: 'b', lines: ['Custom']});
  assert.deepEqual(defaultSelection({...parts,
    chosen: {look: 'b', words: 'w1', lines: ['First headline']}}), {look: 'b', words: 'w1'});
  assert.deepEqual(defaultSelection({...parts,
    chosen: {look: 'b', words: 'removed', lines: ['Earlier']}}), {look: 'b', lines: ['Earlier']});
  assert.deepEqual(defaultSelection({...parts,
    chosen: {look: 'b', words: 'w1', lines: ['Earlier']}}), {look: 'b', lines: ['Earlier']});
});

test('compose URLs remain relative, encode text, and carry authorization', () => {
  const url = new URL(composeUrl({look: 'a', lines: ['A & B', '</script>']}, 'a&b'), 'https://review.test/v/2/');
  assert.equal(url.pathname, '/v/2/api/cover-compose');
  assert.equal(url.searchParams.get('look'), 'a');
  assert.deepEqual(JSON.parse(url.searchParams.get('lines')), ['A & B', '</script>']);
  assert.equal(url.searchParams.get('t'), 'a&b');
  assert.equal(url.searchParams.has('words'), false);
  assert.equal(composeUrl({look: 'b', words: 'w1'}), 'api/cover-compose?look=b&words=w1');
});

test('typed words validate rows, characters, controls, and Unicode length', () => {
  assert.deepEqual(typedLines(' First \r\n Second '), ['First', 'Second']);
  assert.deepEqual(typedLines('😀'.repeat(80)), ['😀'.repeat(80)]);
  for (const value of ['', '  ', 'One\n\nThree', '1\n2\n3\n4\n5', 'x'.repeat(81),
    'x\x00', 'x\t', 'x\x7f', 'x\u0085', 'x\u2028', 'x\ud800']) {
    assert.throws(() => typedLines(value), /1 to 4/u, JSON.stringify(value));
  }
});

test('line lookup, note context, and pixel boxes are exact', () => {
  assert.deepEqual(selectionLines(parts, {look: 'a', words: 'w2'}), ['Another', 'headline']);
  assert.deepEqual(selectionLines(parts, {look: 'a', lines: ['Custom']}), ['Custom']);
  assert.equal(notePrefix('Bold boxes', ['Another', 'headline']),
    '[Look: Bold boxes · Words: "Another / headline"] ');
  assert.deepEqual(tilePercent(parts.feed[0]), {
    left: '10%', top: '15%', width: '50%', height: `${100 * 400 / 600}%`,
  });
});

class Node {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.style = {};
    this.attrs = {};
    this.listeners = {};
    this.textContent = '';
    this.value = '';
  }
  append(...nodes) {
    this.children.push(...nodes);
    for (const node of nodes) node.parentNode = this;
  }
  remove() {
    if (this.parentNode) {
      this.parentNode.children = this.parentNode.children.filter((node) => node !== this);
      this.parentNode = null;
    }
  }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(key, value) { this.attrs[key] = value; }
  addEventListener(type, fn) { this.listeners[type] = fn; }
  click() { return this.listeners.click?.(); }
}
const settle = () => new Promise((resolve) => setImmediate(resolve));

test('picker keeps the previous render on errors and ignores stale responses', async (t) => {
  const responses = [];
  t.mock.method(globalThis, 'fetch', (url) => new Promise((resolve) => responses.push({url, resolve})));
  const oldDocument = globalThis.document;
  const oldImage = globalThis.Image;
  globalThis.document = {createElement: (tag) => new Node(tag)};
  globalThis.Image = class { set src(value) { queueMicrotask(() => this.onload()); } };
  t.after(() => { globalThis.document = oldDocument; globalThis.Image = oldImage; });
  const root = new Node('section');
  const image = {src: 'media'};
  const picker = mountCoverParts({parts, root, image, token: 'token'});
  t.after(() => picker.dispose());
  await settle();
  assert.equal(picker.ready(), false);
  assert.equal(picker.prefix(), '', 'notes cannot name a composition before it is shown');
  assert.equal(root.children[1].textContent, 'Rendering…');
  responses.shift().resolve({ok: false, json: async () => ({error: {message: 'First render failed'}})});
  await settle();
  assert.equal(picker.prefix(), '', 'a failed first render still has no shown composition');
  root.children[3].children[0].click();
  responses.shift().resolve({ok: true});
  await settle();
  assert.equal(picker.ready(), true);
  const original = image.src;
  const looks = root.children[3];
  const words = root.children[5];
  assert.equal(looks.children[0].children[0].loading, 'lazy');
  assert.equal(looks.children[0].attrs['aria-pressed'], 'true');
  looks.children[1].click();
  assert.equal(image.src, original);
  assert.equal(picker.ready(), false);
  responses.shift().resolve({ok: false, json: async () => ({error: {message: 'Renderer unavailable'}})});
  await settle();
  assert.equal(root.children[1].textContent, 'Renderer unavailable');
  assert.equal(image.src, original);
  assert.deepEqual(picker.choice(), {look: 'a', words: 'w2'});
  assert.equal(looks.children[0].attrs['aria-pressed'], 'true');
  assert.equal(picker.prefix(), '[Look: Bold boxes · Words: "Another / headline"] ');

  looks.children[1].click();
  words.children[0].click();
  const stale = responses.shift();
  const latest = responses.shift();
  latest.resolve({ok: true});
  await settle();
  assert.deepEqual(picker.choice(), {look: 'b', words: 'w1'});
  const newest = image.src;
  stale.resolve({ok: true});
  await settle();
  assert.equal(image.src, newest);
  assert.equal(new URL(newest, 'https://review.test/').searchParams.get('words'), 'w1');

  assert.equal(root.children[6].className, 'cover-parts-summary');
  assert.equal(root.children[7].className, 'cover-parts-discover');
  const textarea = root.children[8].children[0];
  textarea.value = 'One\n\nThree';
  root.children[10].click();
  assert.match(root.children[9].textContent, /1 to 4/u);
  assert.equal(responses.length, 0);
  textarea.value = 'Typed\nheadline';
  root.children[10].click();
  responses.shift().resolve({ok: true});
  await settle();
  assert.deepEqual(picker.choice(), {look: 'b', lines: ['Typed', 'headline']});
  assert.equal(picker.prefix(), '[Look: Plain · Words: "Typed / headline"] ');
  const overlay = root.children[7].children[0].children[0].children[1];
  assert.equal(overlay.src, image.src);
  assert.equal(overlay.style.left, '10%');
});


test('the review page prefixes new notes and posts the displayed choice for approval', async () => {
  const {readFileSync} = await import('node:fs');
  const vm = await import('node:vm');
  const timeline = await import('../../src/yap_studio/review/static/timeline.mjs');
  const nodes = new Map();
  const get = (id) => {
    if (!nodes.has(id)) {
      const node = new Node('div');
      node.hidden = true;
      node.classList = {toggle() {}, add() {}, remove() {}};
      node.removeAttribute = () => {};
      nodes.set(id, node);
    }
    return nodes.get(id);
  };
  const context = vm.createContext({
    ...timeline, URL, URLSearchParams,
    location: new URL('https://review.test/?t=token'),
    document: {getElementById: get, createElement: (tag) => new Node(tag)},
    window: {addEventListener() {}}, setInterval() {},
  });
  const source = readFileSync(new URL('../../src/yap_studio/review/static/app.mjs', import.meta.url), 'utf8')
    .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/u, '')
    .replace(/start\(\);\s*$/u, 'globalThis.page = {submitCompose, decideFile};');
  vm.runInContext(source, context);
  vm.runInContext(`
    review = {cover: {mockups: [], parts: {}}, media: {name: 'option.png'},
      decision: {approved: null, scrapped: null, notes_sent: null}, comments: []};
    coverMixer = {ready: () => true, choice: () => ({look: 'a', lines: ['Typed', 'headline']}),
      freeze: (value) => { globalThis.frozen = value; },
      show: async (choice) => {
        if (!globalThis.frozen) throw new Error('Unfrozen before the approved choice was shown');
        globalThis.shown = choice;
      },
      prefix: () => '[Look: Bold boxes · Words: "Typed / headline"] '};
    updateComposeSubmit = renderSendBar = renderVersions = renderDecision = () => {};
    closeCompose = clearSelection = () => {};
    postNote = async (fields) => { globalThis.note = fields; return null; };
    api = (path, options) => new Promise((resolve, reject) => {
      globalThis.approval = {path, ...options};
      globalThis.finishApproval = resolve;
      globalThis.failApproval = reject;
    });
  `, context);
  get('compose-text').value = 'Raise the headline';
  await context.page.submitCompose();
  assert.equal(context.note.text, '[Look: Bold boxes · Words: "Typed / headline"] Raise the headline');
  assert.equal(context.note.start_s, 0);
  const approving = context.page.decideFile('approve');
  assert.equal(context.frozen, true);
  assert.equal(context.approval.path, 'api/approve');
  assert.equal(context.approval.method, 'POST');
  assert.deepEqual(JSON.parse(JSON.stringify(context.approval.body)), {
    cover_choice: {look: 'a', lines: ['Typed', 'headline']},
  });
  const saved = {look: 'b', words: 'w1', lines: ['First headline']};
  context.finishApproval({decision: {approved: {cover_choice: saved}}});
  await approving;
  assert.deepEqual(context.shown, saved);
  assert.deepEqual(vm.runInContext('review.cover.parts.chosen', context), saved);
  assert.equal(context.frozen, false);
  const failed = context.page.decideFile('approve');
  assert.equal(context.frozen, true);
  context.failApproval(new Error('Approval failed'));
  await failed;
  assert.equal(context.frozen, false, 'an approval failure unlocks the mixer');
  const disconnected = context.page.decideFile('approve');
  vm.runInContext('offline = true;', context);
  context.failApproval(new Error('Network failed'));
  await disconnected;
  assert.equal(context.frozen, true, 'an approval failure keeps the mixer frozen while offline');
});


test('mini preview requires a shown image outside the viewport and no open editor', () => {
  assert.equal(miniPreviewVisible({hasImage: true, inView: false, blocked: false}), true);
  for (const state of [
    {hasImage: false, inView: false, blocked: false},
    {hasImage: true, inView: true, blocked: false},
    {hasImage: true, inView: null, blocked: false},
    {hasImage: true, inView: undefined, blocked: false},
    {hasImage: true, inView: false, blocked: true},
  ]) assert.equal(miniPreviewVisible(state), false);
});

for (const available of [true, false]) {
  test(`mini preview lifecycle with IntersectionObserver ${available ? 'available' : 'unavailable'}`, async (t) => {
    const previous = Object.fromEntries(['document', 'Image', 'IntersectionObserver', 'MutationObserver']
      .map((key) => [key, globalThis[key]]));
    t.after(() => Object.assign(globalThis, previous));
    const responses = [];
    t.mock.method(globalThis, 'fetch', () => new Promise((resolve) => responses.push(resolve)));
    const body = new Node('body');
    let dialogs = [];
    let blocked = false;
    let intersection;
    let mutations;
    globalThis.document = {body, createElement: (tag) => new Node(tag), querySelectorAll: () => dialogs};
    globalThis.Image = class { set src(value) { queueMicrotask(() => this.onload()); } };
    globalThis.IntersectionObserver = available ? class {
      constructor(callback) { this.callback = callback; intersection = this; }
      observe(target) { this.target = target; }
      disconnect() { this.disconnected = true; }
      update(isIntersecting) { this.callback([{target: this.target, isIntersecting}]); }
    } : undefined;
    globalThis.MutationObserver = class {
      constructor(callback) { this.update = callback; mutations = this; }
      observe(target) { this.target = target; }
      disconnect() { this.disconnected = true; }
    };
    let scrolled = null;
    const image = {src: 'media', scrollIntoView: (options) => { scrolled = options; }};
    const root = new Node('section');
    const picker = mountCoverParts({parts, root, image, token: 'token', isBlocked: () => blocked});
    t.after(() => picker.dispose());
    await settle();
    if (available) {
      assert.equal(intersection.target, image);
      assert.equal(body.children[0].hidden, true, 'hidden until a composition is shown');
      intersection.update(false);
      assert.equal(body.children[0].hidden, true);
    }
    responses.shift()({ok: true});
    await settle();
    if (!available) {
      assert.equal(body.children.length, 0, 'no floating preview without IntersectionObserver');
      return;
    }
    const mini = body.children[0];
    const [miniImage, loading] = mini.children;
    assert.equal(mini.attrs['aria-label'], 'Show the full cover');
    assert.equal(mini.tag, 'button');
    assert.equal(mini.hidden, false);
    assert.equal(miniImage.src, image.src);
    assert.equal(loading.hidden, true);
    mini.click();
    assert.deepEqual(scrolled, {block: 'center'});
    intersection.update(true);
    assert.equal(mini.hidden, true);
    intersection.update(false);
    assert.equal(mini.hidden, false);
    blocked = true;
    mutations.update();
    assert.equal(mini.hidden, true);
    blocked = false;
    mutations.update();
    assert.equal(mini.hidden, false);
    dialogs = [{hidden: false, getClientRects: () => [{}]}];
    mutations.update();
    assert.equal(mini.hidden, true, 'hide behind a visible dialog');
    dialogs[0].hidden = true;
    mutations.update();
    assert.equal(mini.hidden, false);
    const original = image.src;
    root.children[3].children[1].click();
    assert.equal(loading.hidden, false);
    assert.equal(miniImage.src, original, 'retain the previous composition during a render');
    responses.shift()({ok: true});
    await settle();
    assert.notEqual(image.src, original);
    assert.equal(miniImage.src, image.src);
    assert.equal(loading.hidden, true);
    picker.freeze(true);
    const lookButtons = root.children[3].children;
    const wordButtons = root.children[5].children;
    const textarea = root.children[8].children[0];
    const use = root.children[10];
    for (const control of [...lookButtons, ...wordButtons, textarea, use]) {
      assert.equal(control.disabled, true);
    }
    lookButtons[0].click();
    wordButtons[0].click();
    textarea.value = 'Ignored while approving';
    use.click();
    assert.equal(responses.length, 0, 'select calls are ignored while frozen');
    assert.equal(image.src, miniImage.src);
    const showing = picker.show({look: 'a', words: 'w1', lines: ['Saved', 'wording']});
    responses.shift()({ok: true});
    await showing;
    assert.deepEqual(picker.choice(), {look: 'a', lines: ['Saved', 'wording']});
    assert.equal(textarea.value, 'Saved\nwording');
    assert.equal(lookButtons[0].attrs['aria-pressed'], 'true');
    assert.equal(wordButtons[0].attrs['aria-pressed'], 'false', 'changed saved words become custom');
    assert.equal(use.attrs['aria-pressed'], 'true');
    const overlay = root.children[7].children[0].children[0].children[1];
    assert.equal(overlay.src, image.src);
    assert.equal(miniImage.src, image.src);
    assert.equal(new URL(image.src, 'https://review.test/').searchParams.get('lines'),
      JSON.stringify(['Saved', 'wording']));
    picker.freeze(false);
    for (const control of [...lookButtons, ...wordButtons, textarea, use]) {
      assert.equal(control.disabled, false);
    }
    const latest = image.src;
    root.children[5].children[0].click();
    responses.shift()({ok: false, json: async () => ({error: {message: 'Render failed'}})});
    await settle();
    assert.equal(miniImage.src, latest);
    assert.equal(loading.hidden, true);
    root.children[5].children[0].click();
    picker.dispose();
    assert.equal(body.children.length, 0);
    assert.equal(intersection.disconnected, true);
    assert.equal(mutations.disconnected, true);
    responses.shift()({ok: true});
    await settle();
    assert.equal(image.src, latest, 'disposed renders cannot update either preview');
  });
}

test('mixing preserves mounted choices offline, opens flat covers offline, reconnects, and disposes on leave', async (t) => {
  const {readFileSync} = await import('node:fs');
  const vm = await import('node:vm');
  const timeline = await import('../../src/yap_studio/review/static/timeline.mjs');
  const nodes = new Map();
  const get = (id) => {
    if (!nodes.has(id)) {
      const node = new Node('div');
      node.classList = {add() {}, remove() {}};
      node.removeAttribute = () => {};
      nodes.set(id, node);
    }
    return nodes.get(id);
  };
  const previous = {document: globalThis.document, Image: globalThis.Image};
  t.after(() => Object.assign(globalThis, previous));
  globalThis.document = {getElementById: get, createElement: (tag) => new Node(tag), body: get('body')};
  globalThis.Image = class { set src(value) { queueMicrotask(() => this.onload()); } };
  t.mock.method(globalThis, 'fetch', async () => ({ok: true}));
  let disposals = 0;
  let mounts = 0;
  const context = vm.createContext({
    ...timeline, URL, URLSearchParams, coverPartsFixture: parts,
    location: new URL('https://review.test/?t=token'),
    document: globalThis.document,
    window: {addEventListener() {}}, setInterval() {},
    mountCoverParts: (options) => {
      mounts += 1;
      const picker = mountCoverParts(options);
      return {...picker, dispose: () => { disposals += 1; picker.dispose(); }};
    },
  });
  const source = readFileSync(new URL('../../src/yap_studio/review/static/app.mjs', import.meta.url), 'utf8')
    .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/u, '')
    .replace(/start\(\);\s*$/u, 'globalThis.page = {renderCover, leaveCover, setOffline};');
  vm.runInContext(source, context);
  vm.runInContext(`review = {media: {name: 'option.png'}, cover: {parts: coverPartsFixture,
    mockups: [{label: 'Feed 1', url: 'api/cover-mockup?view=feed-1'}]}};
    renderPin = renderPlayerRecovery = updateComposeSubmit = renderVersions = renderThreads
      = renderSendBar = updateTasteControls = updateVoiceFixControls = updateAskControls
      = schedulePoll = renderDecision = () => {};`, context);
  context.page.renderCover();
  await settle();
  assert.equal(get('cover-feed').hidden, true);
  assert.equal(get('cover-mockups').children.length, 0);
  assert.equal(mounts, 1);
  const picker = vm.runInContext('coverMixer', context);
  const root = get('cover-parts');
  const looks = root.children[3].children;
  const words = root.children[5].children;
  const textarea = root.children[8].children[0];
  const use = root.children[10];
  looks[1].click();
  words[0].click();
  await settle();
  const choice = picker.choice();
  assert.deepEqual(choice, {look: 'b', words: 'w1'});
  const preview = get('cover-image').src;
  textarea.value = 'Unsaved\nheadline';
  context.page.setOffline(true);
  assert.equal(disposals, 0);
  assert.equal(mounts, 1, 'going offline must not mount another mixer');
  assert.equal(vm.runInContext('coverMixer', context), picker);
  assert.equal(root.children[8].children[0], textarea);
  assert.equal(textarea.value, 'Unsaved\nheadline');
  assert.equal(picker.choice(), choice);
  assert.equal(get('cover-image').src, preview);
  assert.equal(root.hidden, false);
  assert.equal(get('cover-feed').hidden, true);
  assert.equal(get('cover-mockups').children.length, 0);
  for (const control of [...looks, ...words, textarea, use]) assert.equal(control.disabled, true);
  context.page.setOffline(false);
  assert.equal(mounts, 1, 'reconnecting must reuse the mounted mixer');
  assert.equal(disposals, 0);
  assert.equal(vm.runInContext('coverMixer', context), picker);
  assert.equal(root.children[8].children[0], textarea);
  assert.equal(textarea.value, 'Unsaved\nheadline');
  assert.equal(picker.choice(), choice);
  assert.equal(get('cover-image').src, preview);
  for (const control of [...looks, ...words, textarea, use]) assert.equal(control.disabled, false);
  context.page.leaveCover();
  assert.equal(disposals, 1);
  assert.equal(root.hidden, true);
  assert.equal(vm.runInContext('coverMixer', context), null);

  context.page.setOffline(true);
  context.page.renderCover();
  assert.equal(mounts, 1, 'a downloaded cover must not mount a mixer on load');
  assert.equal(vm.runInContext('coverMixer', context), null);
  assert.equal(get('cover-parts').hidden, true);
  assert.equal(get('cover-image').src, 'media?t=token');
  assert.equal(get('cover-feed').hidden, false);
  assert.equal(get('cover-mockups').children.length, 1);
  context.page.setOffline(false);
  await settle();
  assert.equal(mounts, 2);
  assert.equal(get('cover-parts').hidden, false);
  assert.equal(get('cover-feed').hidden, true);
  assert.equal(get('cover-mockups').children.length, 0);
  assert.equal(get('cover-parts').children[8].children[0].disabled, false);
  context.page.leaveCover();
  assert.equal(disposals, 2);
  assert.equal(get('cover-parts').hidden, true);
  assert.equal(vm.runInContext('coverMixer', context), null);
  vm.runInContext('delete review.cover.parts;', context);
  context.page.renderCover();
  assert.equal(get('cover-feed').hidden, false);
  assert.equal(get('cover-mockups').children.length, 1);
});
