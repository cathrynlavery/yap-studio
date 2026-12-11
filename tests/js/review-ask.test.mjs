import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import * as timeline from '../../src/yap_studio/review/static/timeline.mjs';
import {postNote, syncOutbox} from '../../src/yap_studio/review/static/offline.mjs';

const {awaitingAnswer, noteOpen, noteSendable, askAnswerText, draftNotesText, coverPinNumbers} = timeline;

function makeAsk(id, {answer = null, done = null, send = undefined, options = ['Keep', 'Cut'],
  before = null, after = null, pin = undefined, start_s = 1, end_s = null} = {}) {
  return {
    id, kind: 'fix', target: null, text: `Question ${id}?`,
    start_frame: null, end_frame: null, start_s, end_s, request: null,
    updated_at: '2026-12-10T10:00:00Z',
    ...(pin ? {pin} : {}),
    ...(done ? {done} : {}),
    ...(send ? {send} : {}),
    ask: {options, before, after, answer},
  };
}

test('ask helpers classify awaiting, open, sendable, drafts, cover pins and answer text', () => {
  const plainOpen = {id: 'c1', kind: 'fix', start_s: 0.5, end_s: null, send: {state: 'draft'}};
  const plainDone = {id: 'c2', kind: 'fix', start_s: 1.0, end_s: null,
    done: {by: 'Cat', note: null}, send: {state: 'draft'}};
  const askOpen = makeAsk('c3', {send: {state: 'draft'}});
  const askAnswered = makeAsk('c4', {
    answer: {choice: 'Keep', by: 'Cat', at: '2026-12-10T10:05:00Z'},
    send: {state: 'draft'},
  });
  const askDone = makeAsk('c5', {done: {by: 'Cat', note: null}, send: {state: 'draft'}});
  const askAnsweredDone = makeAsk('c6', {
    answer: {choice: 'Cut', by: 'Cat', at: '2026-12-10T10:05:00Z'},
    done: {by: 'Cat', note: null},
    send: {state: 'draft'},
  });
  const askSent = makeAsk('c7', {
    answer: {choice: 'Keep', by: 'Cat', at: '2026-12-10T10:05:00Z'},
    send: {state: 'sent'},
  });

  assert.equal(awaitingAnswer(null), false);
  assert.equal(awaitingAnswer(plainOpen), false);
  assert.equal(awaitingAnswer(plainDone), false);
  assert.equal(awaitingAnswer(askOpen), true);
  assert.equal(awaitingAnswer(askAnswered), false);
  assert.equal(awaitingAnswer(askDone), false);
  assert.equal(awaitingAnswer(askAnsweredDone), false);

  assert.equal(noteOpen(plainOpen), true);
  assert.equal(noteOpen(plainDone), false);
  assert.equal(noteOpen(askOpen), true);
  assert.equal(noteOpen(askAnswered), false);
  assert.equal(noteOpen(askDone), false);
  assert.equal(noteOpen(askAnsweredDone), false);

  assert.equal(noteSendable(plainOpen), true);
  assert.equal(noteSendable(plainDone), false);
  assert.equal(noteSendable(askOpen), false);
  assert.equal(noteSendable(askAnswered), true);
  assert.equal(noteSendable(askDone), false);
  assert.equal(noteSendable(askAnsweredDone), false);

  assert.equal(askAnswerText(null), '');
  assert.equal(askAnswerText(askOpen.ask), '');
  assert.equal(askAnswerText(askAnswered.ask), 'Answered: Keep · Cat');
  assert.equal(askAnswerText({options: ['Keep', 'Cut'], answer: {choice: 'Keep', by: ''}}), 'Answered: Keep');

  assert.equal(draftNotesText([askOpen]), '0 draft notes');
  assert.equal(draftNotesText([plainOpen, plainDone, askOpen, askAnswered, askDone, askAnsweredDone, askSent]),
    '2 draft notes');
  assert.equal(draftNotesText([askOpen, askAnswered], [{state: 'answered'}]), '1 draft note, 1 answer');

  const pins = coverPinNumbers([
    {id: 'c1', start_frame: 0, end_frame: null, pin: {x: 0.1, y: 0.2}},
    makeAsk('c2', {start_s: 0, pin: {x: 0.4, y: 0.5}}),
    makeAsk('c3', {start_s: 0, pin: {x: 0.7, y: 0.8}, answer: {choice: 'Keep', by: 'Cat', at: '2026-12-10T10:05:00Z'}}),
    {id: 'c4', start_frame: 0, end_frame: null, pin: {x: 0.9, y: 0.9}},
  ]);
  assert.deepEqual([...pins.entries()], [['c1', 1], ['c2', 2], ['c4', 3]]);
});

test('offline postNote sends PATCH without client_id and POST with client_id', async () => {
  const calls = [];
  const fetcher = async (url, options) => {
    calls.push({url, method: options.method, headers: options.headers, body: JSON.parse(options.body)});
    return {ok: true, status: options.method === 'POST' ? 201 : 200, json: async () => ({})};
  };

  const patchItem = {
    id: 'patch-client-id',
    method: 'PATCH',
    url: 'https://review.test/api/comments/c2',
    token: 'tok-1',
    answer_for: 'c2',
    body: {answer: {choice: 'Keep', by: 'Cat'}},
    created: 1,
    error: null,
  };
  const clearItem = {
    ...patchItem,
    id: 'clear-client-id',
    body: {answer: null},
    created: 2,
  };
  const postDefault = {
    id: 'post-default-id',
    url: 'https://review.test/api/comments',
    token: 'tok-1',
    body: {kind: 'fix', text: 'Move title', start_frame: 10},
    created: 3,
    error: null,
  };
  const postExplicit = {
    ...postDefault,
    id: 'post-explicit-id',
    method: 'POST',
    created: 4,
  };

  assert.deepEqual(await postNote(patchItem, fetcher), {status: 200, message: ''});
  assert.deepEqual(await postNote(clearItem, fetcher), {status: 200, message: ''});
  assert.deepEqual(await postNote(postDefault, fetcher), {status: 201, message: ''});
  assert.deepEqual(await postNote(postExplicit, fetcher), {status: 201, message: ''});

  assert.equal(calls[0].method, 'PATCH');
  assert.equal(calls[0].url, 'https://review.test/api/comments/c2');
  assert.equal(calls[0].headers['X-Yap-Token'], 'tok-1');
  assert.deepEqual(calls[0].body, {answer: {choice: 'Keep', by: 'Cat'}});
  assert.equal('client_id' in calls[0].body, false);

  assert.equal(calls[1].method, 'PATCH');
  assert.deepEqual(calls[1].body, {answer: null});
  assert.equal('client_id' in calls[1].body, false);

  assert.equal(calls[2].method, 'POST');
  assert.deepEqual(calls[2].body, {kind: 'fix', text: 'Move title', start_frame: 10, client_id: 'post-default-id'});

  assert.equal(calls[3].method, 'POST');
  assert.deepEqual(calls[3].body, {kind: 'fix', text: 'Move title', start_frame: 10, client_id: 'post-explicit-id'});

  const notes = new Map([[patchItem.id, structuredClone(patchItem)], [postDefault.id, structuredClone(postDefault)]]);
  const outbox = {
    all: async () => [...notes.values()].map((item) => structuredClone(item)),
    put: async (item) => { notes.set(item.id, structuredClone(item)); },
    remove: async (id) => { notes.delete(id); },
  };
  const syncCalls = [];
  const synced = await syncOutbox(outbox, (item) => postNote(item, async (url, options) => {
    syncCalls.push({method: options.method, body: JSON.parse(options.body)});
    if (options.method === 'PATCH') {
      return {ok: false, status: 409, json: async () => ({error: {message: 'Already sent in r1.'}})};
    }
    return {ok: true, status: 201, json: async () => ({})};
  }));
  assert.deepEqual(synced, {sent: 1, failed: 1, waiting: 0});
  assert.equal(notes.get(patchItem.id).error, 'Already sent in r1.');
  assert.equal(notes.has(postDefault.id), false);
  assert.equal('client_id' in syncCalls[0].body, false);
  assert.equal(syncCalls[1].body.client_id, 'post-default-id');
});

function createAskPage({reviewData, outboxItems = [], offlineInitial = false} = {}) {
  class Node {
    constructor(tag = 'div') {
      this.tagName = tag.toUpperCase();
      this.className = '';
      this.children = [];
      this.attributes = {};
      this.listeners = {};
      this.dataset = {};
      this.value = '';
      this.textContent = '';
      this.hidden = false;
      this.disabled = false;
      this.paused = true;
      this.style = {values: {}, setProperty(k, v) { this.values[k] = v; }};
      const classes = new Set();
      this.classList = {
        add: (name) => classes.add(name),
        remove: (name) => classes.delete(name),
        toggle: (name, force) => (force ? classes.add(name) : classes.delete(name)),
        contains: (name) => classes.has(name),
      };
    }
    addEventListener(name, handler) { (this.listeners[name] ??= []).push(handler); }
    setAttribute(key, value) { this.attributes[key] = value; }
    getAttribute(key) { return this.attributes[key] ?? null; }
    removeAttribute(key) { delete this.attributes[key]; }
    replaceChildren(...children) { this.children = children; }
    append(...children) { this.children.push(...children); }
    insertBefore(child, before) { this.children.splice(this.children.indexOf(before), 0, child); }
    getBoundingClientRect() { return {left: 0, top: 0, width: 100, height: 100}; }
    closest() { return null; }
    pause() { this.paused = true; }
    findAll(pred) {
      const found = [];
      const walk = (node) => {
        if (pred(node)) found.push(node);
        for (const child of node.children ?? []) walk(child);
      };
      walk(this);
      return found;
    }
    querySelectorAll(selector) {
      if (selector === '.comment.ask') {
        return this.findAll((node) => node.className.split(' ').includes('comment')
          && node.className.split(' ').includes('ask'));
      }
      if (selector === '.comment.pending') {
        return this.findAll((node) => node.className.split(' ').includes('pending')
          && node.className.split(' ').includes('comment'));
      }
      if (selector === '.question-options button, .ask-change') {
        const out = [];
        for (const box of this.findAll((node) => node.className === 'question-options')) {
          out.push(...box.children.filter((child) => child.tagName === 'BUTTON'));
        }
        out.push(...this.findAll((node) => node.tagName === 'BUTTON' && node.className.split(' ').includes('ask-change')));
        return out;
      }
      return [];
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  }

  const elements = new Map();
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, new Node());
    return elements.get(id);
  };
  element('cover-image').naturalWidth = 1080;
  element('cover-image').naturalHeight = 1920;

  const store = new Map(outboxItems.map((item) => [item.id, structuredClone(item)]));
  const memoryOutbox = {
    all: async () => [...store.values()].map((item) => structuredClone(item)),
    put: async (item) => { store.set(item.id, structuredClone(item)); },
    remove: async (id) => { store.delete(id); },
  };
  let nextId = 1;
  const patches = [];
  let current = structuredClone(reviewData);
  let failNetwork = offlineInitial;

  const context = vm.createContext({
    ...timeline, URLSearchParams, URL, AbortSignal, Element: Node,
    document: {
      getElementById: element,
      createElement: (tag) => new Node(tag),
      addEventListener() {},
      querySelector: () => new Node(),
      body: new Node('body'),
      visibilityState: 'visible',
      activeElement: null,
    },
    location: new URL('http://review.test/?t=tok'),
    history: {replaceState() {}},
    window: {addEventListener() {}},
    setInterval() {}, clearInterval() {}, setTimeout() {}, clearTimeout() {},
    fetch: async (path, options = {}) => {
      if (failNetwork) throw new TypeError('offline');
      if (options.method === 'PATCH') {
        const body = JSON.parse(options.body);
        patches.push({path, body});
        const id = path.split('/').pop().split('?')[0];
        const target = current.comments.find((item) => item.id === id);
        if (target && 'answer' in body) {
          target.ask.answer = body.answer ? {...body.answer, at: '2026-12-10T10:10:00Z'} : null;
          target.updated_at = '2026-12-10T10:10:00Z';
        }
        return {ok: true, status: 200, json: async () => structuredClone(target ?? {})};
      }
      return {ok: true, status: 200, json: async () => structuredClone(current)};
    },
  });

  const source = readFileSync(new URL('../../src/yap_studio/review/static/app.mjs', import.meta.url), 'utf8')
    .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/u, '')
    .replace(/start\(\);\s*$/u, `globalThis.page = {
      renderReview, loadReview, renderSendBar, loadPendingNotes,
      setOffline, setOutbox: (box) => {
        outbox = box;
        offlineKit = {newClientId: () => 'cid-' + (nextId++), SEND_WAIT_MS: 15000,
          pendingComment: (item) => ({start_frame: null, end_frame: null, start_s: 0, end_s: null,
            ...item.body, id: item.id, pending: true, error: item.error ?? null})};
      },
      setSwitching: (value) => { switchingVersion = value; updateAskControls(); },
      openCompose: () => { el.compose.hidden = false; },
      unsentFixCount,
    };`);
  vm.runInContext(source, context);
  context.nextId = nextId;
  context.page.setOutbox(memoryOutbox);
  if (offlineInitial) context.page.setOffline(true);
  context.page.renderReview(structuredClone(current));
  return {
    element, patches, store, context,
    setNetworkFail: (value) => { failNetwork = value; },
    setCurrent: (next) => { current = structuredClone(next); },
  };
}

test('ask row renders agent, clips, markers, cover pins, send rules, and folds on answer', async () => {
  const reviewData = {
    agent: 'codex',
    media: {name: 'sample.mp4', sha256: 'hash1', duration_s: 10, cfr: false},
    comments: [
      {id: 'c1', kind: 'fix', target: null, text: 'Plain note', start_frame: null, end_frame: null,
        start_s: 1, end_s: null, request: null, updated_at: '2026-12-10T10:00:00Z', send: {state: 'draft'}},
      makeAsk('c2', {
        start_s: 3, end_s: null, options: ['Keep', 'Use the other take'],
        before: {name: 'before.mp4', sha256: 'a'.repeat(64)},
        after: {name: 'after.mp4', sha256: 'b'.repeat(64)},
        send: {state: 'draft'},
      }),
      makeAsk('c3', {
        start_s: 5, end_s: 7, options: ['Tighter', 'Keep pace'],
        send: {state: 'draft'},
      }),
    ],
    previous: null, text: '', media_changed: false, reviewer: 'Cat',
    series: {project: true, current: 1, current_version: 1, newest: 1,
      versions: [{number: 1, name: 'sample-v1.mp4', final: true}],
      rounds: [], threads: [], questions: []},
    decision: null,
  };
  const page = createAskPage({reviewData});

  assert.equal(page.element('comment-count').textContent, '3');
  assert.equal(page.element('draft-count').textContent, '1 draft note');

  const askRow = page.element('comment-list').children.find((node) => node.dataset.commentId === 'c2');
  assert.ok(askRow.className.includes('comment ask'));
  assert.equal(askRow.findAll((node) => node.className === 'ask-from')[0].textContent, 'From Codex');
  assert.equal(askRow.findAll((node) => node.className.includes('kind-button')).length, 0);
  assert.equal(askRow.findAll((node) => node.className === 'target-select').length, 0);
  const actionTexts = askRow.findAll((node) => node.className === 'comment-actions')[0]
    .children.map((button) => button.textContent);
  assert.deepEqual(actionTexts, ['Done']);

  // Timeline point marker and range bar carry class `ask` and name the agent.
  const askMarker = page.element('markers').children.find((node) => node.className.includes('ask'));
  assert.ok(askMarker);
  assert.match(askMarker.getAttribute('aria-label'), /Codex/);
  const askBar = page.element('ranges').children.find((node) => node.className.includes('ask'));
  assert.ok(askBar);
  assert.match(askBar.getAttribute('aria-label'), /Codex/);

  // Before/After toggle updates aria-pressed and clip src side.
  const clipVideo = askRow.findAll((node) => node.tagName === 'VIDEO')[0];
  const toggleButtons = askRow.findAll((node) => node.className === 'ask-clip-toggle')[0].children;
  assert.equal(toggleButtons[0].getAttribute('aria-pressed'), 'true');
  assert.equal(toggleButtons[1].getAttribute('aria-pressed'), 'false');
  assert.equal(clipVideo.src, 'api/ask-clip?comment=c2&side=before&version=1&t=tok');
  await toggleButtons[1].listeners.click[0]({stopPropagation() {}});
  assert.equal(toggleButtons[0].getAttribute('aria-pressed'), 'false');
  assert.equal(toggleButtons[1].getAttribute('aria-pressed'), 'true');
  assert.equal(clipVideo.src, 'api/ask-clip?comment=c2&side=after&version=1&t=tok');

  // Switching versions disables option buttons; clearing re-enables them.
  const optionButtons = askRow.findAll((node) => node.className === 'question-options')[0].children;
  page.context.page.setSwitching(true);
  assert.equal(optionButtons[0].disabled, true);
  page.context.page.setSwitching(false);
  assert.equal(optionButtons[0].disabled, false);

  // Answering is NOT blocked while compose is open elsewhere.
  page.context.page.openCompose();
  await optionButtons[0].listeners.click[0]({stopPropagation() {}});
  assert.deepEqual(page.patches[0], {
    path: 'api/comments/c2?version=1',
    body: {answer: {choice: 'Keep', by: 'Cat'}},
  });
  assert.equal(page.element('comment-count').textContent, '2');
  assert.equal(page.element('draft-count').textContent, '2 draft notes');
  assert.equal(page.element('done-toggle').textContent, 'Show 1 done');
  const foldedAsk = page.element('done-list').children.find((node) => node.dataset.commentId === 'c2');
  assert.ok(foldedAsk);
  assert.equal(foldedAsk.findAll((node) => node.className === 'ask-answer')[0].textContent,
    'Answered: Keep · Cat');
  const changeBtn = foldedAsk.findAll((node) => node.className === 'ask-change')[0];
  assert.ok(changeBtn);

  // Change answer sends {answer: null} and restores the ask to open.
  await changeBtn.listeners.click[0]({stopPropagation() {}});
  assert.deepEqual(page.patches[1], {path: 'api/comments/c2?version=1', body: {answer: null}});
  assert.equal(page.element('comment-count').textContent, '3');

  // Send-locked answered ask hides Change answer; media_changed disables option buttons.
  const lockedReview = structuredClone(reviewData);
  lockedReview.comments[1].ask.answer = {choice: 'Keep', by: 'Cat', at: '2026-12-10T10:10:00Z'};
  lockedReview.comments[1].send = {state: 'sent'};
  lockedReview.media_changed = true;
  page.context.page.renderReview(lockedReview);
  const sentAsk = page.element('done-list').children.find((node) => node.dataset.commentId === 'c2');
  assert.equal(sentAsk.findAll((node) => node.className === 'ask-change').length, 0);
  const disabledAsk = page.element('comment-list').children.find((node) => node.dataset.commentId === 'c3');
  assert.equal(disabledAsk.findAll((node) => node.className === 'question-options')[0].children[0].disabled, true);
});

test('offline answer stays in outbox as PATCH, shows on the ask row, and never shows as a pending note', async () => {
  const reviewData = {
    agent: 'claude-code',
    media: {name: 'sample.mp4', sha256: 'hash1', duration_s: 10, cfr: false},
    comments: [makeAsk('c1', {options: ['Keep', 'Cut'], start_s: 2})],
    previous: null, text: '', media_changed: false, reviewer: 'Reviewer',
    series: null,
    decision: {approved: null, scrapped: null, notes_sent: null, unsent_fixes: 0},
  };
  const page = createAskPage({reviewData, offlineInitial: true});

  assert.equal(page.context.page.unsentFixCount(), 0);
  const askRow = page.element('comment-list').children[0];
  const keepBtn = askRow.findAll((node) => node.className === 'question-options')[0].children[0];
  assert.equal(keepBtn.disabled, false);

  await keepBtn.listeners.click[0]({stopPropagation() {}});

  const saved = [...page.store.values()];
  assert.equal(saved.length, 1);
  assert.equal(saved[0].method, 'PATCH');
  assert.equal(saved[0].url, 'http://review.test/api/comments/c1');
  assert.equal(saved[0].answer_for, 'c1');
  assert.deepEqual(saved[0].body, {answer: {choice: 'Keep', by: 'Reviewer'}});

  const rows = page.element('comment-list').children;
  assert.equal(rows.length, 1, 'pending answer must not appear as a separate pending note row');
  assert.equal(page.element('comment-count').textContent, '1');
  assert.equal(rows[0].findAll((node) => node.className === 'send-state pending')[0].textContent,
    'Answer waiting on this device: Keep');
});

test('cover pin markers of asks carry class ask', () => {
  const reviewData = {
    agent: 'claude-code',
    media: {name: 'cover.png', sha256: 'coverhash', duration_s: 0.04, cfr: false},
    cover: {mockups: []},
    comments: [
      makeAsk('c1', {start_s: 0, pin: {x: 0.5, y: 0.4, time_s: 0}}),
    ],
    previous: null, text: '', media_changed: false, reviewer: 'Cat',
    series: null, decision: null,
  };
  const page = createAskPage({reviewData});
  const markers = page.element('cover-pins').children;
  assert.equal(markers.length, 1);
  assert.ok(markers[0].className.split(' ').includes('ask'));
  assert.match(markers[0].getAttribute('aria-label'), /Claude Code/);
});
