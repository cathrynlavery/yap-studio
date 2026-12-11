import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import * as timeline from '../../src/yap_studio/review/static/timeline.mjs';
import {postNote, syncOutbox} from '../../src/yap_studio/review/static/offline.mjs';

const {awaitingAnswer, noteOpen, noteSendable, askAnswerText, draftNotesText, coverPinNumbers} = timeline;

function makeAsk(id, {answer = null, rev = 0, request_id = null, done = null, send = undefined,
  options = ['Keep', 'Cut'], before = null, after = null, pin = undefined, start_s = 1, end_s = null} = {}) {
  return {
    id, kind: 'fix', target: null, text: `Question ${id}?`,
    start_frame: null, end_frame: null, start_s, end_s, request: null,
    updated_at: '2026-12-10T10:00:00Z',
    ...(pin ? {pin} : {}),
    ...(done ? {done} : {}),
    ...(send ? {send} : {}),
    ask: {options, before, after, answer, rev, request_id},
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

  assert.deepEqual(await postNote(patchItem, fetcher), {status: 200, message: '', code: ''});
  assert.deepEqual(await postNote(clearItem, fetcher), {status: 200, message: '', code: ''});
  assert.deepEqual(await postNote(postDefault, fetcher), {status: 201, message: '', code: ''});
  assert.deepEqual(await postNote(postExplicit, fetcher), {status: 201, message: '', code: ''});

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

function createAskPage({reviewData, outboxItems = [], offlineInitial = false,
  useOutbox = true, onPatch = null, fixedNow = null} = {}) {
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
      if (selector === '.question-options button, .ask-change'
        || selector === '.question-options button, .ask-change, .ask-conflict-use') {
        const out = [];
        for (const box of this.findAll((node) => node.className === 'question-options')) {
          out.push(...box.children.filter((child) => child.tagName === 'BUTTON'));
        }
        out.push(...this.findAll((node) => node.tagName === 'BUTTON'
          && (node.className.split(' ').includes('ask-change')
            || node.className.split(' ').includes('ask-conflict-use'))));
        return out;
      }
      if (selector === '.ask-conflict-keep') {
        return this.findAll((node) => node.tagName === 'BUTTON'
          && node.className.split(' ').includes('ask-conflict-keep'));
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
  const puts = [];
  const removed = [];
  const memoryOutbox = {
    all: async () => [...store.values()].map((item) => structuredClone(item)),
    put: async (item) => {
      puts.push(structuredClone(item));
      store.set(item.id, structuredClone(item));
    },
    remove: async (id) => {
      removed.push(id);
      store.delete(id);
    },
  };
  let nextId = 1;
  const patches = [];
  const posts = [];
  const directApiPatches = [];
  let flushCalls = 0;
  let runningFlush = null;
  let current = structuredClone(reviewData);
  let failNetwork = offlineInitial;

  const vmDate = fixedNow === null ? Date : Object.assign(function (...args) {
    return args.length ? new Date(...args) : new Date(fixedNow);
  }, {now: () => fixedNow});

  const context = vm.createContext({
    ...timeline, URLSearchParams, URL, AbortSignal, Element: Node, Date: vmDate, structuredClone,
    crypto: globalThis.crypto, directApiPatches,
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
      if (options.method === 'POST') {
        const body = options.body ? JSON.parse(options.body) : null;
        posts.push({path, body});
        return {ok: true, status: 202, json: async () => ({})};
      }
      if (options.method === 'PATCH') {
        const body = JSON.parse(options.body);
        patches.push({path, body});
        const id = path.split('/').pop().split('?')[0];
        const target = current.comments.find((item) => item.id === id);
        if (onPatch) {
          const custom = await onPatch({path, body, target});
          if (custom) return custom;
        }
        if (target && 'answer' in body) {
          if (body.request_id && body.request_id === target.ask.request_id) {
            return {ok: true, status: 200, json: async () => structuredClone(target)};
          }
          const currentRev = target.ask.rev ?? 0;
          if ('base' in body && body.base !== currentRev) {
            const existingChoice = target.ask.answer?.choice ?? null;
            const message = existingChoice !== null
              ? `Answered on another device: ${existingChoice}.`
              : 'The answer was cleared on another device.';
            return {
              ok: false,
              status: 409,
              json: async () => ({
                error: {type: 'answer_conflict', code: 'answer_conflict', message},
                comment: structuredClone(target),
              }),
            };
          }
          target.ask.answer = body.answer ? {...body.answer, at: '2026-12-10T10:10:00Z'} : null;
          target.ask.rev = currentRev + 1;
          target.ask.request_id = body.request_id ?? null;
          target.updated_at = '2026-12-10T10:10:00Z';
        }
        return {ok: true, status: 200, json: async () => structuredClone(target ?? {})};
      }
      return {ok: true, status: 200, json: async () => structuredClone(current)};
    },
  });

  const source = readFileSync(new URL('../../src/yap_studio/review/static/app.mjs', import.meta.url), 'utf8')
    .replace(/^import \{[\s\S]*?\} from '.\/timeline.mjs';/u, '')
    .replace(/start\(\);\s*$/u, `
      const origApi = api;
      api = async (path, options = {}) => {
        if (options.method === 'PATCH') {
          directApiPatches.push({path, body: structuredClone(options.body)});
        }
        return origApi(path, options);
      };
      globalThis.page = {
        renderReview, loadReview, renderSendBar, loadPendingNotes, answerAsk, submitRound,
        setOffline, setOutbox: (box, flush) => {
          outbox = box;
          flushOutbox = flush ?? null;
          offlineKit = box ? {newClientId: () => 'client-id-' + (nextId++), SEND_WAIT_MS: 15000,
            pendingComment: (item) => ({start_frame: null, end_frame: null, start_s: 0, end_s: null,
              ...item.body, id: item.id, pending: true, error: item.error ?? null})} : null;
        },
        setSwitching: (value) => { switchingVersion = value; updateAskControls(); },
        openCompose: () => { el.compose.hidden = false; },
        unsentFixCount,
      };`);
  vm.runInContext(source, context);
  context.nextId = nextId;
  const triggerFlush = () => {
    flushCalls += 1;
    runningFlush ??= syncOutbox(memoryOutbox, (item) => postNote(item, context.fetch))
      .then(async (result) => {
        const hadConflict = [...store.values()].some((item) => item.conflict);
        await context.page.loadPendingNotes();
        if (result.sent > 0 || hadConflict) await context.page.loadReview().catch(() => {});
      }, () => {})
      .finally(() => { runningFlush = null; });
    return runningFlush;
  };
  if (useOutbox) context.page.setOutbox(memoryOutbox, triggerFlush);
  if (offlineInitial) context.page.setOffline(true);
  context.page.renderReview(structuredClone(current));
  return {
    element, patches, posts, directApiPatches, puts, removed, store, context, triggerFlush,
    get flushCalls() { return flushCalls; },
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
  assert.equal(page.patches[0].path, 'http://review.test/api/comments/c2?version=1');
  assert.deepEqual(page.patches[0].body, {
    answer: {choice: 'Keep', by: 'Cat'}, base: 0, request_id: page.puts[0].id,
  });
  assert.equal('seq' in page.patches[0].body, false);
  assert.equal(page.element('comment-count').textContent, '2');
  assert.equal(page.element('draft-count').textContent, '2 draft notes');
  assert.equal(page.element('done-toggle').textContent, 'Show 1 done');
  const foldedAsk = page.element('done-list').children.find((node) => node.dataset.commentId === 'c2');
  assert.ok(foldedAsk);
  assert.equal(foldedAsk.findAll((node) => node.className === 'ask-answer')[0].textContent,
    'Answered: Keep · Cat');
  const changeBtn = foldedAsk.findAll((node) => node.className === 'ask-change')[0];
  assert.ok(changeBtn);

  // Change answer sends {answer: null, base, request_id} and restores the ask to open.
  await changeBtn.listeners.click[0]({stopPropagation() {}});
  assert.equal(page.patches[1].path, 'http://review.test/api/comments/c2?version=1');
  assert.deepEqual(page.patches[1].body, {
    answer: null, base: 1, request_id: page.puts[1].id,
  });
  assert.equal('seq' in page.patches[1].body, false);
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
  assert.deepEqual(saved[0].body, {
    answer: {choice: 'Keep', by: 'Reviewer'}, base: 0, request_id: saved[0].id,
  });
  assert.equal('seq' in saved[0].body, false);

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

test('answerAsk queues PATCH with loaded base and flushes via flushOutbox, never direct api', async () => {
  const reviewData = {
    agent: 'claude-code',
    media: {name: 'sample.mp4', sha256: 'hash1', duration_s: 10, cfr: false},
    comments: [
      makeAsk('c1', {options: ['Keep', 'Use the other take'], start_s: 2, rev: 0}),
      makeAsk('c2', {options: ['Yes', 'No'], start_s: 4, rev: 3}),
    ],
    previous: null, text: '', media_changed: false, reviewer: 'Cat',
    series: null, decision: null,
  };
  const page = createAskPage({reviewData, fixedNow: 1700000000000});

  const rows = page.element('comment-list').children;
  const keepBtn = rows[0].findAll((node) => node.className === 'question-options')[0].children[0];
  const yesBtn = rows[1].findAll((node) => node.className === 'question-options')[0].children[0];

  await keepBtn.listeners.click[0]({stopPropagation() {}});
  await yesBtn.listeners.click[0]({stopPropagation() {}});

  assert.equal(page.directApiPatches.length, 0, 'answerAsk must not call api directly for PATCH when outbox exists');
  assert.ok(page.flushCalls >= 2, 'answerAsk must flush through flushOutbox');
  assert.equal(page.puts.length, 2);
  assert.equal(page.puts[0].method, 'PATCH');
  assert.deepEqual(page.puts[0].body, {
    answer: {choice: 'Keep', by: 'Cat'}, base: 0, request_id: page.puts[0].id,
  });
  assert.equal('seq' in page.puts[0].body, false);
  assert.equal(page.puts[1].method, 'PATCH');
  assert.deepEqual(page.puts[1].body, {
    answer: {choice: 'Yes', by: 'Cat'}, base: 3, request_id: page.puts[1].id,
  });
  assert.equal('seq' in page.puts[1].body, false);
});

test('answerAsk chains base and keeps older waiting item when a second answer queues during in-flight sync', async () => {
  let releaseFirst;
  const firstSent = new Promise((resolve) => {
    releaseFirst = resolve;
  });
  let firstStarted;
  const firstInFlight = new Promise((resolve) => {
    firstStarted = resolve;
  });

  const reviewData = {
    agent: 'claude-code',
    media: {name: 'sample.mp4', sha256: 'hash1', duration_s: 10, cfr: false},
    comments: [makeAsk('c1', {options: ['Keep', 'Use the other take'], start_s: 2, rev: 0})],
    previous: null, text: '', media_changed: false, reviewer: 'Cat',
    series: null, decision: null,
  };
  const olderItem = {
    id: 'old-queued-answer',
    method: 'PATCH',
    url: 'http://review.test/api/comments/c1',
    token: 'tok',
    answer_for: 'c1',
    body: {answer: {choice: 'Use the other take', by: 'Cat'}, base: 0},
    created: 100,
    error: null,
  };
  const page = createAskPage({
    reviewData,
    outboxItems: [olderItem],
    fixedNow: 100,
    onPatch: async ({body}) => {
      if (body.base === 0) {
        firstStarted();
        await firstSent;
      }
      return null;
    },
  });

  // Start background sync sending the older answer and wait until its PATCH is in flight.
  const backgroundSync = page.triggerFlush();
  await firstInFlight;
  assert.equal(page.patches.length, 1);
  assert.deepEqual(page.patches[0].body, {answer: {choice: 'Use the other take', by: 'Cat'}, base: 0});

  // While the older PATCH is in flight, tap the new choice ("Keep").
  const keepBtn = page.element('comment-list').children[0]
    .findAll((node) => node.className === 'question-options')[0].children[0];
  const answerPromise = keepBtn.listeners.click[0]({stopPropagation() {}});
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(page.directApiPatches.length, 0);
  assert.equal(page.patches.length, 1, 'newer choice must wait for the in-flight sync instead of racing');
  assert.equal(page.store.has('old-queued-answer'), true, 'older waiting item must not be removed');
  assert.equal(page.puts.length, 1);
  assert.deepEqual(page.puts[0].body, {
    answer: {choice: 'Keep', by: 'Cat'}, base: 1, request_id: page.puts[0].id,
  });
  assert.equal('seq' in page.puts[0].body, false);

  // Release the older PATCH; the follow-up flush must send the newer choice next with base 1.
  releaseFirst();
  await Promise.all([backgroundSync, answerPromise]);

  assert.equal(page.directApiPatches.length, 0);
  assert.equal(page.patches.length, 2);
  assert.deepEqual(page.patches[0].body, {answer: {choice: 'Use the other take', by: 'Cat'}, base: 0});
  assert.deepEqual(page.patches[1].body, {
    answer: {choice: 'Keep', by: 'Cat'}, base: 1, request_id: page.puts[0].id,
  });
  const foldedAsk = page.element('done-list').children.find((node) => node.dataset.commentId === 'c1');
  assert.ok(foldedAsk);
  assert.equal(foldedAsk.findAll((node) => node.className === 'ask-answer')[0].textContent,
    'Answered: Keep · Cat');
});

test('offline answerAsk chains base across waiting items and surfaces conflict for all same-ask items', async () => {
  const reviewData = {
    agent: 'claude-code',
    media: {name: 'sample.mp4', sha256: 'hash1', duration_s: 10, cfr: false},
    comments: [makeAsk('c1', {options: ['Keep', 'Use the other take'], start_s: 2, rev: 0})],
    previous: null, text: '', media_changed: false, reviewer: 'Cat',
    series: null, decision: null,
  };
  const page = createAskPage({reviewData, offlineInitial: true, fixedNow: 500});
  const options = page.element('comment-list').children[0]
    .findAll((node) => node.className === 'question-options')[0].children;

  await options[0].listeners.click[0]({stopPropagation() {}});
  const optionsAfterFirst = page.element('comment-list').children[0]
    .findAll((node) => node.className === 'question-options')[0].children;
  await optionsAfterFirst[1].listeners.click[0]({stopPropagation() {}});

  const queued = [...page.store.values()].sort((a, b) => a.created - b.created);
  assert.equal(queued.length, 2, 'both offline answers stay queued in order');
  assert.deepEqual(queued[0].body, {
    answer: {choice: 'Keep', by: 'Cat'}, base: 0, request_id: queued[0].id,
  });
  assert.deepEqual(queued[1].body, {
    answer: {choice: 'Use the other take', by: 'Cat'}, base: 1, request_id: queued[1].id,
  });
  assert.ok(queued[1].created > queued[0].created);
  assert.equal('seq' in queued[0].body, false);
  assert.equal('seq' in queued[1].body, false);

  // Another device answered "Keep" while offline (server rev is now 1).
  const serverVersion = structuredClone(reviewData);
  serverVersion.comments[0].ask.answer = {choice: 'Keep', by: 'Other', at: '2026-12-10T10:05:00Z'};
  serverVersion.comments[0].ask.rev = 1;
  page.setCurrent(serverVersion);
  page.setNetworkFail(false);
  page.context.page.setOffline(false);

  await page.triggerFlush();
  assert.equal(page.patches.length, 1, 'second queued item must not be sent after first conflicts');
  assert.deepEqual(page.patches[0].body, {
    answer: {choice: 'Keep', by: 'Cat'}, base: 0, request_id: queued[0].id,
  });
  for (const item of page.store.values()) {
    assert.equal(item.conflict, true);
    assert.equal(item.error, 'Answered on another device: Keep.');
  }

  // Subsequent sync does not retry either conflicted item.
  await page.triggerFlush();
  assert.equal(page.patches.length, 1);

  // Ask stays open (not folded) and shows conflict prompt with Change to: <my choice> and Keep theirs.
  assert.equal(page.element('done-list').children.length, 0);
  const openRow = page.element('comment-list').children.find((node) => node.dataset.commentId === 'c1');
  assert.ok(openRow);
  assert.equal(openRow.findAll((node) => node.className.includes('ask-conflict'))[0].textContent,
    'Answered on another device: Keep. Change it?');
  const useBtn = openRow.findAll((node) => node.className.split(' ').includes('ask-conflict-use'))[0];
  const keepBtn = openRow.findAll((node) => node.className.split(' ').includes('ask-conflict-keep'))[0];
  assert.equal(useBtn.textContent, 'Change to: Use the other take');
  assert.equal(keepBtn.textContent, 'Keep theirs');

  // Tapping Change to removes both conflict items and answers again with base = freshly loaded rev (1).
  await useBtn.listeners.click[0]({stopPropagation() {}});
  assert.equal(page.store.size, 0);
  assert.equal(page.patches.length, 2);
  assert.equal(page.patches[1].body.base, 1);
  assert.deepEqual(page.patches[1].body.answer, {choice: 'Use the other take', by: 'Cat'});
  assert.match(page.patches[1].body.request_id, /^[A-Za-z0-9_-]{8,64}$/);
  assert.equal(page.element('comment-list').children.length, 0);
  const foldedAsk = page.element('done-list').children.find((node) => node.dataset.commentId === 'c1');
  assert.ok(foldedAsk);
  assert.equal(foldedAsk.findAll((node) => node.className === 'ask-answer')[0].textContent,
    'Answered: Use the other take · Cat');
});

test('Keep theirs removes conflict items and folds the ask with the other device answer', async () => {
  const reviewData = {
    agent: 'claude-code',
    media: {name: 'sample.mp4', sha256: 'hash1', duration_s: 10, cfr: false},
    comments: [makeAsk('c1', {options: ['Keep', 'Cut'], start_s: 2, rev: 0})],
    previous: null, text: '', media_changed: false, reviewer: 'Cat',
    series: null, decision: null,
  };
  const page = createAskPage({reviewData});
  const serverVersion = structuredClone(reviewData);
  serverVersion.comments[0].ask.answer = {choice: 'Keep', by: 'Other', at: '2026-12-10T10:05:00Z'};
  serverVersion.comments[0].ask.rev = 1;
  page.setCurrent(serverVersion);

  const cutBtn = page.element('comment-list').children[0]
    .findAll((node) => node.className === 'question-options')[0].children[1];
  await cutBtn.listeners.click[0]({stopPropagation() {}});

  const openRow = page.element('comment-list').children.find((node) => node.dataset.commentId === 'c1');
  assert.ok(openRow);
  const keepBtn = openRow.findAll((node) => node.className.split(' ').includes('ask-conflict-keep'))[0];
  await keepBtn.listeners.click[0]({stopPropagation() {}});

  assert.equal(page.store.size, 0);
  assert.equal(page.patches.length, 1);
  const foldedAsk = page.element('done-list').children.find((node) => node.dataset.commentId === 'c1');
  assert.ok(foldedAsk);
  assert.equal(foldedAsk.findAll((node) => node.className === 'ask-answer')[0].textContent,
    'Answered: Keep · Other');
});

test('queued answer refused by server stays visible on the row with its error after flush', async () => {
  const reviewData = {
    agent: 'claude-code',
    media: {name: 'sample.mp4', sha256: 'hash1', duration_s: 10, cfr: false},
    comments: [makeAsk('c1', {options: ['Keep', 'Cut'], start_s: 2})],
    previous: null, text: '', media_changed: false, reviewer: 'Cat',
    series: null, decision: null,
  };
  const page = createAskPage({
    reviewData,
    onPatch: async () => ({
      ok: false,
      status: 409,
      json: async () => ({error: {code: 'comment_sent', message: 'Already sent in round n1.'}}),
    }),
  });

  const keepBtn = page.element('comment-list').children[0]
    .findAll((node) => node.className === 'question-options')[0].children[0];
  await keepBtn.listeners.click[0]({stopPropagation() {}});

  const row = page.element('comment-list').children[0];
  assert.equal(row.findAll((node) => node.className === 'send-state failed')[0].textContent,
    'Answer not saved: Already sent in round n1.');
});

test('without an outbox, answerAsk sends a single direct PATCH with base and handles 409 conflict', async () => {
  const reviewData = {
    agent: 'claude-code',
    media: {name: 'sample.mp4', sha256: 'hash1', duration_s: 10, cfr: false},
    comments: [makeAsk('c1', {options: ['Keep', 'Use the other take'], start_s: 2, rev: 0})],
    previous: null, text: '', media_changed: false, reviewer: 'Cat',
    series: null, decision: null,
  };
  const page = createAskPage({reviewData, useOutbox: false, fixedNow: 500});
  const serverVersion = structuredClone(reviewData);
  serverVersion.comments[0].ask.answer = {choice: 'Keep', by: 'Other', at: '2026-12-10T10:05:00Z'};
  serverVersion.comments[0].ask.rev = 1;
  page.setCurrent(serverVersion);

  const otherBtn = page.element('comment-list').children[0]
    .findAll((node) => node.className === 'question-options')[0].children[1];
  await otherBtn.listeners.click[0]({stopPropagation() {}});

  assert.equal(page.directApiPatches.length, 1);
  assert.equal(page.directApiPatches[0].path, 'api/comments/c1');
  assert.deepEqual(page.directApiPatches[0].body.answer, {choice: 'Use the other take', by: 'Cat'});
  assert.equal(page.directApiPatches[0].body.base, 0);
  assert.match(page.directApiPatches[0].body.request_id, /^[A-Za-z0-9_-]{8,64}$/);
  assert.equal('seq' in page.directApiPatches[0].body, false);

  const openRow = page.element('comment-list').children.find((node) => node.dataset.commentId === 'c1');
  assert.ok(openRow, 'no-outbox conflict must keep ask open');
  assert.equal(openRow.findAll((node) => node.className.includes('ask-conflict'))[0].textContent,
    'Answered on another device: Keep. Change it?');
  const useBtn = openRow.findAll((node) => node.className.split(' ').includes('ask-conflict-use'))[0];
  assert.equal(useBtn.textContent, 'Change to: Use the other take');

  await useBtn.listeners.click[0]({stopPropagation() {}});
  assert.equal(page.directApiPatches.length, 2);
  assert.deepEqual(page.directApiPatches[1].body.answer, {choice: 'Use the other take', by: 'Cat'});
  assert.equal(page.directApiPatches[1].body.base, 1);
  assert.match(page.directApiPatches[1].body.request_id, /^[A-Za-z0-9_-]{8,64}$/);
  assert.notEqual(page.directApiPatches[1].body.request_id, page.directApiPatches[0].body.request_id);
  const foldedAsk = page.element('done-list').children.find((node) => node.dataset.commentId === 'c1');
  assert.ok(foldedAsk);
  assert.equal(foldedAsk.findAll((node) => node.className === 'ask-answer')[0].textContent,
    'Answered: Use the other take · Cat');

  // Keep theirs on no-outbox clears conflict and folds using the 409 comment without another PATCH.
  const page2 = createAskPage({reviewData, useOutbox: false, fixedNow: 500});
  page2.setCurrent(serverVersion);
  const btn2 = page2.element('comment-list').children[0]
    .findAll((node) => node.className === 'question-options')[0].children[1];
  await btn2.listeners.click[0]({stopPropagation() {}});
  const keepBtn2 = page2.element('comment-list').children[0]
    .findAll((node) => node.className.split(' ').includes('ask-conflict-keep'))[0];
  await keepBtn2.listeners.click[0]({stopPropagation() {}});
  assert.equal(page2.directApiPatches.length, 1);
  const folded2 = page2.element('done-list').children.find((node) => node.dataset.commentId === 'c1');
  assert.ok(folded2);
  assert.equal(folded2.findAll((node) => node.className === 'ask-answer')[0].textContent,
    'Answered: Keep · Other');
});

test('syncOutbox retries an ask answer after a lost reply without conflict and applies the next queued answer', async () => {
  const reviewData = {
    agent: 'claude-code',
    media: {name: 'sample.mp4', sha256: 'hash1', duration_s: 10, cfr: false},
    comments: [makeAsk('c1', {options: ['Keep', 'Use the other take'], start_s: 2, rev: 0})],
    previous: null, text: '', media_changed: false, reviewer: 'Cat',
    series: null, decision: null,
  };
  let dropFirstReply = true;
  const page = createAskPage({
    reviewData,
    offlineInitial: true,
    fixedNow: 500,
    onPatch: async ({body, target}) => {
      if (dropFirstReply && target && body.base === 0) {
        dropFirstReply = false;
        // Server applies the first send, then the connection drops before the reply arrives.
        target.ask.answer = {...body.answer, at: '2026-12-10T10:10:00Z'};
        target.ask.rev = 1;
        target.ask.request_id = body.request_id ?? null;
        target.updated_at = '2026-12-10T10:10:00Z';
        throw new TypeError('reply lost');
      }
      return null;
    },
  });

  // Queue two answers for c1 while offline.
  const opts1 = page.element('comment-list').children[0]
    .findAll((node) => node.className === 'question-options')[0].children;
  await opts1[0].listeners.click[0]({stopPropagation() {}});
  const opts2 = page.element('comment-list').children[0]
    .findAll((node) => node.className === 'question-options')[0].children;
  await opts2[1].listeners.click[0]({stopPropagation() {}});

  const queued = [...page.store.values()].sort((a, b) => a.created - b.created);
  assert.equal(queued.length, 2);
  assert.equal(queued[0].body.request_id, queued[0].id);
  assert.equal(queued[1].body.request_id, queued[1].id);
  assert.notEqual(queued[0].id, queued[1].id);

  // Reconnect: first flush saves on server then loses reply; items stay waiting without conflict.
  page.setNetworkFail(false);
  page.context.page.setOffline(false);
  await page.triggerFlush();
  assert.equal(page.patches.length, 1);
  assert.equal(page.store.size, 2);
  for (const item of page.store.values()) {
    assert.equal(item.error, null);
    assert.equal(Boolean(item.conflict), false);
  }

  // Second flush retries item 1 with same request_id (200), removes it, then applies item 2 (base 1 -> rev 2).
  await page.triggerFlush();
  assert.equal(page.store.size, 0, 'both items leave the outbox with no conflict');
  assert.equal(page.patches.length, 3);
  assert.equal(page.patches[1].body.base, 0);
  assert.equal(page.patches[1].body.request_id, queued[0].id);
  assert.equal(page.patches[2].body.base, 1);
  assert.equal(page.patches[2].body.request_id, queued[1].id);
  assert.equal(page.element('comment-list').children.length, 0);
  const foldedAsk = page.element('done-list').children.find((node) => node.dataset.commentId === 'c1');
  assert.ok(foldedAsk);
  assert.equal(foldedAsk.findAll((node) => node.className === 'ask-answer')[0].textContent,
    'Answered: Use the other take · Cat');
});

test('Send notes is disabled with reason while an ask has an unresolved conflict (outbox and no-outbox)', async () => {
  const failedRound = {
    id: 'n1', version: 1, status: 'failed', step: null, batch: null,
    error: {message: 'Try again later.'}, attempts: 1,
    comments: [], answers: [], created_at: '2026-12-10T10:00:00Z', updated_at: '2026-12-10T10:00:00Z',
  };
  const makeProjectReview = () => ({
    agent: 'claude-code',
    media: {name: 'sample.mp4', sha256: 'hash1', duration_s: 10, cfr: false},
    comments: [
      {id: 'c1', kind: 'fix', target: null, text: 'Trim the pause', start_frame: null, end_frame: null,
        start_s: 1, end_s: null, request: null, updated_at: '2026-12-10T10:00:00Z', send: {state: 'draft'}},
      makeAsk('c2', {options: ['Keep', 'Use the other take'], start_s: 2, rev: 0, send: {state: 'draft'}}),
    ],
    previous: null, text: '', media_changed: false, reviewer: 'Cat',
    series: {
      project: true, current: 1, current_version: 1, newest: 1,
      versions: [{number: 1, name: 'sample-v1.mp4', final: false}],
      rounds: [failedRound], threads: [], questions: [],
    },
    decision: null,
  });

  // Outbox path: conflict disables Send notes, blocks new round, allows failed-round retry, and clears on Keep theirs.
  const outboxPage = createAskPage({reviewData: makeProjectReview()});
  assert.equal(outboxPage.element('send-notes').disabled, false);
  assert.equal(outboxPage.element('send-blocked').hidden, true);
  assert.equal(outboxPage.element('send-blocked').textContent, '');

  const serverUpdated = makeProjectReview();
  serverUpdated.comments[1].ask.answer = {choice: 'Keep', by: 'Other', at: '2026-12-10T10:05:00Z'};
  serverUpdated.comments[1].ask.rev = 1;
  serverUpdated.comments[1].ask.request_id = 'other-dev-1';
  outboxPage.setCurrent(serverUpdated);

  const askRow = outboxPage.element('comment-list').children.find((node) => node.dataset.commentId === 'c2');
  const otherBtn = askRow.findAll((node) => node.className === 'question-options')[0].children[1];
  await otherBtn.listeners.click[0]({stopPropagation() {}});

  assert.equal(outboxPage.element('send-notes').disabled, true);
  assert.equal(outboxPage.element('send-blocked').hidden, false);
  assert.equal(outboxPage.element('send-blocked').textContent,
    'Settle the answer from another device first.');

  await outboxPage.context.page.submitRound();
  assert.equal(outboxPage.posts.length, 0, 'submitRound must not POST api/rounds while conflicted');

  // Failed-round retry stays enabled and still posts its retry route.
  const retryBtn = outboxPage.element('round-list')
    .findAll((node) => node.tagName === 'BUTTON' && node.textContent === 'Try again')[0];
  assert.ok(retryBtn);
  assert.equal(retryBtn.disabled, false);
  await outboxPage.context.page.submitRound(failedRound);
  assert.equal(outboxPage.posts.length, 1);
  assert.equal(outboxPage.posts[0].path, 'api/rounds/n1/retry?version=1');

  const keepBtn = outboxPage.element('comment-list').children
    .find((node) => node.dataset.commentId === 'c2')
    .findAll((node) => node.className.split(' ').includes('ask-conflict-keep'))[0];
  await keepBtn.listeners.click[0]({stopPropagation() {}});

  assert.equal(outboxPage.element('send-notes').disabled, false);
  assert.equal(outboxPage.element('send-blocked').hidden, true);
  assert.equal(outboxPage.element('send-blocked').textContent, '');

  // No-outbox 409 path: conflict disables Send notes, blocks submitRound, and clears on Change to.
  const directPage = createAskPage({reviewData: makeProjectReview(), useOutbox: false});
  assert.equal(directPage.element('send-notes').disabled, false);
  assert.equal(directPage.element('send-blocked').hidden, true);

  directPage.setCurrent(serverUpdated);
  const directAskRow = directPage.element('comment-list').children
    .find((node) => node.dataset.commentId === 'c2');
  const directOtherBtn = directAskRow.findAll((node) => node.className === 'question-options')[0].children[1];
  await directOtherBtn.listeners.click[0]({stopPropagation() {}});

  assert.equal(directPage.element('send-notes').disabled, true);
  assert.equal(directPage.element('send-blocked').hidden, false);
  assert.equal(directPage.element('send-blocked').textContent,
    'Settle the answer from another device first.');

  await directPage.context.page.submitRound();
  assert.equal(directPage.posts.length, 0);

  const changeToBtn = directPage.element('comment-list').children
    .find((node) => node.dataset.commentId === 'c2')
    .findAll((node) => node.className.split(' ').includes('ask-conflict-use'))[0];
  await changeToBtn.listeners.click[0]({stopPropagation() {}});

  assert.equal(directPage.element('send-notes').disabled, false);
  assert.equal(directPage.element('send-blocked').hidden, true);
  assert.equal(directPage.element('send-blocked').textContent, '');
});
