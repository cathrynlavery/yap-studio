import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import {
  bytesText, newClientId, offlineUrls, pendingComment, postNote, storageText, syncOutbox,
} from '../../src/yap_studio/review/static/offline.mjs';

function memoryOutbox(items) {
  const notes = new Map(items.map((item) => [item.id, structuredClone(item)]));
  return {
    notes,
    all: async () => [...notes.values()].map((item) => structuredClone(item)),
    put: async (item) => { notes.set(item.id, structuredClone(item)); },
    remove: async (id) => { notes.delete(id); },
  };
}

const note = (id, created, extra = {}) => ({id, created, url: `https://review.test/v/1/api/comments`,
  token: 'video-token', body: {kind: 'fix', text: `note ${id}`, start_frame: created}, error: null, ...extra});

test('sync sends oldest first and removes each saved note', async () => {
  const outbox = memoryOutbox([note('b', 2), note('a', 1)]);
  const sent = [];
  const result = await syncOutbox(outbox, async (item) => { sent.push(item.id); return {status: 201}; });
  assert.deepEqual(sent, ['a', 'b']);
  assert.deepEqual(result, {sent: 2, failed: 0, waiting: 0});
  assert.equal(outbox.notes.size, 0);
});

test('a lost connection stops the sync and keeps every unsent note', async () => {
  const outbox = memoryOutbox([note('a', 1), note('b', 2), note('c', 3)]);
  let calls = 0;
  const result = await syncOutbox(outbox, async () => {
    calls += 1;
    if (calls === 2) throw new TypeError('Load failed');
    return {status: 201};
  });
  assert.deepEqual(result, {sent: 1, failed: 0, waiting: 2});
  assert.equal(calls, 2, 'no request after the connection dropped');
  assert.deepEqual([...outbox.notes.keys()], ['b', 'c']);
  for (const status of [500, 503, 408, 429]) {
    const later = memoryOutbox([note('x', 1)]);
    assert.deepEqual(await syncOutbox(later, async () => ({status})), {sent: 0, failed: 0, waiting: 1});
    assert.equal((await later.all())[0].error, null);
  }
});

test('a refused note keeps its reason, is not retried, and does not block the rest', async () => {
  const outbox = memoryOutbox([note('a', 1), note('b', 2)]);
  const sent = [];
  const first = await syncOutbox(outbox, async (item) => {
    sent.push(item.id);
    return item.id === 'a' ? {status: 409, message: 'The video changed.'} : {status: 200};
  });
  assert.deepEqual(first, {sent: 1, failed: 1, waiting: 0});
  assert.equal(outbox.notes.get('a').error, 'The video changed.');
  const second = await syncOutbox(outbox, async (item) => { sent.push(item.id); return {status: 201}; });
  assert.deepEqual(second, {sent: 0, failed: 1, waiting: 0});
  assert.deepEqual(sent, ['a', 'b']);
});

test('a retry after a lost response sends the same client id, so the server saves once', async () => {
  const saved = new Map();
  const server = async (url, options) => {
    const body = JSON.parse(options.body);
    assert.equal(options.headers['X-Yap-Token'], 'video-token');
    const fresh = !saved.has(body.client_id);
    if (fresh) saved.set(body.client_id, body);
    return {ok: true, status: fresh ? 201 : 200, json: async () => ({})};
  };
  const outbox = memoryOutbox([note('0123456789abcdef', 1)]);
  let dropReply = true;
  const send = async (item) => {
    const reply = await postNote(item, server);
    if (dropReply) { dropReply = false; throw new TypeError('response lost'); }
    return reply;
  };
  assert.deepEqual(await syncOutbox(outbox, send), {sent: 0, failed: 0, waiting: 1});
  assert.deepEqual(await syncOutbox(outbox, send), {sent: 1, failed: 0, waiting: 0});
  assert.equal(saved.size, 1);
  assert.deepEqual(saved.get('0123456789abcdef'),
    {kind: 'fix', text: 'note 0123456789abcdef', start_frame: 1, client_id: '0123456789abcdef'});
});

test('postNote reports the server message and code for a refusal', async () => {
  const reply = await postNote(note('a', 1), async () => ({ok: false, status: 400,
    json: async () => ({error: {code: 'invalid_parameter', message: 'text must contain 1 to 5000 characters'}})}));
  assert.deepEqual(reply, {status: 400, code: 'invalid_parameter',
    message: 'text must contain 1 to 5000 characters'});
  const bare = await postNote(note('a', 1), async () => ({ok: false, status: 400,
    json: async () => ({error: {message: 'bad'}})}));
  assert.deepEqual(bare, {status: 400, code: '', message: 'bad'});
});

test('syncOutbox marks a 409 answer_conflict and later same-ask items as conflict without retrying', async () => {
  const askItem = (id, created, choice, base, commentId = 'c1') => ({
    id, created, method: 'PATCH', answer_for: commentId,
    url: `https://review.test/v/1/api/comments/${commentId}`, token: 'video-token',
    body: {answer: {choice, by: 'Cat'}, base}, error: null,
  });
  const outbox = memoryOutbox([
    askItem('a1', 1, 'Use the other take', 0, 'c1'),
    askItem('a2', 2, 'Keep', 1, 'c1'),
    askItem('other', 3, 'Yes', 0, 'c2'),
  ]);
  const sent = [];
  const first = await syncOutbox(outbox, async (item) => {
    sent.push(item.id);
    if (item.id === 'a1') {
      return {status: 409, code: 'answer_conflict', message: 'Answered on another device: Keep.'};
    }
    return {status: 200, code: '', message: ''};
  });
  assert.deepEqual(sent, ['a1', 'other']);
  assert.deepEqual(first, {sent: 1, failed: 2, waiting: 0});
  assert.equal(outbox.notes.get('a1').error, 'Answered on another device: Keep.');
  assert.equal(outbox.notes.get('a1').conflict, true);
  assert.equal(outbox.notes.get('a2').error, 'Answered on another device: Keep.');
  assert.equal(outbox.notes.get('a2').conflict, true);
  assert.equal(outbox.notes.has('other'), false);

  const second = await syncOutbox(outbox, async (item) => {
    sent.push(item.id);
    return {status: 200, code: '', message: ''};
  });
  assert.deepEqual(second, {sent: 0, failed: 2, waiting: 0});
  assert.deepEqual(sent, ['a1', 'other']);
});

test('client ids, sizes, storage text, page addresses and pending rows', () => {
  const id = newClientId();
  assert.match(id, /^[0-9a-f]{32}$/);
  assert.notEqual(newClientId(), id);
  assert.equal(bytesText(21_400_000), '21 MB');
  assert.equal(bytesText(4_250_000), '4.3 MB');
  assert.equal(bytesText(1_500_000_000), '1.5 GB');
  assert.equal(bytesText(31_400), '31 KB');
  assert.equal(storageText({usage: 42e6, quota: 1.2e9}, true),
    'Using 42 MB of about 1.2 GB on this device. Kept until you remove it.');
  assert.match(storageText({usage: 42e6}, false), /may clear it/);
  assert.equal(storageText(undefined, false), '');
  assert.deepEqual(offlineUrls('v/2/', 'tok', {series: null}),
    {data: ['v/2/api/review'], media: 'v/2/media?t=tok'});
  assert.deepEqual(offlineUrls('', 'tok', {series: {current: 3, project: 'p'}}), {
    data: ['api/review', 'api/review?version=3', 'api/removed?version=3', 'api/words?version=3',
      'api/video-map?version=3', 'api/captions?version=3'],
    media: 'media?version=3&t=tok',
  });
  const row = pendingComment(note('a', 1, {error: 'refused'}));
  assert.equal(row.end_frame, null);
  assert.equal(row.start_frame, 1);
  assert.equal(row.pending, true);
  assert.equal(row.error, 'refused');
});

test('offline covers include every mockup with its token, prefix and selected version', () => {
  for (const prefix of ['', 'v/2/']) {
    for (const current of [null, 3]) {
      const review = {series: current === null ? null : {current}, cover: {parts: {
        feed: [{url: 'api/cover-feed?i=0'}],
      }, mockups: [
        {url: 'api/cover-mockup?view=feed-1'}, {url: 'api/cover-mockup?view=grid'},
      ]}};
      const urls = offlineUrls(prefix, 'cover-token', review);
      const version = current === null ? '' : '&version=3';
      assert.ok(urls.data.includes(`${prefix}api/cover-mockup?view=feed-1${version}&t=cover-token`));
      assert.ok(urls.data.includes(`${prefix}api/cover-mockup?view=grid${version}&t=cover-token`));
      assert.equal(urls.data.some((url) => /cover-(compose|feed)/u.test(url)), false);

      // Flat cover library feed is not downloaded for offline review either.
      const flat = {series: current === null ? null : {current}, cover: {
        mockups: [],
        feed: [
          {url: 'api/cover-feed?i=0', tile: [103, 209, 203, 343], width: 306, height: 640},
          {url: 'api/cover-feed?i=1', tile: [103, 209, 203, 343], width: 306, height: 640},
        ],
      }};
      const flatUrls = offlineUrls(prefix, 'cover-token', flat);
      assert.equal(flatUrls.data.some((url) => /cover-feed/u.test(url)), false);
    }
  }
});

function worker() {
  const listeners = {};
  const context = vm.createContext({
    self: {addEventListener: (name, handler) => { listeners[name] = handler; }, location: {origin: 'https://review.test'}},
    caches: {open: async () => ({keys: async () => [], match: async () => undefined})},
    Response, Headers, Blob, URL, setTimeout, clearTimeout, Promise, Date,
  });
  const source = readFileSync(new URL('../../src/yap_studio/review/static/sw.js', import.meta.url), 'utf8');
  vm.runInContext(`${source}\nglobalThis.exported = {parseRange, rangedResponse, dataKey};`, context);
  return {...context.exported, listeners};
}

test('the worker answers byte ranges from a saved video the way iOS asks for them', async () => {
  const {rangedResponse} = worker();
  // The worker runs in its own realm; copy results so deepEqual compares plain objects.
  const parseRange = (header, size) => {
    const range = worker().parseRange(header, size);
    return range && {...range};
  };
  assert.deepEqual(parseRange('bytes=0-1', 10), {start: 0, end: 1});
  assert.deepEqual(parseRange('bytes=4-', 10), {start: 4, end: 9});
  assert.deepEqual(parseRange('bytes=-3', 10), {start: 7, end: 9});
  assert.deepEqual(parseRange('bytes=8-100', 10), {start: 8, end: 9});
  for (const bad of ['bytes=10-', 'bytes=5-2', 'bytes=-0', 'bytes=-', 'items=0-1', 'bytes=0-1,3-4']) {
    assert.equal(parseRange(bad, 10), null, bad);
  }
  const saved = () => new Response(new Blob(['0123456789']), {headers: {'Content-Type': 'video/mp4'}});
  const probe = await rangedResponse(saved(), 'bytes=0-1');
  assert.equal(probe.status, 206);
  assert.equal(probe.headers.get('Content-Range'), 'bytes 0-1/10');
  assert.equal(probe.headers.get('Content-Length'), '2');
  assert.equal(probe.headers.get('Accept-Ranges'), 'bytes');
  assert.equal(probe.headers.get('Content-Type'), 'video/mp4');
  assert.equal(await probe.text(), '01');
  const tail = await rangedResponse(saved(), 'bytes=6-');
  assert.equal(await tail.text(), '6789');
  const whole = await rangedResponse(saved(), null);
  assert.equal(whole.status, 200);
  assert.equal(whole.headers.get('Content-Length'), '10');
  const refused = await rangedResponse(saved(), 'bytes=20-');
  assert.equal(refused.status, 416);
  assert.equal(refused.headers.get('Content-Range'), 'bytes */10');
});

test('the worker keys saved data by address and token', () => {
  const {dataKey} = worker();
  const key = (url, token) => dataKey({url, headers: new Headers(token ? {'X-Yap-Token': token} : {})});
  assert.equal(key('https://review.test/v/1/api/review?version=2', 'abc'),
    'https://review.test/v/1/api/review?t=abc&version=2');
  assert.equal(key('https://review.test/v/1/?t=abc#list=x'), 'https://review.test/v/1/?t=abc');
  assert.equal(key('https://review.test/v/1/?t=abc', 'abc'), key('https://review.test/v/1/?t=abc'));
  // Every version shows the same page file, so a Home Screen launch finds the saved page.
  assert.equal(key('https://review.test/?t=abc&version=3'), 'https://review.test/?t=abc');
  assert.equal(key('https://review.test/api/review?version=3', 'abc'),
    'https://review.test/api/review?t=abc&version=3');
  assert.notEqual(key('https://review.test/api/review', 'one'), key('https://review.test/api/review', 'two'));
});

test('the worker serves saved mockups like thumbnails, isolated by token, version and view', async () => {
  const source = readFileSync(new URL('../../src/yap_studio/review/static/sw.js', import.meta.url), 'utf8');
  const listeners = {};
  const saved = new Map();
  const context = vm.createContext({
    self: {addEventListener: (name, handler) => { listeners[name] = handler; },
      location: {origin: 'https://review.test'}},
    caches: {open: async () => ({keys: async () => [],
      match: async (key) => saved.get(key)?.clone(),
      put: async (key, response) => saved.set(key, response.clone())})},
    fetch: async () => { throw new TypeError('offline'); },
    Response, Headers, Blob, URL, setTimeout, clearTimeout, Promise, Date,
  });
  vm.runInContext(source, context);
  for (const prefix of ['', '/v/2']) {
    const base = `https://review.test${prefix}/api/cover-mockup`;
    saved.set(`${base}?t=one&version=3&view=grid`, new Response('grid image'));
    const request = async (query, token) => {
      let response;
      listeners.fetch({request: {method: 'GET', url: `${base}?${query}`,
        headers: new Headers(token ? {'X-Yap-Token': token} : {})},
      respondWith: (value) => { response = value; }, waitUntil() {}});
      assert.ok(response, 'mockup requests are handled by the worker');
      return response;
    };
    for (const token of [null, 'one']) {
      const response = await request(`view=grid&version=3${token ? '' : '&t=one'}`, token);
      assert.equal(response.headers.get('X-Yap-Offline'), '1');
      assert.equal(await response.text(), 'grid image');
    }
    for (const query of ['view=grid&version=3&t=two', 'view=grid&version=2&t=one',
      'view=feed-1&version=3&t=one']) {
      await assert.rejects(() => request(query), /offline/);
    }
  }
});

test('offline polls answered from the saved copy do not re-render; a live answer does', async () => {
  const source = readFileSync(new URL('../../src/yap_studio/review/static/app.mjs', import.meta.url), 'utf8');
  const code = source.slice(source.indexOf('async function refreshReview('),
    source.indexOf('function setComposeKind('));
  const saved = {text: 'notes', media_changed: false, comments: [], previous: null, findings: null,
    series: null, home: null, text_hook: null, decision: null};
  const renders = [];
  const context = vm.createContext({
    review: structuredClone(saved), offline: true, approvedVersion: null, composeBusy: false,
    editState: null, answerBusy: false, tasteSaving: new Set(), voiceFixSaving: new Set(),
    askSaving: new Set(),
    refreshPending: false, switchingVersion: false, loadVersion: 0, refreshStatusError: false,
    selectedVersion: null, document: {visibilityState: 'visible', activeElement: null},
    tasteWordingFocused: () => false, showStatus() {}, versionUrl: (path) => path,
    live: false,
    api: async () => {
      if (context.live) context.offline = false;
      return structuredClone(saved);
    },
    renderReview: (fresh) => renders.push(fresh),
  });
  vm.runInContext(`${code}\nglobalThis.refresh = refreshReview;`, context);
  await context.refresh();
  await context.refresh();
  assert.equal(renders.length, 0, 'a typed range note survives cached polls');
  context.live = true;
  await context.refresh();
  assert.equal(renders.length, 1, 'reconnecting renders the live review once');
});

test('a full cache still returns the live answer, without the saved mark', async () => {
  const source = readFileSync(new URL('../../src/yap_studio/review/static/sw.js', import.meta.url), 'utf8');
  for (const full of [true, false]) {
    const context = vm.createContext({
      self: {addEventListener() {}, location: {origin: 'https://review.test'}},
      caches: {open: async () => ({keys: async () => [], match: async () => undefined,
        put: async () => { if (full) throw new DOMException('full', 'QuotaExceededError'); }})},
      fetch: async () => new Response('<html>', {status: 200, headers: {'Content-Type': 'text/html'}}),
      Response, Headers, Blob, URL, setTimeout, clearTimeout, Promise, Date, DOMException,
    });
    vm.runInContext(`${source}\nglobalThis.networkFirst = networkFirst;`, context);
    const response = await context.networkFirst({request: {}, waitUntil() {}}, 'yap-data', 'k');
    assert.equal(response.status, 200);
    assert.equal(await response.text(), '<html>');
    assert.equal(response.headers.get('X-Yap-Saved'), full ? null : '1');
  }
});
