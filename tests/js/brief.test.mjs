import test from 'node:test';
import assert from 'node:assert/strict';
import {briefRows, briefVersionLine, renderBrief} from '../../src/yap_studio/review/static/brief.mjs';

class Node {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.hidden = false;
    this.open = false;
    this.dataset = {};
    this.className = '';
    this.textContent = '';
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
}

function makeStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => { map.set(key, String(value)); },
    dump: () => Object.fromEntries(map),
  };
}

function find(tag, root) {
  return root.children.flatMap((node) => [
    ...(node.tagName === tag ? [node] : []),
    ...find(tag, node),
  ]);
}

const sampleBrief = {
  revision: 2,
  approved: false,
  approved_at: null,
  point: 'Show why short feedback loops beat big rewrites',
  audience: 'Solo creators shipping weekly videos',
  hook: 'Cut the intro before you touch the script',
  ask: 'Try one rough cut today',
  platforms: ['YouTube Shorts', 'Instagram Reels'],
  length_s: 90,
  must_say: ['Keep the first take', 'Review on your phone'],
  notes: 'Internal reminder not shown in review',
  made_under: 1,
};

test('briefRows orders set fields, formats 90 s as 1:30, and omits notes', () => {
  assert.deepEqual(briefRows(sampleBrief), [
    ['Point', 'Show why short feedback loops beat big rewrites'],
    ["Who it's for", 'Solo creators shipping weekly videos'],
    ['Hook', 'Cut the intro before you touch the script'],
    ['Ask', 'Try one rough cut today'],
    ['Platform', 'YouTube Shorts, Instagram Reels'],
    ['Length', '1:30'],
    ['Must say', ['Keep the first take', 'Review on your phone']],
  ]);
  assert.deepEqual(briefRows({length_s: 45, notes: 'hidden'}), [
    ['Length', '45 s'],
  ]);
});

test('briefVersionLine handles pre-brief, older revision, and current revision', () => {
  assert.equal(
    briefVersionLine({revision: 2, made_under: null}),
    'This version was made before the brief was written.',
  );
  assert.equal(
    briefVersionLine({revision: 3, made_under: 1}),
    'This version was made under brief revision 1; the brief is now at revision 3.',
  );
  assert.equal(briefVersionLine({revision: 2, made_under: 2}), null);
});

test('renderBrief renders must-say list, approval tag, fold behavior, and null hide', () => {
  globalThis.document = {createElement: (tag) => new Node(tag)};
  const panel = new Node('details');
  const storage = makeStorage();

  // First render opens and marks seen.
  renderBrief(panel, sampleBrief, 'series-1', storage);
  assert.equal(panel.hidden, false);
  assert.equal(panel.open, true);
  assert.equal(storage.getItem('yap-brief-seen:series-1:2'), '1');

  const summary = find('summary', panel)[0];
  assert.deepEqual(
    find('span', summary).map((node) => node.textContent),
    ['Brief', sampleBrief.point, 'Not approved'],
  );
  assert.deepEqual(
    find('dt', panel).map((node) => node.textContent),
    ['Point', "Who it's for", 'Hook', 'Ask', 'Platform', 'Length', 'Must say'],
  );
  assert.deepEqual(
    find('li', panel).map((node) => node.textContent),
    ['Keep the first take', 'Review on your phone'],
  );
  assert.equal(
    find('p', panel)[0].textContent,
    'This version was made under brief revision 1; the brief is now at revision 2.',
  );

  // User closes panel; re-rendering same revision keeps it closed.
  panel.open = false;
  renderBrief(panel, {...sampleBrief, approved: true, made_under: 2}, 'series-1', storage);
  assert.equal(panel.open, false);
  assert.deepEqual(
    find('span', find('summary', panel)[0]).map((node) => node.textContent),
    ['Brief', sampleBrief.point],
  );
  assert.equal(find('p', panel).length, 0);

  // A new revision opens again and marks the new revision seen.
  renderBrief(panel, {...sampleBrief, revision: 3, approved: true, made_under: 3}, 'series-1', storage);
  assert.equal(panel.open, true);
  assert.equal(storage.getItem('yap-brief-seen:series-1:3'), '1');

  // Fresh panel with already-seen revision starts folded.
  const freshPanel = new Node('details');
  renderBrief(freshPanel, {...sampleBrief, revision: 3, approved: true, made_under: 3}, 'series-1', storage);
  assert.equal(freshPanel.open, false);

  // Storage errors are ignored and panel opens.
  const brokenStorage = {
    getItem() { throw new Error('blocked'); },
    setItem() { throw new Error('blocked'); },
  };
  const fallbackPanel = new Node('details');
  renderBrief(fallbackPanel, {revision: 1, approved: true, made_under: 1}, 'series-1', brokenStorage);
  assert.equal(fallbackPanel.open, true);
  assert.equal(find('span', find('summary', fallbackPanel)[0])[1].textContent, 'No point yet');

  // Null brief hides panel and clears children.
  renderBrief(panel, null, 'series-1', storage);
  assert.equal(panel.hidden, true);
  assert.equal(panel.children.length, 0);
});
