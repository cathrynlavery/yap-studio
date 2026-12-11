// The review list: download every video for offline review and sync notes saved offline.
import {keepSyncing, mountOfflineTools, offlineUrls, openOutbox, refreshWorker} from './offline.mjs';

const listToken = new URLSearchParams(location.search).get('t');

function fromVideoNumber(hash) {
  const value = new URLSearchParams(String(hash ?? '').replace(/^#/, '')).get('from');
  return value && /^[1-9][0-9]*$/.test(value) ? Number(value) : null;
}

function listItems() {
  return [...document.querySelectorAll('.review-list li, .cover-grid li')]
    .filter((item) => !item.classList?.contains('review-cover-group')
      && !item.classList?.contains('review-shorts-group'));
}

function highlightReturnedRow() {
  const number = fromVideoNumber(location.hash);
  if (number === null) return null;
  // Keep the return marker out of a link copied from the address bar.
  try { history.replaceState(null, '', location.pathname + location.search); } catch { /* Best effort. */ }
  const prefix = `v/${number}/`;
  const row = listItems().find((item) => {
    const link = item.querySelector('a');
    const href = link?.getAttribute ? (link.getAttribute('href') ?? '') : (link?.href ?? '');
    return href.startsWith(prefix);
  });
  if (!row) return null;
  const details = row.closest?.('details');
  if (details) details.open = true;
  row.classList.add('review-here');
  row.setAttribute('aria-current', 'true');
  row.scrollIntoView?.({block: 'center'});
  return row;
}

document.addEventListener('click', async (event) => {
  const button = event.target.closest('.review-unscrap');
  if (!button || button.disabled) return;
  button.disabled = true;
  const {video: n, token} = button.dataset;
  try {
    const response = await fetch(`v/${n}/api/scrap`, {
      method: 'DELETE', headers: {'X-Yap-Token': token},
    });
    if (!response.ok) throw new Error(`Request failed (${response.status})`);
    location.reload();
  } catch {
    button.disabled = false;
    button.textContent = 'Could not undo. Try again';
  }
});

async function getJson(url, token) {
  const response = await fetch(url, {headers: {'X-Yap-Token': token}});
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  return response.json();
}

function rows() {
  return listItems().map((row) => {
    let label = row.querySelector('.offline-state');
    if (!label) {
      label = document.createElement('span');
      label.className = 'offline-state muted';
      (row.querySelector('.review-details') ?? row.querySelector('a'))?.append(label);
    }
    return {page: row.querySelector('a').href.split('#')[0],
      show: (text) => { label.textContent = text; }};
  });
}

async function entries() {
  const listing = await getJson('api/list', listToken);
  return Promise.all(listing.videos.map(async (video) => {
    const page = video.url.split('#')[0];
    const token = new URL(page, location.href).searchParams.get('t');
    const prefix = `v/${video.number}/`;
    const review = await getJson(`${prefix}api/review`, token);
    return {page, token, ...offlineUrls(prefix, token, review),
      extra: [`${prefix}api/thumbnail?t=${encodeURIComponent(token)}`]};
  }));
}

async function start() {
  highlightReturnedRow();
  if (!listToken) return;
  await refreshWorker().catch(() => false);
  mountOfflineTools(document.getElementById('offline-tools'), {pages: rows, entries}, {all: true, shell: [
    [`${location.pathname}${location.search}`, listToken], ['api/list', listToken]]});
  const outbox = await openOutbox().catch(() => null);
  if (!outbox) return;
  const pending = document.getElementById('offline-pending');
  keepSyncing(outbox, async () => {
    const waiting = (await outbox.all()).length;
    pending.hidden = waiting === 0;
    pending.textContent = `${waiting} ${waiting === 1 ? 'note' : 'notes'} saved on this phone, waiting to sync.`;
  });
}

void start();
