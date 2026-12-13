function formatLength(seconds) {
  if (seconds < 60) return `${seconds} s`;
  const total = Math.round(seconds);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${String(secs).padStart(2, '0')}`;
}

function defaultStorage() {
  try {
    return globalThis.sessionStorage;
  } catch {
    return null;
  }
}

export function briefRows(brief) {
  if (!brief) return [];
  const rows = [];
  if (brief.point) rows.push(['Point', brief.point]);
  if (brief.audience) rows.push(["Who it's for", brief.audience]);
  if (brief.hook) rows.push(['Hook', brief.hook]);
  if (brief.ask) rows.push(['Ask', brief.ask]);
  if (Array.isArray(brief.platforms) && brief.platforms.length) {
    rows.push(['Platform', brief.platforms.join(', ')]);
  }
  if (typeof brief.length_s === 'number' && Number.isFinite(brief.length_s) && brief.length_s > 0) {
    rows.push(['Length', formatLength(brief.length_s)]);
  }
  if (Array.isArray(brief.must_say) && brief.must_say.length) {
    rows.push(['Must say', [...brief.must_say]]);
  }
  return rows;
}

export function briefVersionLine(brief) {
  if (!brief) return null;
  if (brief.made_under === null) return 'This version was made before the brief was written.';
  if (typeof brief.made_under === 'number' && brief.made_under < brief.revision) {
    return `This version was made under brief revision ${brief.made_under}; the brief is now at revision ${brief.revision}.`;
  }
  return null;
}

export function briefChecksLine(checks) {
  if (!checks || typeof checks !== 'object' || Array.isArray(checks)) return null;
  if (typeof checks.total !== 'number' || !Number.isFinite(checks.total) || checks.total <= 0) {
    return null;
  }
  const missing = Array.isArray(checks.missing) ? checks.missing : [];
  if (!missing.length) return `Brief: all ${checks.total} met.`;
  const met = typeof checks.met === 'number' && Number.isFinite(checks.met) ? checks.met : 0;
  return `Brief: ${met} of ${checks.total} met. Missing: ${missing.join(', ')}.`;
}

export function renderBrief(panel, brief, seriesId, storage = defaultStorage()) {
  if (!brief) {
    panel.hidden = true;
    panel.replaceChildren();
    delete panel.dataset.briefRevision;
    return;
  }
  const node = (tag, text, className) => {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
  };
  const summary = node('summary', '', 'brief-summary');
  summary.append(
    node('span', 'Brief', 'brief-label'),
    node('span', brief.point || 'No point yet', 'brief-point'),
  );
  if (!brief.approved) summary.append(node('span', 'Not approved', 'brief-tag'));
  const versionLine = briefVersionLine(brief);
  if (versionLine) summary.append(node('strong', versionLine, 'brief-checks brief-checks-missed'));
  const checksLine = briefChecksLine(brief.checks);
  if (checksLine) {
    const hasMissing = Array.isArray(brief.checks?.missing) && brief.checks.missing.length > 0;
    summary.append(
      node('span', checksLine, hasMissing ? 'brief-checks brief-checks-missed' : 'brief-checks'),
    );
  }

  const children = [summary];
  const rows = briefRows(brief);
  if (rows.length) {
    const list = node('dl', '', 'brief-rows');
    for (const [label, value] of rows) {
      list.append(node('dt', label));
      const dd = node('dd');
      if (Array.isArray(value)) {
        const ul = node('ul', '', 'brief-must-say');
        for (const line of value) ul.append(node('li', line));
        dd.append(ul);
      } else {
        dd.textContent = value;
      }
      list.append(dd);
    }
    children.push(list);
  }
  panel.hidden = false;
  panel.replaceChildren(...children);

  const revision = String(brief.revision);
  if (panel.dataset.briefRevision !== revision) {
    const key = `yap-brief-seen:${seriesId}:${brief.revision}`;
    let seen = false;
    try {
      seen = Boolean(storage?.getItem(key));
      if (!seen) storage?.setItem(key, '1');
    } catch {
      seen = false;
    }
    panel.open = !seen && !globalThis.matchMedia?.('(max-width: 480px)').matches;
    panel.dataset.briefRevision = revision;
  }
}
