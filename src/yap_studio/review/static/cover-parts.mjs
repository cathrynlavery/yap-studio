// Cover choices stay in the same shape as the approval API.
export function defaultSelection(parts) {
  const chosen = parts.chosen;
  if (chosen && parts.looks.some((look) => look.id === chosen.look)) {
    return chosen.words && parts.words.some((words) => words.id === chosen.words
      && JSON.stringify(words.lines) === JSON.stringify(chosen.lines))
      ? {look: chosen.look, words: chosen.words} : {look: chosen.look, lines: [...chosen.lines]};
  }
  const look = parts.looks.find((item) => item.id === parts.selected?.look) ?? parts.looks[0];
  const words = parts.words.find((item) => item.id === parts.selected?.words)?.id
    ?? look.words ?? parts.words[0].id;
  return {look: look.id, words};
}

export function composeUrl(choice, token = '') {
  const query = new URLSearchParams({look: choice.look});
  if (choice.words != null) query.set('words', choice.words);
  else query.set('lines', JSON.stringify(choice.lines));
  if (token) query.set('t', token);
  return `api/cover-compose?${query}`;
}

export function typedLines(text) {
  const rows = text.split(/\r?\n/u);
  const lines = rows.map((line) => line.trim());
  if (lines.length < 1 || lines.length > 4 || lines.some((line) => !line
      || [...line].length > 80) || rows.some((line) => /[\p{Cc}\p{Cs}\u2028\u2029]/u.test(line))) {
    throw new Error('Use 1 to 4 non-empty lines, up to 80 characters each.');
  }
  return lines;
}

export function selectionLines(parts, choice) {
  return choice.lines ?? parts.words.find((item) => item.id === choice.words).lines;
}

export function notePrefix(label, lines) {
  return `[Look: ${label} · Words: "${lines.join(' / ')}"] `;
}

export function tilePercent({tile: [x0, y0, x1, y1], width, height}) {
  return {left: `${100 * x0 / width}%`, top: `${100 * y0 / height}%`,
    width: `${100 * (x1 - x0) / width}%`, height: `${100 * (y1 - y0) / height}%`};
}

export function miniPreviewVisible({hasImage, inView, blocked}) {
  return Boolean(hasImage) && inView === false && !blocked;
}

export function mountCoverParts({parts, root, image, token, prefix = '', onChange = () => {},
  isBlocked = () => false}) {
  let selection = defaultSelection(parts);
  let shown = null;
  let generation = 0;
  let busy = true;
  let disposed = false;
  let frozen = false;
  const make = (tag, text, className) => {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (className) node.className = className;
    return node;
  };
  root.hidden = false;
  root.replaceChildren(make('h2', 'Mix and match'));
  const status = make('p', '', 'cover-parts-status');
  status.setAttribute('role', 'status');
  status.setAttribute('aria-live', 'polite');
  const looks = make('div', '', 'cover-parts-looks');
  const words = make('div', '', 'cover-parts-words');
  const summary = make('p', '', 'cover-parts-summary');
  const label = make('label', 'Type your own');
  const textarea = make('textarea');
  textarea.rows = 4;
  if (selection.lines) textarea.value = selection.lines.join('\n');
  textarea.setAttribute('aria-label', 'Type your own words, one line per row');
  textarea.placeholder = 'One line per row (up to 4)';
  label.append(textarea);
  const error = make('p', '', 'cover-parts-error');
  error.setAttribute('role', 'alert');
  const use = make('button', 'Use these words');
  use.type = 'button';
  const discover = make('div', '', 'cover-parts-discover');
  root.append(status, make('h3', 'Pick the look'), looks, make('h3', 'Pick the words'),
    words, summary, discover, label, error, use);
  let inView = null;
  let mini = null;
  let miniImage = null;
  let miniLoading = null;
  let intersection = null;
  let mutations = null;
  function updateMini() {
    if (!mini || disposed) return;
    const dialogOpen = [...document.querySelectorAll('dialog[open], [role="dialog"]')]
      .some((dialog) => !dialog.hidden && dialog.getClientRects().length > 0);
    const visible = miniPreviewVisible({hasImage: shown, inView,
      blocked: isBlocked() || dialogOpen});
    if (mini.hidden === visible) mini.hidden = !visible;
    if (miniLoading.hidden !== !busy) miniLoading.hidden = !busy;
    mini.setAttribute('aria-busy', String(busy));
  }
  if (typeof IntersectionObserver === 'function') {
    mini = make('button', '', 'cover-parts-mini');
    mini.type = 'button';
    mini.hidden = true;
    mini.setAttribute('aria-label', 'Show the full cover');
    miniImage = make('img');
    miniImage.alt = '';
    miniLoading = make('span', 'Rendering…', 'cover-parts-mini-loading');
    miniLoading.setAttribute('aria-hidden', 'true');
    mini.append(miniImage, miniLoading);
    mini.addEventListener('click', () => image.scrollIntoView({block: 'center'}));
    document.body.append(mini);
    intersection = new IntersectionObserver((entries) => {
      const entry = entries.find((item) => item.target === image);
      if (entry) inView = entry.isIntersecting;
      updateMini();
    });
    intersection.observe(image);
    if (typeof MutationObserver === 'function') {
      mutations = new MutationObserver(updateMini);
      mutations.observe(document.body, {subtree: true, childList: true, attributes: true,
        attributeFilter: ['hidden', 'open']});
    }
  }
  const lookButtons = [];
  const wordButtons = [];
  const tiles = [];
  for (const look of parts.looks) {
    const button = make('button', '', 'cover-parts-look');
    button.type = 'button';
    const thumb = make('img');
    thumb.loading = 'lazy';
    thumb.alt = look.label;
    thumb.src = prefix + composeUrl({look: look.id, words: look.words ?? parts.words[0].id}, token);
    button.append(thumb, make('span', look.label));
    button.addEventListener('click', () => select({...selection, look: look.id}));
    looks.append(button);
    lookButtons.push([look.id, button]);
  }
  for (const wording of parts.words) {
    const button = make('button', wording.lines.join(' / '));
    button.type = 'button';
    button.addEventListener('click', () => select({look: selection.look, words: wording.id}));
    words.append(button);
    wordButtons.push([wording.id, button]);
  }
  for (const [index, feed] of (parts.feed ?? []).entries()) {
    const figure = make('figure');
    const frame = make('div', '', 'cover-parts-feed');
    const background = make('img');
    background.src = prefix + `${feed.url}${feed.url.includes('?') ? '&' : '?'}t=${encodeURIComponent(token)}`;
    background.alt = `Discover ${index + 1} feed`;
    background.loading = 'lazy';
    background.width = feed.width;
    background.height = feed.height;
    const overlay = make('img', '', 'cover-parts-tile');
    overlay.alt = 'Selected cover in feed';
    overlay.hidden = true;
    Object.assign(overlay.style, tilePercent(feed));
    frame.append(background, overlay);
    figure.append(frame, make('figcaption', `Discover ${index + 1}`));
    discover.append(figure);
    tiles.push(overlay);
  }
  function controls() {
    for (const [id, button] of lookButtons) {
      button.setAttribute('aria-pressed', String(id === selection.look));
      button.disabled = frozen;
    }
    for (const [id, button] of wordButtons) {
      button.setAttribute('aria-pressed', String(id === selection.words));
      button.disabled = frozen;
    }
    textarea.disabled = use.disabled = frozen;
    use.setAttribute('aria-pressed', String(selection.words == null));
    const look = parts.looks.find((item) => item.id === selection.look);
    summary.textContent = `Look: ${look.label} · Words: ${selectionLines(parts, selection).join(' / ')}`;
  }
  async function select(choice, force = false) {
    if (disposed || (frozen && !force)) return;
    selection = choice;
    const request = ++generation;
    busy = true;
    status.textContent = 'Rendering…';
    controls();
    updateMini();
    onChange();
    const url = prefix + composeUrl(choice, token);
    try {
      const response = await fetch(url);
      if (!response.ok) {
        const payload = await response.json();
        throw new Error(payload.error?.message || 'Could not render this cover.');
      }
      const preview = new Image();
      await new Promise((resolve, reject) => {
        preview.onload = resolve;
        preview.onerror = () => reject(new Error('Could not load the rendered cover.'));
        preview.src = url;
      });
      if (disposed || request !== generation) return;
      image.src = url;
      if (miniImage) miniImage.src = url;
      shown = choice;
      for (const tile of tiles) { tile.src = url; tile.hidden = false; }
      status.textContent = '';
    } catch (failure) {
      if (disposed || request !== generation) return;
      status.textContent = failure.message;
      if (shown) { selection = shown; controls(); }
    } finally {
      if (!disposed && request === generation) { busy = false; updateMini(); onChange(); }
    }
  }
  textarea.addEventListener('input', () => {
    try { typedLines(textarea.value); error.textContent = ''; }
    catch (failure) { error.textContent = failure.message; }
  });
  use.addEventListener('click', () => {
    try {
      const lines = typedLines(textarea.value);
      error.textContent = '';
      void select({look: selection.look, lines});
    } catch (failure) { error.textContent = failure.message; }
  });
  // Defer notifications until the caller has stored the controller.
  queueMicrotask(() => { if (!disposed) void select(selection); });
  return {
    choice: () => shown,
    ready: () => !busy && shown !== null,
    freeze: (value) => { frozen = value; controls(); },
    show: (chosen) => {
      const choice = defaultSelection({...parts, chosen});
      textarea.value = choice.lines?.join('\n') ?? '';
      error.textContent = '';
      return select(choice, true);
    },
    prefix: () => {
      if (!shown) return '';
      const current = shown;
      const look = parts.looks.find((item) => item.id === current.look);
      return notePrefix(look.label, selectionLines(parts, current));
    },
    dispose: () => {
      disposed = true;
      generation += 1;
      intersection?.disconnect();
      mutations?.disconnect();
      mini?.remove();
    },
  };
}
