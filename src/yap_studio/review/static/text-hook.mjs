export function renderTextHook(panel, plan, save, disabled = false, file = false) {
  panel.replaceChildren();
  panel.hidden = !plan;
  if (!plan) return;
  const node = (tag, text) => {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    return element;
  };
  const heading = node('h2', file ? 'Text hook' : plan.kind === 'opening' ? 'Opening title' : 'Short label');
  heading.id = 'text-hook-heading';
  panel.append(heading);
  if (plan.chosen && !file) {
    panel.append(node('p', plan.chosen));
    return;
  }
  panel.append(node('p', file ? 'Pick an idea, edit the hook or write your own.' : 'Pick an idea or write your own.'));
  const choices = node('div');
  choices.className = 'text-hook-ideas';
  const label = node('label', 'Your text');
  label.setAttribute('for', 'text-hook-text');
  const input = node('textarea');
  input.id = 'text-hook-text';
  input.rows = 2;
  input.maxLength = file || plan.kind === 'opening' ? 1000 : 80;
  input.defaultValue = input.value = plan.chosen ?? '';
  const use = node('button', file ? 'Approve hook' : 'Use this');
  use.type = 'button';
  use.className = 'primary';
  use.disabled = disabled || !input.value.trim();
  const note = node('textarea');
  note.rows = 2;
  note.maxLength = 4000;
  note.id = 'hook-note';
  const send = node('button', 'Send notes');
  const scrap = node('button', 'Scrap');
  note.disabled = scrap.disabled = disabled;
  send.disabled = true;
  note.addEventListener('input', () => {
    const writing = Boolean(note.value.trim());
    send.disabled = disabled || !writing;
    scrap.disabled = disabled || writing;
    use.disabled = disabled || writing || !input.value.trim();
  });
  const error = node('p');
  error.setAttribute('role', 'alert');
  error.className = 'form-error';
  let source = plan.chosen && plan.source === 'idea' ? 'idea' : 'typed';
  const buttons = plan.ideas.map((idea) => {
    const button = node('button', idea);
    button.type = 'button';
    button.disabled = disabled;
    button.setAttribute('aria-pressed', String(source === 'idea' && idea === plan.chosen));
    button.addEventListener('click', () => {
      input.value = idea;
      source = 'idea';
      for (const item of buttons) item.setAttribute('aria-pressed', String(item === button));
      use.disabled = disabled || Boolean(note.value.trim());
    });
    return button;
  });
  input.disabled = disabled;
  input.addEventListener('input', () => {
    source = 'typed';
    for (const item of buttons) item.setAttribute('aria-pressed', 'false');
    use.disabled = disabled || Boolean(note.value.trim()) || !input.value.trim() || input.value.trim().length > input.maxLength;
  });
  async function decide(state) {
    const controls = [use, input, note, send, scrap, ...buttons].filter((item) => !item.disabled);
    for (const item of controls) item.disabled = true;
    try {
      if (file) {
        await save({state, text: state === 'sent' ? note.value : input.value,
          source: state === 'sent' ? 'typed' : source});
      } else {
        const text = input.value.trim();
        await save({text_hook: {text, source}});
        renderTextHook(panel, {...plan, chosen: text, source}, save, disabled);
      }
    } catch (failure) {
      error.textContent = failure.message;
      for (const item of controls) item.disabled = false;
    }
  }
  use.addEventListener('click', () => !use.disabled && decide('approved'));
  choices.append(...buttons);
  panel.append(choices, label, input);
  if (file) {
    const actions = node('div');
    actions.className = 'form-actions';
    actions.append(use, scrap);
    const noteLabel = node('label', 'Note for the editor');
    noteLabel.setAttribute('for', note.id);
    scrap.addEventListener('click', () => decide('scrapped'));
    send.addEventListener('click', () => decide('sent'));
    panel.append(actions, noteLabel, note, send);
  } else panel.append(use);
  panel.append(error);
}
