/* Pickers: easier ways to fill in a field. Each one is built around an existing input, which keeps its id, name
   and value, so code that reads or sets the input needs to know nothing about it. */
window.Pickers = (() => {
  const native = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value');
  const read = (input) => native.get.call(input);
  const OTHER = '__other__';

  function make(tag, props = {}, ...children) {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
  }

  /** The field's own label, for controls that stand in for it. */
  function nameOf(input) {
    const label = input.closest('label')?.cloneNode(true);
    if (!label) return input.getAttribute('aria-label') || '';
    label.querySelectorAll('button, input, select, textarea, output, small, kbd').forEach((node) => node.remove());
    return label.textContent.trim().replace(/\s+/g, ' ');
  }

  /** Runs sync whenever the value changes; with true when code gave the field a new one. */
  function watch(input, sync) {
    Object.defineProperty(input, 'value', {
      configurable: true,
      get() { return read(this); },
      set(value) { const before = read(this); native.set.call(this, value); sync(read(this) !== before); },
    });
    input.addEventListener('input', () => sync());
    input.addEventListener('change', () => sync());
    new MutationObserver(() => sync()).observe(input, { attributes: true, attributeFilter: ['disabled'] });
    sync();
  }

  function commit(input, value) {
    native.set.call(input, value);
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function wrap(input, kind) {
    const box = make('span', { className: `picker picker-${kind}` });
    // A label names only its first control, which is no longer the input itself.
    if (!input.hasAttribute('aria-label')) input.setAttribute('aria-label', nameOf(input));
    input.replaceWith(box);
    return box;
  }

  /** The nearest number the input accepts, or null. */
  function accepted(input) {
    const typed = read(input).trim();
    if (input.type !== 'number') return typed || null;
    if (typed === '' || !Number.isFinite(Number(typed))) return null;
    const low = input.min === '' ? -Infinity : Number(input.min);
    const high = input.max === '' ? Infinity : Number(input.max);
    let value = Math.min(high, Math.max(low, Number(typed)));
    const step = Number(input.step || 1);
    if (step) {
      const from = Number.isFinite(low) ? low : 0;
      value = from + Math.round((value - from) / step) * step;
      if (value > high) value -= step;
    }
    return String(Number(value.toFixed(6)));
  }

  /** A list of sensible values, with "Other…" for typing one. options: values or [value, label] pairs, or a function
      that returns them. */
  function choices(input, options, { other = 'Other…', text = String } = {}) {
    const box = wrap(input, 'choices');
    const select = make('select', { className: 'picker-select' });
    select.setAttribute('aria-label', input.getAttribute('aria-label'));
    box.append(select, input);
    const number = input.type === 'number';
    let typing = false;   // the text box stands in the list's place
    let touched = false;  // something was typed in it
    let before = '';
    let arrows = false;   // the last key in the list was one that walks through it
    let walked = false;   // and it walked into "Other…"

    const inRange = (value) => !number || value === ''
      || ((input.min === '' || Number(value) >= Number(input.min)) && (input.max === '' || Number(value) <= Number(input.max)));
    function items() {
      const list = (typeof options === 'function' ? options() : options)
        .map((item) => (Array.isArray(item) ? [String(item[0]), item[1]] : [String(item), text(item)])).filter(([value]) => inRange(value));
      const value = read(input);
      if (!list.some(([known]) => known === value)) {
        const at = number && value !== '' ? list.findIndex(([known]) => known !== '' && Number(known) > Number(value)) : -1;
        list.splice(at < 0 ? list.length : at, 0, [value, value === '' ? 'Not set' : text(value)]);
      }
      return list;
    }
    function sync(set = false) {
      if (set && typing) { before = read(input); touched = false; }  // another animation was loaded meanwhile
      select.replaceChildren(...items().map(([value, label]) => new Option(label, value)), ...(other ? [new Option(other, OTHER)] : []));
      select.value = typing ? OTHER : read(input);
      select.disabled = input.disabled;
      // Both keep their room, so that nothing below moves away under a click that ends the typing.
      select.classList.toggle('picker-away', typing);
      input.classList.toggle('picker-away', !typing);
    }
    select.addEventListener('keydown', (event) => { arrows = /^(Arrow|Page|End)/.test(event.key); });
    select.addEventListener('pointerdown', () => { arrows = false; });
    select.addEventListener('change', () => {
      typing = select.value === OTHER;
      if (!typing) { commit(input, select.value); return; }
      walked = arrows;
      before = read(input);
      touched = false;
      sync();
      input.focus();
      input.select();
    });
    input.addEventListener('input', () => { touched = true; });
    input.addEventListener('blur', () => {
      if (!typing) return;
      typing = false;
      if (touched) commit(input, accepted(input) ?? before);
      else sync();
    });
    input.addEventListener('keydown', (event) => {
      if (!typing) return;
      // Walking on past the end of the list must not start changing the number; back up leads into the list again.
      const walking = walked && !touched && (event.key === 'ArrowDown' || event.key === 'ArrowUp');
      if (!walking && event.key !== 'Enter' && event.key !== 'Escape') return;
      event.preventDefault();  // not the form's or the dialog's
      event.stopPropagation();
      if (event.key === 'ArrowDown') return;
      const undo = event.key === 'Escape' && touched;
      const old = before;
      if (undo) { touched = false; native.set.call(input, old); }
      input.blur();
      if (undo) commit(input, old);  // whoever followed the typing hears that it is as it was
      select.focus();
    });
    watch(input, sync);
  }

  /** Random each time (-1), or a fixed number that can be rolled again. */
  function seed(input) {
    const box = wrap(input, 'seed');
    const select = make('select', { className: 'picker-select' }, new Option('Random each time', 'random'), new Option('Same every time', 'fixed'));
    select.setAttribute('aria-label', input.getAttribute('aria-label'));
    const again = make('button', { type: 'button', className: 'secondary small', textContent: 'New', title: 'Another random number' });
    box.append(select, input, again);
    const roll = () => commit(input, String(crypto.getRandomValues(new Uint32Array(1))[0]));
    select.addEventListener('change', () => (select.value === 'fixed' ? roll() : commit(input, '-1')));
    again.addEventListener('click', roll);
    input.addEventListener('blur', () => { if (!/^\d+$/.test(read(input).trim())) commit(input, '-1'); });
    watch(input, () => {
      if (document.activeElement === input) return;  // being typed
      const fixed = /^\d+$/.test(read(input).trim());
      select.value = fixed ? 'fixed' : 'random';
      select.disabled = again.disabled = input.disabled;
      input.classList.toggle('picker-hidden', !fixed);
      again.classList.toggle('picker-hidden', !fixed);
    });
  }

  /** A slider beside the number. */
  function slider(input) {
    const box = wrap(input, 'slider');
    const range = make('input', { type: 'range', min: input.min, max: input.max, step: input.step || 1 });
    range.setAttribute('aria-label', input.getAttribute('aria-label'));
    box.append(range, input);
    range.addEventListener('input', () => commit(input, range.value));
    watch(input, () => { range.value = read(input); range.disabled = input.disabled; });
  }

  /** Named colours plus the colour window, which can also take a colour from the screen. */
  function colour(input, named) {
    const box = wrap(input, 'colour');
    const select = make('select', { className: 'picker-select' });
    const swatch = make('input', { type: 'color', title: 'Choose a colour' });
    select.setAttribute('aria-label', input.getAttribute('aria-label'));
    swatch.setAttribute('aria-label', 'Choose a colour');
    input.classList.add('picker-hidden');
    box.append(select, swatch, input);
    select.addEventListener('change', () => {
      if (select.value !== OTHER) { commit(input, select.value); return; }
      select.value = read(input).toLowerCase();  // nothing is chosen until the colour window says so
      swatch.classList.remove('picker-hidden');
      swatch.focus();
      try { swatch.showPicker(); } catch { /* The swatch opens it with a click. */ }
    });
    swatch.addEventListener('input', () => commit(input, swatch.value));
    swatch.addEventListener('blur', sync);
    watch(input, sync);
    function sync() {
      const value = read(input).toLowerCase();
      const list = named.some(([known]) => known === value) ? named : [...named, [value, `Your colour · ${value}`]];
      select.replaceChildren(...list.map(([code, label]) => new Option(label, code)), new Option('Choose a colour…', OTHER));
      select.value = value;
      swatch.value = /^#[0-9a-f]{6}$/.test(value) ? value : '#808080';
      swatch.classList.toggle('picker-hidden', value === '');
    }
  }

  // ------------------------------------------------------------ saved animations

  const when = (seconds) => new Date(seconds * 1000).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });

  async function findJobs(search, offset = 0, limit = 40) {
    const response = await fetch(`/api/jobs?${new URLSearchParams({ search, offset, limit })}`);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'The saved animations could not be listed.');
    return data;
  }

  let browser = null;
  function jobBrowser() {
    if (browser) return browser;
    const search = make('input', { type: 'search', placeholder: 'Search by name, action or ID' });
    search.setAttribute('aria-label', 'Search saved animations');
    const close = make('button', { type: 'button', className: 'secondary small', textContent: 'Cancel' });
    const grid = make('div', { className: 'job-grid' });
    const note = make('p', { className: 'job-note' });
    note.setAttribute('role', 'status');
    const more = make('button', { type: 'button', className: 'secondary small', textContent: 'Show more' });
    const dialog = make('dialog', { className: 'generation-candidates-dialog job-dialog' },
      make('div', { className: 'candidate-dialog-shell' },
        make('header', {}, make('h2', { textContent: 'Choose an animation' }), search, close),
        make('div', { className: 'job-scroll' }, grid, note, more)));
    document.body.append(dialog);
    let picked = () => {};
    let turn = 0;
    let shown = 0;
    let timer = null;

    function card(job) {
      const picture = make('img', { src: job.thumbnail, alt: '', loading: 'lazy' });
      const button = make('button', { type: 'button', className: 'job-card', title: job.title },
        picture, make('strong', { textContent: job.title }), make('small', { textContent: `${when(job.modified_at)} · ${job.frames} frames` }));
      const play = () => { picture.src = `/jobs/${job.job_id}/animation.webp`; };
      const still = () => { picture.src = job.thumbnail; };
      button.addEventListener('mouseenter', play);
      button.addEventListener('focus', play);
      button.addEventListener('mouseleave', still);
      button.addEventListener('blur', still);
      button.addEventListener('click', () => { picked(job.job_id); dialog.close(); });
      return button;
    }
    async function fill(from) {
      const mine = ++turn;
      if (!from) { grid.replaceChildren(); shown = 0; }
      note.textContent = 'Looking…';
      more.hidden = true;
      try {
        const found = await findJobs(search.value.trim(), from);
        if (mine !== turn) return;
        grid.append(...found.jobs.map(card));
        shown = from + 40;
        note.textContent = found.total ? '' : search.value.trim() ? 'No animation matches.' : 'There are no saved animations yet.';
        more.hidden = shown >= found.total;
      } catch (error) {
        if (mine === turn) note.textContent = error.message;
      }
    }
    search.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(() => fill(0), 250); });
    more.addEventListener('click', () => fill(shown));
    close.addEventListener('click', () => dialog.close());
    browser = (use) => { picked = use; search.value = ''; dialog.showModal(); fill(0); search.focus(); };
    return browser;
  }

  /** A button that shows the chosen animation and opens the list of them. */
  function job(input, { empty = 'Choose an animation…' } = {}) {
    const box = wrap(input, 'job');
    const picture = make('img', { alt: '' });
    const label = make('span');
    const button = make('button', { type: 'button', className: 'job-button' }, picture, label);
    const name = input.getAttribute('aria-label');
    input.classList.add('picker-hidden');
    box.append(button, input);
    let current = null;
    const show = (text, source) => {
      label.textContent = text;
      picture.hidden = !source;
      if (source) picture.src = source;
      button.setAttribute('aria-label', `${name}: ${text}`);
    };
    button.addEventListener('click', () => jobBrowser()((id) => commit(input, id)));
    watch(input, async () => {
      button.disabled = input.disabled;
      const id = read(input).trim();
      if (id === current) return;
      current = id;
      show(id || empty);
      if (!id) return;
      try {
        const found = (await findJobs(id, 0, 1)).jobs[0];
        if (found && current === id) show(found.title, found.thumbnail);
      } catch { /* The ID stays visible. */ }
    });
  }

  const frames = (n) => `${n} frame${Number(n) === 1 ? '' : 's'}`;
  const LISTS = {
    frames: [[4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64], { text: frames }],
    fps: [[6, 8, 10, 12, 15, 18, 24, 30, 60], { text: (n) => `${n} fps` }],
    columns: [[1, 2, 3, 4, 5, 6, 8, 10, 12, 16]],
    cell: [[64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048], { text: (n) => `${n} × ${n} px` }],
  };
  const list = (input, name) => choices(input, ...LISTS[name]);

  return { choices, list, seed, slider, colour, job, nameOf };
})();
