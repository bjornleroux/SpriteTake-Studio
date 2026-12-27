/* The Models screen: connect ComfyUI, choose a model pack, download what it needs, add your own workflow.
   Names come from users' files, so everything is written with textContent, never as HTML. */
(() => {
  const h = (tag, props = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else if (key === 'class') node.className = value;
      else if (key in node && key !== 'list') node[key] = value;
      else node.setAttribute(key, value);
    }
    node.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
    return node;
  };
  const gb = (bytes) => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`);
  const link = (text, url) => (url ? h('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, text) : text);
  const ROLE_NAMES = {
    image: 'Your image', last_image: 'Ending image', motion_video: 'Motion clip', prompt: 'Prompt',
    seed: 'Seed', frames: 'Number of frames', width: 'Width', height: 'Height',
  };
  const MODES = {
    first_frame: { label: 'Starts from your image', needs: ['image', 'prompt'] },
    first_last: { label: 'Starts and ends on given images', needs: ['image', 'last_image', 'prompt'] },
    reference: { label: 'Uses your image as a reference for the look', needs: ['image', 'prompt'] },
    guided: { label: 'Follows a motion clip', needs: ['image', 'motion_video', 'prompt'] },
  };

  const TASKS = {
    image: { label: 'Animate an image', modes: ['reference', 'first_frame'] },
    poses: { label: 'Move between two poses', modes: ['first_last'] },
    clip: { label: 'Follow a motion clip', modes: ['guided', 'pose_control'] },
    prepare: { label: 'Prepare images', modes: ['prepare'] },
  };
  const RIGHTS = { no: 'no commercial use', conditions: 'commercial use with conditions', unknown: 'commercial use not clear', yes: 'commercial use allowed' };

  let view = null;      // GET /api/setup
  let machine = null;   // suggested installs and the graphics card
  let timer = null;
  let busy = '';        // what is running now, shown on its button
  let testResult = null;
  let added = null;     // the workflow being added, with everything its form holds
  let task = '';        // which models to list: a key of TASKS, or '' for all
  let wanted = null;    // the model to bring into view at the next draw
  let landed = null;    // where the list stood after that: once someone scrolls on, it stays with them
  let asked = '';       // the model whose Download was pressed last
  let folder = null;    // where to download to, once someone chose it
  let owed = '';        // the control that had the keyboard focus, while it cannot have it: a button that is busy
  let stale = false;    // a part of the screen that someone is using still shows an older state
  const shown = {};     // the parts on the screen, and what each was drawn for
  const drawnFor = {};
  const opened = new Set();   // pack ids whose download part is open
  const chosen = new Map();   // pack id -> the features ticked for download
  const accepted = new Set(); // pack ids whose licence box is ticked

  const body = h('div', { class: 'models-body' });
  const message = h('p', { class: 'models-message', role: 'status', hidden: true });
  const say = (text, error = false) => { message.textContent = text; message.hidden = !text; message.classList.toggle('error', error); };
  const dialog = h('dialog', { id: 'modelsDialog', class: 'generation-candidates-dialog models-dialog', 'aria-label': 'Models' },
    h('div', { class: 'candidate-dialog-shell models-shell' },
      h('header', {},
        h('div', {}, h('span', { class: 'eyebrow' }, 'Setup'), h('h2', {}, 'Models'),
          h('p', {}, 'SpriteTake Studio runs the video models you choose in your own ComfyUI. It includes none itself.')),
        h('button', { class: 'secondary small', type: 'button', onclick: () => dialog.close() }, 'Done')),
      message, body));
  document.body.append(dialog);
  dialog.addEventListener('close', () => window.refreshModelStatus?.());

  // A click is lost when its button moves or is replaced between press and release: background changes wait for the release.
  let pressed = false;
  const waiting = [];
  function release() {
    if (!pressed) return;
    pressed = false;
    setTimeout(() => { waiting.splice(0).forEach((work) => work()); flush(); }, 30);  // after the click itself
  }
  document.addEventListener('pointerdown', () => { pressed = true; }, true);
  for (const end of ['pointerup', 'pointercancel']) document.addEventListener(end, release, true);
  document.addEventListener('pointermove', (event) => { if (!event.buttons) release(); }, true);  // an open list can swallow the release
  const afterPress = (work) => { if (pressed) waiting.push(work); else work(); };

  // Someone who is typing or choosing must not have the field replaced either.
  const writing = () => Boolean(document.activeElement?.matches('input:not([type=checkbox]):not([type=file]), select:not([data-settled])'));
  function whenLeft(node, work) {
    if (!writing() || !node.contains(document.activeElement)) work();
    else node.addEventListener('focusout', () => setTimeout(() => whenLeft(node, work)), { once: true });
  }

  async function call(path, options = {}) {
    const { json, ...rest } = options;
    if (json !== undefined) Object.assign(rest, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(json) });
    const response = await fetch(`/api/setup${path}`, rest);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = Array.isArray(data.detail) ? data.detail.map((item) => item.msg).join(' ') : data.detail;
      throw new Error(detail || `The request failed (${response.status}).`);
    }
    return data;
  }

  async function run(label, work) {
    if (busy) return;
    busy = label;
    say('');
    draw();
    try { await work(); } catch (error) { afterPress(() => say(error.message, true)); }  // the message moves everything below it
    busy = '';
    refresh();
  }

  /** A control whose look depends on what is running: refresh() brings it up to date where it stands. */
  function live(node, update) {
    node.refresh = update;
    update();
    return node;
  }

  function button(text, label, work, { disabled = false, ...props } = {}) {
    const node = h('button', { type: 'button', class: 'secondary small', id: `do-${label}`, ...props, onclick: () => run(label, work) });
    return live(node, () => {
      node.disabled = Boolean(busy) || Boolean(typeof disabled === 'function' ? disabled() : disabled);
      node.textContent = busy === label ? `${text}…` : text;
    });
  }

  // This computer's own folder or file window: a web page cannot learn the full path of what someone picks.
  window.choosePath = async (kind, title, start = '') => {
    const response = await fetch('/api/choose-path', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ kind, title, start }) });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'The window for choosing did not open.');
    return data.path;  // null when cancelled
  };
  const browse = (input, kind, title, use) => button('Browse…', `browse ${input.id}`, async () => {
    const path = await window.choosePath(kind, title, input.value);
    if (!path) return;
    const field = document.getElementById(input.id) || input;  // the screen may have been redrawn meanwhile
    field.value = path;
    if (use) await use(path);
  });

  // ------------------------------------------------------------------ 1. ComfyUI

  function comfySection() {
    const { comfy } = view;
    const folder = h('input', { type: 'text', id: 'comfyFolder', value: comfy.root || '', placeholder: 'The folder that contains ComfyUI’s main.py', spellcheck: false });
    const python = h('input', { type: 'text', id: 'comfyPython', placeholder: 'Only if ComfyUI’s own Python is not found', spellcheck: false });
    const connect = (path) => async () => {
      view = await call('/comfy', { json: { folder: path ?? folder.value, python: python.value.trim() || null } });
      testResult = null;
      say('ComfyUI connected.');
    };
    const found = (machine?.installs || []).filter((item) => item.root !== comfy.root || !comfy.ready);
    const parts = [h('h3', {}, 'ComfyUI')];
    if (comfy.ready) {
      parts.push(h('p', { class: 'models-state ready' }, `Connected${comfy.version ? ` · ComfyUI ${comfy.version}` : ''}${machine?.gpu ? ` · ${machine.gpu}` : ''}`),
        h('p', { class: 'models-path' }, comfy.root));
    } else {
      parts.push(h('p', { class: 'models-state' }, comfy.moved
        ? `ComfyUI is no longer in ${comfy.root}. Choose its new folder.`
        : 'Choose where ComfyUI is installed on this computer.'),
      h('p', { class: 'models-note' }, 'Not installed yet? Get it from ', link('comfy.org/download', 'https://www.comfy.org/download'), ', then come back here.'));
    }
    if (found.length) {
      parts.push(h('div', { class: 'models-found' }, h('span', {}, 'Found on this computer:'),
        found.map((item) => h('div', { class: 'models-row' }, h('span', { class: 'models-path' }, `${item.root}${item.version ? ` · ${item.version}` : ''}`),
          button('Use this', `use ${item.root}`, connect(item.root))))));
    }
    parts.push(h('details', { 'data-key': 'comfy folder', open: Boolean(!comfy.ready && machine && !found.length) }, h('summary', {}, comfy.ready ? 'Change folder' : 'Enter the folder yourself'),
      h('label', { class: 'field-label', htmlFor: 'comfyFolder' }, 'ComfyUI folder'), h('div', { class: 'models-row' }, folder, browse(folder, 'folder', 'Choose the ComfyUI folder', (path) => connect(path)())),
      h('label', { class: 'field-label', htmlFor: 'comfyPython' }, 'Python (optional)'), h('div', { class: 'models-row' }, python, browse(python, 'file', 'Choose ComfyUI’s Python')),
      button('Connect', 'connect', connect())));
    if (comfy.ready) {
      const note = h('span', { class: 'models-note' });
      parts.push(h('div', { class: 'models-row' }, button('Test ComfyUI', 'test', async () => { testResult = await call('/test', { json: {} }).catch((error) => ({ error: error.message })); }),
        live(note, () => {
          note.textContent = busy === 'test' ? 'Starting ComfyUI. This can take a minute or two.' : testText();
          note.className = busy !== 'test' && testResult?.error ? 'models-warning' : 'models-note';
        })), foldersPart());
    }
    return h('section', { class: 'models-section' }, parts);
  }

  function testText() {
    if (!testResult) return 'Starts ComfyUI and checks that it can run the chosen model.';
    if (testResult.error) return testResult.error;
    const missing = testResult.missing_nodes;
    return missing.length
      ? `ComfyUI ${testResult.version} runs, but lacks nodes ${testResult.pack} uses: ${missing.join(', ')}. Update ComfyUI, or install the add-on they belong to with ComfyUI’s Manager.`
      : `ComfyUI ${testResult.version} runs on ${testResult.device} and has everything ${testResult.pack} uses.`;
  }

  function foldersPart() {
    const input = h('input', { type: 'text', id: 'modelFolder', placeholder: 'Another models folder, with folders such as vae and loras in it', spellcheck: false });
    return h('details', { 'data-key': 'comfy models' }, h('summary', {}, `Models folders (${view.model_roots.length})`),
      view.model_roots.map((root) => h('div', { class: 'models-row' },
        h('span', { class: 'models-path' }, root.folder, h('small', {}, root.exists ? ` · ${gb(root.free_bytes)} free` : ' · not found')),
        root.own ? null : button('Stop using', `forget ${root.folder}`, async () => { view = await call('/model-folders/remove', { json: { folder: root.folder } }); },
          { title: 'SpriteTake Studio stops looking here. Nothing is deleted.' }))),
      h('div', { class: 'models-row' }, input, browse(input, 'folder', 'Choose a models folder', async (path) => { view = await call('/model-folders', { json: { folder: path } }); }), button('Add folder', 'add folder', async () => { view = await call('/model-folders', { json: { folder: input.value } }); })));
  }

  // -------------------------------------------------------------- 2. model packs

  function packsSection() {
    const fits = (pack) => !task || TASKS[task].modes.some((mode) => pack.modes[mode]);
    const some = (pack) => Object.entries(pack.modes).some(([name, mode]) => mode.ready && (!task || TASKS[task].modes.includes(name)));
    const listed = view.packs.filter(fits).sort((a, b) => (b.id === view.active_pack) - (a.id === view.active_pack));
    const video = listed.filter((pack) => pack.video);
    const groups = view.comfy.ready
      ? [['Ready to use', video.filter(some)], ['Need a download', video.filter((pack) => !some(pack))], ['Image preparation', listed.filter((pack) => !pack.video)]]
      : [['Connect ComfyUI to see which of these you have', listed]];
    return h('section', { class: 'models-section' }, h('h3', {}, 'Models'),
      h('div', { class: 'models-tasks', role: 'group', 'aria-label': 'What do you want to do?' }, h('span', {}, 'What do you want to do?'),
        [['', { label: 'Everything' }], ...Object.entries(TASKS)].map(([key, spec]) => h('button', { type: 'button', class: 'secondary small', id: `task-${key || 'all'}`,
          'aria-pressed': String(task === key), onclick: () => { task = key; draw(); } }, spec.label))),
      groups.filter(([, packs]) => packs.length).map(([title, packs]) => h('div', { class: 'models-packs' }, h('h4', { class: 'models-group' }, title), packs.map(packCard))),
      listed.length ? null : h('p', { class: 'models-note' }, 'No model does this yet. You can add your own below.'),
      view.pack_problems.map((item) => h('p', { class: 'models-warning' }, `The pack in data/packs/${item.pack} cannot be read: ${item.problem}`)));
  }

  /** What its files take on the disk: for its smallest feature, and for all of them. */
  function sizeOf(pack, files) {
    if (pack.files.some((file) => !file.size)) return '';
    const sum = (keys) => keys.reduce((total, key) => total + files[key].size, 0);
    const least = gb(Math.min(...Object.values(pack.modes).map((mode) => sum(mode.files))));
    const all = gb(sum(Object.keys(files)));
    return `Model files: ${least}${all === least ? '' : `, or ${all} for every feature`}`;
  }

  function packCard(pack) {
    const active = pack.id === view.active_pack;
    const files = Object.fromEntries(pack.files.map((file) => [file.key, file]));
    const modes = Object.entries(pack.modes);
    const waiting = modes.filter(([, mode]) => !mode.ready);
    const usable = waiting.length < modes.length;
    if (!chosen.has(pack.id)) {
      const first = waiting.find(([name]) => TASKS[task]?.modes.includes(name)) || waiting[0];
      if (opened.has(pack.id)) chosen.set(pack.id, new Set(first ? [first[0]] : []));
    }
    const picked = chosen.get(pack.id) || new Set();
    const open = view.comfy.ready && opened.has(pack.id);
    const use = active ? h('span', { class: 'models-badge' }, 'In use')
      : pack.video && usable && view.comfy.ready ? button('Use this model', `pack ${pack.id}`, async () => { view = await call('/pack', { json: { pack: pack.id } }); testResult = null; }, { class: 'primary small' }) : null;
    const least = Math.min(...waiting.map(([, mode]) => mode.missing_bytes));
    const get = view.comfy.ready && waiting.length ? h('button', { type: 'button', class: 'secondary small', id: `get-${pack.id}`, 'aria-expanded': String(open),
      onclick: () => { opened[open ? 'delete' : 'add'](pack.id); draw(); } }, open ? 'Close' : usable ? 'More features…' : least ? `Download… ${gb(least)}` : 'What is missing…') : null;
    const remove = !pack.builtin && button('Remove', `remove ${pack.id}`, async () => {
      if (!window.confirm(`Remove ${pack.name} from SpriteTake Studio? Its model files stay on your disk.`)) return;
      view = await call(`/pack/${encodeURIComponent(pack.id)}`, { method: 'DELETE' });
    });
    const facts = [sizeOf(pack, files), !pack.versions.length && pack.memory_gb && `Graphics memory: ${pack.memory_gb} GB suggested`, !pack.versions.length && pack.minimum_gb && `Works on graphics cards from ${pack.minimum_gb} GB`].filter(Boolean);
    return h('article', { class: `models-pack${active ? ' active' : ''}`, 'data-pack': pack.id },
      h('header', {}, h('h4', {}, pack.name, pack.maker ? h('small', {}, ` by ${pack.maker}`) : null), use, get, remove || null),
      h('p', {}, pack.summary),
      facts.map((fact) => h('p', { class: 'models-note' }, fact)),
      versionPart(pack),
      pack.comfyui_too_old ? h('p', { class: 'models-warning' }, `Needs ComfyUI ${pack.comfyui_min} or newer. Yours is ${view.comfy.version}.`) : null,
      h('div', { class: 'models-modes' }, modes.map(([name, mode]) => modeRow(pack, name, mode, open ? picked : null))),
      packProgress(pack),
      open && waiting.length && !fetching(pack) ? downloadPart(pack, files, picked) : null,
      licencePart(pack),
      h('details', { 'data-key': `files ${pack.id}` }, h('summary', {}, `Files (${pack.files.filter((file) => file.present).length} of ${pack.files.length} found)`), pack.files.map(fileRow)));
  }

  /** The same model in smaller files, for graphics cards with less memory. */
  function versionPart(pack) {
    if (!pack.versions.length) return null;
    const card = view.gpu_gb;
    const current = pack.versions.find((version) => version.id === pack.version);
    const bySize = [...pack.versions].sort((a, b) => b.memory_gb - a.memory_gb);
    const best = card && (bySize.find((version) => version.memory_gb <= card) || bySize.at(-1));
    const row = (version) => {
      const pick = h('input', { type: 'radio', name: `version-${pack.id}`, id: `version-${pack.id}-${version.id || 'standard'}`, checked: version.id === pack.version,
        onchange: () => run(`version ${pack.id}`, async () => { view = await call('/version', { json: { pack: pack.id, version: version.id } }); chosen.delete(pack.id); testResult = null; }) });
      return h('label', { class: 'models-mode' }, live(pick, () => { pick.disabled = Boolean(busy) || view.downloads.active; }),
        h('span', {}, version.label, version === best ? h('em', {}, `Suggested for your ${card} GB card`) : null,
          h('small', {}, [version.note, version.minimum_gb && `Works on graphics cards from ${version.minimum_gb} GB.`].filter(Boolean).join(' '))),
        h('small', {}, !view.comfy.ready ? '' : version.complete ? 'Ready' : version.ready ? 'Ready for some features' : version.missing_bytes ? `${gb(version.missing_bytes)} to download` : 'Files missing'));
    };
    return h('fieldset', { class: 'models-versions' }, h('legend', {}, 'Version'), bySize.map(row),
      card && current?.minimum_gb > card ? h('p', { class: 'models-warning' }, `Your graphics card has ${card} GB, so this version may stop before it is done.`) : null);
  }

  const licenceText = (licence) => h('p', { class: 'models-licence' }, h('strong', {}, link(licence.name, licence.url)), licence.summary ? `: ${licence.summary}` : '');

  function licencePart(pack) {
    const licences = Object.values(pack.licences);
    if (!licences.length) return h('p', { class: 'models-note' }, 'Licence: not known. Read the terms where you got the model.');
    const strictest = Object.keys(RIGHTS).find((key) => licences.some((licence) => licence.commercial === key));
    return h('details', { 'data-key': `licence ${pack.id}` }, h('summary', {}, `Licence: ${RIGHTS[strictest]}`), licences.map(licenceText),
      h('p', { class: 'models-note' }, 'A short summary, not legal advice. Following the licences is your responsibility.'));
  }

  function modeRow(pack, name, mode, picked) {
    if (mode.ready) return h('div', { class: 'models-mode ready' }, h('span', {}, mode.label), h('small', {}, view.comfy.ready ? 'Ready' : 'Files found'));
    const needs = mode.missing_bytes ? `${gb(mode.missing_bytes)} to download` : `${mode.missing.length} file${mode.missing.length === 1 ? '' : 's'} missing`;
    if (!picked) return h('div', { class: 'models-mode' }, h('span', {}, mode.label), h('small', {}, view.comfy.ready ? needs : ''));
    const box = h('input', { type: 'checkbox', id: `mode-${pack.id}-${name}`, checked: picked.has(name), onchange: () => { picked[box.checked ? 'add' : 'delete'](name); draw(); } });
    return h('label', { class: 'models-mode' }, box, h('span', {}, mode.label), h('small', {}, needs));
  }

  function fileRow(file) {
    const state = file.present ? (file.different_size ? 'Found, but its size differs from the published file' : file.found_as ? `Found as ${file.found_as}` : 'Found')
      : file.url ? 'Not downloaded' : `Missing. Put it in models/${file.folder}`;
    return h('div', { class: 'models-file' }, h('span', { title: file.path || '' }, link(file.name, file.url)), h('small', {}, `${file.size ? `${gb(file.size)} · ` : ''}${state}`));
  }

  function downloadPart(pack, files, picked) {
    const keys = [...new Set([...picked].flatMap((name) => (pack.modes[name]?.ready ? [] : pack.modes[name]?.missing || [])))];
    const needed = keys.map((key) => files[key]);
    if (!needed.length) return h('p', { class: 'models-note' }, 'Tick a feature to see what it needs.');
    const unlinked = needed.filter((file) => !file.url);
    if (unlinked.length) {
      return h('p', { class: 'models-warning' }, `There is no known download link for ${unlinked.map((file) => file.name).join(', ')}. Put ${unlinked.length === 1 ? 'it' : 'them'} in your models folder yourself; Files shows which one.`);
    }
    const total = needed.reduce((sum, file) => sum + (file.size || 0), 0);
    const roots = view.model_roots.filter((root) => root.exists);
    const into = roots.some((root) => root.folder === folder) ? folder : view.download_root;
    // Its choice is kept in `folder`, so it can be redrawn whenever its list is not open.
    const settle = (closed) => () => target.toggleAttribute('data-settled', closed);
    const target = h('select', { 'aria-label': 'Download folder', id: `into-${pack.id}`, 'data-settled': '', onpointerdown: settle(false), onkeydown: settle(false),
      onchange: () => { folder = target.value; settle(true)(); flush(); } },
      roots.map((root) => h('option', { value: root.folder, selected: root.folder === into }, `${root.folder} · ${gb(root.free_bytes)} free`)));
    const licences = [...new Set(needed.map((file) => file.licence).filter(Boolean))].map((key) => pack.licences[key]);
    const agree = h('input', { type: 'checkbox', id: `agree-${pack.id}`, checked: accepted.has(pack.id), onchange: () => { accepted[agree.checked ? 'add' : 'delete'](pack.id); draw(); } });
    return h('div', { class: 'models-download' },
      licences.map(licenceText),
      licences.length ? null : h('p', { class: 'models-licence' }, 'SpriteTake Studio does not know these models’ licences. Open the links under Files and read their terms first.'),
      h('label', { class: 'models-agree' }, agree, h('span', {}, 'I have read the licence. Following it is my responsibility.')),
      h('div', { class: 'models-row' }, target, button(`Download ${needed.length} file${needed.length === 1 ? '' : 's'}${total ? ` · ${gb(total)}` : ''}`, `download ${pack.id}`, async () => {
        view = await call('/download', { json: { pack: pack.id, modes: [...picked], folder: target.value, accept_licences: agree.checked } });
        asked = pack.id;
      }, { class: 'primary small', disabled: () => !accepted.has(pack.id) || view.downloads.active })));
  }

  // ---------------------------------------------------------------- 3. downloads

  const percent = () => Math.floor((100 * view.downloads.received_bytes) / (view.downloads.total_bytes || 1));
  function howFar() {
    const { received_bytes: got, total_bytes: total, bytes_per_second: speed } = view.downloads;
    return `${gb(got)} of ${gb(total)}${speed ? ` · ${gb(speed)}/s · about ${Math.ceil((total - got) / speed / 60)} min left` : ''}`;
  }
  const pause = () => h('button', { type: 'button', class: 'secondary small', onclick: () => call('/download/cancel', { json: {} }).then(progress).catch((error) => say(error.message, true)) }, 'Pause');
  /** The files being fetched for this model. Models share files, so after a reload it is the one that lists them all. */
  function queued(pack) {
    const items = view.downloads.files;
    const lists = (item) => pack.files.some((file) => file.name === item.name && file.folder === item.folder);
    return asked ? (asked === pack.id ? items.filter(lists) : []) : items.every(lists) ? items : [];
  }
  const fetching = (pack) => view.downloads.active && queued(pack).some((item) => ['waiting', 'downloading', 'checking'].includes(item.status));

  /** The same progress on the model's own card, where Download was pressed: the list of files may be scrolled out of sight. */
  function packProgress(pack) {
    const failed = queued(pack).find((item) => item.status === 'failed');
    const stopped = queued(pack).some((item) => item.status === 'cancelled');
    const part = (...inside) => h('div', { class: 'models-live', 'data-live': pack.id, hidden: !inside.length }, inside);
    if (fetching(pack)) {
      return part(h('div', { class: 'models-row' }, h('strong', {}, `Downloading · ${percent()}%`), h('span', { class: 'models-note' }, howFar()), pause()),
        h('progress', { max: view.downloads.total_bytes || 1, value: view.downloads.received_bytes, 'aria-label': `Downloading ${pack.name}` }));
    }
    if (failed) return part(h('p', { class: 'models-warning' }, `${failed.name} was not downloaded. ${failed.error || ''}`));
    return stopped ? part(h('p', { class: 'models-note' }, 'Paused. Download again to continue where it stopped.')) : part();
  }

  /** On the main screen the Models button says how far a download is. */
  function markButton() {
    document.querySelector('#modelsButton').textContent = view.downloads.active ? `Models · ${percent()}%` : 'Models';
  }

  function downloadsSection() {
    const { downloads } = view;
    if (!downloads.files.length) return h('section', { class: 'models-progress', hidden: true });
    const names = { waiting: 'Waiting', downloading: 'Downloading', checking: 'Checking the part already here', done: 'Done', cancelled: 'Paused', failed: 'Failed' };
    return h('section', { class: 'models-section models-progress' },
      h('div', { class: 'models-row' }, h('h3', {}, downloads.active ? 'Downloading' : 'Downloads'),
        downloads.active ? h('span', { class: 'models-note' }, howFar()) : null, downloads.active ? pause() : null),
      downloads.files.map((file) => h('div', { class: `models-file ${file.status}` }, h('span', {}, file.name),
        h('small', {}, file.error || `${names[file.status]}${file.status === 'downloading' && file.size ? ` · ${Math.floor((100 * file.received) / file.size)}%` : ''}`),
        h('progress', { max: file.size || 1, value: file.status === 'done' ? file.size || 1 : file.received }))),
      !downloads.active && downloads.files.some((file) => file.status === 'cancelled') ? h('p', { class: 'models-note' }, 'Download again to continue where it stopped.') : null);
  }

  // -------------------------------------------------------- 4. your own workflow

  function workflowSection() {
    const input = h('input', { type: 'file', accept: '.json,application/json', id: 'workflowFile', onchange: () => run('inspect', () => readWorkflow(input.files[0])) });
    const hint = h('span', {});
    const drop = h('label', { class: 'models-drop' }, h('strong', {}, added ? `${added.file} · choose another` : 'Choose a workflow file'), hint, input);
    live(drop, () => {
      input.disabled = Boolean(busy);
      hint.textContent = busy ? 'once the current step is finished' : 'or drop it here';
      drop.classList.toggle('waiting', Boolean(busy));
    });
    drop.addEventListener('dragover', (event) => { event.preventDefault(); drop.classList.add('over'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('over'));
    drop.addEventListener('drop', (event) => { event.preventDefault(); drop.classList.remove('over'); const [file] = event.dataTransfer.files; if (busy) say('Wait until the current step is finished, then drop the file again.'); else if (file) run('inspect', () => readWorkflow(file)); });
    return h('section', { class: 'models-section' }, h('h3', {}, 'Add your own model'),
      h('p', {}, 'Any image-to-video model that runs in your ComfyUI works here. Build its workflow there so that it ends in Save Video, check that it runs, then choose Workflow → Export (API) and add the file.'),
      drop, added ? workflowForm() : null);
  }

  // The lengths a model accepts nearest to whole and half seconds: H3 counts in 17s, nearly every other model in 4s.
  const nearestLength = (n) => (added.h3 ? 17 * Math.round((n - 5) / 17) + 5 : 4 * Math.round((n - 1) / 4) + 1);
  const fitsRange = (n) => n >= 5 && n <= 2000;
  const secondsOf = (n) => `${Number((n / added.fps).toFixed(1))} s`;
  // A ticked length is kept as seconds, so it stays the same however often the frame rate changes. `kept` holds lengths
  // that are a number of frames at any rate: the workflow's own.
  const USUAL = [1, 1.5, 2, 3, 4, 5, 8];
  const framesFor = (seconds) => nearestLength(seconds * added.fps);
  const lengths = () => [...new Set([...added.kept, ...[...added.times].map(framesFor).filter(fitsRange)])].sort((a, b) => a - b);
  const lengthChoices = () => [...new Set([...USUAL.map(framesFor).filter(fitsRange), ...lengths()])].sort((a, b) => a - b);
  function setLength(n, rate, on) {  // `rate`: the frame rate the box was drawn for
    const own = added.offer.render.lengths.includes(n);
    const seconds = USUAL.find((usual) => nearestLength(usual * rate) === n) ?? n / rate;
    if (on) { if (own) added.kept.add(n); else added.times.add(seconds); return; }
    const now = own ? n : framesFor(seconds);
    added.kept.delete(now);
    for (const time of added.times) if (framesFor(time) === now) added.times.delete(time);
  }

  async function readWorkflow(file) {
    if (!file) return;
    let graph;
    try { graph = JSON.parse(await file.text()); } catch { throw new Error('This file is not a ComfyUI workflow.'); }
    const offer = await call('/workflow/inspect', { json: { graph } });
    offer.inputs.last_image = offer.inputs.image;
    const mode = offer.inputs.motion_video.length ? 'guided' : offer.inputs.image.length > 1 ? 'first_last' : 'first_frame';
    added = { file: file.name, name: file.name.replace(/\.json$/i, ''), graph, offer, mode, size: offer.render.size, fps: offer.render.fps,
      roles: { last_image: '1' },  // which of the offered nodes each input goes to: '0' unless chosen, '' = left as it is
      kept: new Set(offer.inputs.frames.length ? offer.render.lengths : []), times: new Set(), h3: offer.nodes.some((node) => node.startsWith('MiniMaxH3')) };
  }

  /** How long its videos are: a choice when the workflow takes a length, else what the workflow makes. */
  function lengthPart(changed) {
    const { offer } = added;
    const readable = offer.inputs.frames.length > 0;
    if (readable && added.roles.frames !== '') {
      const drawnAt = added.fps;  // a click can come just after the rate changed, before the boxes are redrawn
      const ticked = lengths();
      return h('fieldset', { class: 'models-lengths' }, h('legend', {}, 'Video lengths to offer'), lengthChoices().map((n, index) => {
        const box = h('input', { type: 'checkbox', id: `length-${index}`, checked: ticked.includes(n), onchange: () => { setLength(n, drawnAt, box.checked); changed(); } });
        return h('label', { class: 'models-agree' }, box, h('span', {}, secondsOf(n), h('small', {}, ` · ${n} frames`)));
      }));
    }
    if (readable) return h('p', { class: 'models-note' }, `Its length stays as it is in the workflow: ${offer.render.lengths[0]} frames.`);
    const text = (n) => `${n} frames · ${secondsOf(n)}`;
    const length = h('input', { type: 'number', id: 'packLength', min: 5, max: 2000, value: [...added.kept][0] ?? '', onchange: () => { added.kept = new Set(length.value ? [Number(length.value)] : []); changed(); } });
    const field = h('label', { class: 'field-label' }, 'Length of its videos', length);
    Pickers.choices(length, () => lengthChoices().map((n) => [n, text(n)]), { text });
    return h('div', {}, h('p', { class: 'models-note' }, 'The length is set inside the workflow, where SpriteTake Studio cannot read it. Choose what it makes.'), h('div', { class: 'models-fields' }, field));
  }
  const lengthsToSave = () => (added.offer.inputs.frames.length && added.roles.frames === '' ? added.offer.render.lengths.slice(0, 1) : lengths());

  function workflowForm() {
    const { offer } = added;
    const name = h('input', { type: 'text', id: 'packName', value: added.name, maxLength: 80, oninput: () => { added.name = name.value; } });
    const mode = h('select', { id: 'packMode', onchange: () => { added.mode = mode.value; draw(); } },
      Object.entries(MODES).filter(([, spec]) => spec.needs.every((role) => offer.inputs[role].length && (role !== 'last_image' || offer.inputs.image.length > 1)))
        .map(([key, spec]) => h('option', { value: key, selected: key === added.mode }, spec.label)));
    const roles = [...MODES[added.mode].needs, ...['seed', 'frames', 'width', 'height'].filter((role) => offer.inputs[role].length)];
    const nodeFor = (role) => added.roles[role] ?? '0';
    const selects = roles.map((role) => {
      const select = h('select', { id: `role-${role}`, onchange: () => { added.roles[role] = select.value; if (role === 'frames') drawLengths(); } },
        offer.inputs[role].map((item, index) => h('option', { value: String(index), selected: String(index) === nodeFor(role) }, `${item.label}: ${item.value}`)),
        MODES[added.mode].needs.includes(role) ? null : h('option', { value: '', selected: nodeFor(role) === '' }, 'Leave as it is in the workflow'));
      return h('label', { class: 'field-label' }, ROLE_NAMES[role], select);
    });
    const size = h('input', { type: 'number', id: 'packSize', min: 256, max: 2048, step: 8, value: added.size, onchange: () => { added.size = Number(size.value); } });
    const fps = h('input', { type: 'number', id: 'packFps', min: 1, max: 120, step: 'any', value: added.fps, onchange: () => {
      const rate = Number(fps.value);
      if (!rate || rate === added.fps) return;
      added.fps = rate;
      setTimeout(() => afterPress(() => whenLeft(lengthsBox, drawLengths)));  // once the focus is where it is going
    } });
    const sizeLabel = h('label', { class: 'field-label' }, 'Picture size', size);
    const fpsLabel = h('label', { class: 'field-label' }, 'Frames per second it makes', fps);
    Pickers.choices(size, [[384, '384 × 384 · fast tests'], [480, '480 × 480'], [512, '512 × 512'], [640, '640 × 640'], [704, '704 × 704'], [768, '768 × 768'], [960, '960 × 960'], [1024, '1024 × 1024']],
      { text: (n) => `${n} × ${n}` });
    Pickers.list(fps, 'fps');
    const lengthsBox = h('div', {});
    const add = button('Add model', 'add workflow', async () => {
      const inputs = {};
      for (const role of roles) {
        const item = offer.inputs[role][Number(nodeFor(role))];
        if (nodeFor(role) !== '') inputs[role] = [[item.node, item.field]];
      }
      view = await call('/workflow', { json: { name: added.name, mode: added.mode, graph: added.graph, inputs, size: added.size, fps: added.fps, lengths: lengthsToSave() } });
      const pack = view.packs.find((item) => item.id === view.added);
      const usable = pack && Object.values(pack.modes).some((item) => item.ready);
      task = '';
      [wanted, landed] = [view.added, null];
      say(!view.comfy.ready ? `${added.name} added. Connect ComfyUI to see whether its model files are here.`
        : usable ? `${added.name} added. Choose “Use this model” to render with it.` : `${added.name} added, but some of its model files were not found. “What is missing…” shows which.`);
      added = null;
    }, { class: 'primary small', disabled: () => added && (!lengthsToSave().length || lengthsToSave().length > 12) });
    function drawLengths() {
      if (added?.offer !== offer) return;
      const at = [...lengthsBox.querySelectorAll('input')].indexOf(document.activeElement);
      lengthsBox.replaceChildren(lengthPart(add.refresh));
      if (at >= 0) lengthsBox.querySelectorAll('input')[at]?.focus({ preventScroll: true });
      add.refresh();
    }
    drawLengths();
    return h('div', { class: 'models-workflow' },
      h('div', { class: 'models-fields' }, h('label', { class: 'field-label' }, 'Name', name), h('label', { class: 'field-label' }, 'What it does with your images', mode)),
      h('p', { class: 'models-note' }, 'Check that each input goes to the right node.'),
      h('div', { class: 'models-fields' }, selects),
      h('div', { class: 'models-fields' }, sizeLabel, fpsLabel), lengthsBox,
      offer.files.length ? h('details', { 'data-key': 'own files' }, h('summary', {}, `Model files (${offer.files.filter((file) => file.present).length} of ${offer.files.length} found)`), offer.files.map((file) => fileRow(file))) : null,
      h('div', { class: 'models-row' }, add, button('Cancel', 'cancel workflow', async () => { added = null; })));
  }

  // ---------------------------------------------------------------------- frame

  const PARTS = { comfy: comfySection, downloads: downloadsSection, packs: packsSection, workflow: workflowSection };
  const shape = () => [view.comfy.ready, view.comfy.root, view.model_roots.length].join('|');
  const subject = { comfy: shape, workflow: () => added };  // a part that is about something else now cannot stay

  /** Shows a state that came in the background: at once, except in the part where someone is typing, and not during a press. */
  function refresh() { stale = true; flush(); }
  function flush() {
    if (!stale || !view || pressed) return;
    const used = writing() && Object.keys(shown).find((name) => shown[name].contains(document.activeElement));
    draw(used && drawnFor[used] === subject[used]?.() ? used : null);
  }
  body.addEventListener('focusout', () => setTimeout(flush));

  /** Draws every part, or all but the one to keep. */
  function draw(keep = null) {
    if (!view) return;
    stale = Boolean(keep);
    // Keep what someone is typing and what they opened. The workflow form keeps its own values, in `added`.
    const open = Object.fromEntries([...body.querySelectorAll('details[data-key]')].map((item) => [item.dataset.key, item.open]));
    const typed = Object.fromEntries([...body.querySelectorAll('.models-section > details input[id]')].map((item) => [item.id, item.value]));
    const focus = document.activeElement === document.body ? owed : document.activeElement?.id;
    const scroll = body.scrollTop;
    const before = body.dataset.shape;
    const place = keep && shown[keep].getBoundingClientRect().top;
    for (const [name, make] of Object.entries(PARTS)) {
      if (name === keep) { shown[name].querySelectorAll('*').forEach((node) => node.refresh?.()); continue; }
      const part = make();
      if (shown[name]) shown[name].replaceWith(part); else body.append(part);
      shown[name] = part;
      drawnFor[name] = subject[name]?.();
    }
    body.dataset.shape = [shape(), Boolean(machine)].join('|');
    for (const item of body.querySelectorAll('details[data-key]')) {
      item.firstElementChild.id = `fold-${item.dataset.key}`;  // so that the keyboard focus can return to it
      if (item.dataset.key in open && (before === body.dataset.shape || !item.dataset.key.startsWith('comfy'))) item.open = open[item.dataset.key];
    }
    if (before === body.dataset.shape) {
      for (const [id, value] of Object.entries(typed)) { const field = document.getElementById(id); if (field && body.contains(field) && field.value !== value) field.value = value; }
    }
    if (focus && document.activeElement?.id !== focus) { const field = document.getElementById(focus); if (field && body.contains(field)) field.focus({ preventScroll: true }); }
    owed = document.activeElement === document.body ? focus : '';
    if (keep) body.scrollTop += shown[keep].getBoundingClientRect().top - place;
    else body.scrollTop = scroll;
    if (landed !== null && Math.abs(scroll - landed) > 2) wanted = null;
    const target = wanted && !keep && view.comfy.ready && body.querySelector(`[data-pack="${CSS.escape(wanted)}"]`);  // connecting ComfyUI comes first
    if (target) { body.scrollTop += target.getBoundingClientRect().top - body.getBoundingClientRect().top - 12; landed = body.scrollTop; }
    if (machine && (target || (keep && view.comfy.ready))) wanted = null;  // the list still moves until the first screen is complete
    markButton();
    if (view.downloads.active) follow();
  }

  /** Only the progress of the downloads changes every second: the rest of the screen has to stay usable. */
  function drawProgress() {
    const old = shown.downloads;
    if (!old) return;
    const focused = old.contains(document.activeElement);
    shown.downloads = downloadsSection();
    old.replaceWith(shown.downloads);
    if (focused) shown.downloads.querySelector('button')?.focus({ preventScroll: true });
    for (const part of body.querySelectorAll('[data-live]')) {
      const inUse = part.contains(document.activeElement);
      const fresh = packProgress(view.packs.find((pack) => pack.id === part.dataset.live));
      part.replaceWith(fresh);
      if (inUse) fresh.querySelector('button')?.focus({ preventScroll: true });
    }
  }

  /** Takes in how far the downloads are. A finished file or an end changes what is ready, so then everything is asked again. */
  async function progress(downloads) {
    const done = (state) => state.files.filter((file) => file.status === 'done').length;
    if (done(downloads) === done(view.downloads) && downloads.active === view.downloads.active) {
      view.downloads = downloads;
      markButton();
      if (dialog.open && !pressed) drawProgress();
      return;
    }
    view = await call('');
    markButton();
    if (dialog.open) refresh(); else window.refreshModelStatus?.();
  }

  /** Follows a download until it ends, also while the screen is closed. */
  function follow() {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      try { await progress(await call('/downloads')); } catch { /* The next round tries again. */ }
      if (view.downloads.active) follow();
    }, dialog.open ? 1000 : 2000);
  }

  /** Opens the screen; with a model's id, at that model with its download part open. */
  window.openModels = async (packId = null) => {
    [wanted, landed] = [packId, null];
    if (packId) { task = ''; opened.add(packId); }
    if (!dialog.open) { say(''); dialog.showModal(); }
    try {
      view = await call('');
      draw();
      machine ??= await call('/suggestions');
      refresh();
    } catch (error) { say(error.message, true); }
  };
  document.querySelector('#modelsButton').addEventListener('click', () => window.openModels());
  call('/downloads').then(async (downloads) => { if (downloads.active) { view ??= await call(''); markButton(); follow(); } }).catch(() => {});  // the page was reloaded meanwhile
})();
