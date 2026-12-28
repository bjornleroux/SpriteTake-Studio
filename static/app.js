function gameFormData(form) {
  const data = new FormData(form);
  const workflow = window.spriteGameWorkflow?.();
  if (workflow) data.set('workflow', workflow);
  return data;
}

const state = {
  jobId: null,
  frames: [],
  dragId: null,
  referenceFile: null,
  referenceUrl: null,
  lastFrameFile: null,
  lastFrameUrl: null,
  endpointSettings: null,
  guidedReferenceFile: null,
  guidedReferenceUrl: null,
  guidedVideoFile: null,
  guidedVideoUrl: null,
  guidedAvailable: false,
  guidedMessage: '',
  presets: [],
  subject: 'character',  // what is being animated: a key of SUBJECTS
  subjectName: '',
  screens: new WeakMap(),  // the backdrop chosen for a picture
  activePresetId: '',
  promptBaseline: '',
  promptDirty: false,
  exportedFrames: '',
  exportedSettings: '',
  editingPresetId: null,
  activityTimer: null,
  activityEntries: [],
  seenWarningIds: new Set(),
  hiddenLogIds: new Set(),
  unreadWarnings: 0,
  curationTimer: null,
  curationSavePending: null,
  curationSavePromise: null,
  previewTimer: null,
  previewIndex: 0,
  previewPlaying: true,
  playbackFrameId: null,
  playbackTimelineIndex: 0,
  promptTimer: null,
  endpointIds: [],
  model: null,  // the chosen video model, from /api/status
  availableModels: [],
  features: {},
  comfyReady: false,
  modelsOffered: false,
  generationActive: false,
  selectedIds: new Set(),
  selectionAnchor: null,
  focusedFrameId: null,
  undoStack: [],
  redoStack: [],
  activeStage: 'setup',
  generationCandidates: { prompt: [], guided: [] },
  selectedGenerationCandidateId: null,
  activeCandidateWorkflow: 'prompt',
  onionSkin: { enabled: false, previous: true, next: true, range: 1, opacity: 0.25 },
};

const TIMELINE_HISTORY_LIMIT = 50;
const UINT64_MODULUS = 1n << 64n;

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function seedForCandidate(value, index) {
  const text = String(value ?? '-1').trim();
  if (text === '-1') return '-1';
  try { return String((BigInt(text) + BigInt(index)) % UINT64_MODULUS); }
  catch { return text; }
}

function candidateModelLabel(data) {
  return data.generation?.video_model_label || 'MiniMax H3';
}

try {
  const savedOnionSkin = JSON.parse(localStorage.getItem('spriteStudioOnionSkin') || 'null');
  if (savedOnionSkin && typeof savedOnionSkin === 'object') state.onionSkin = { ...state.onionSkin, ...savedOnionSkin };
} catch { /* Keep safe defaults when an old preference is malformed. */ }

function selectGenerationCandidate(jobId) {
  state.selectedGenerationCandidateId = jobId;
  const candidates = state.generationCandidates[state.activeCandidateWorkflow] || [];
  $$('.generation-candidate-card').forEach((card) => {
    const selected = card.dataset.jobId === jobId;
    card.classList.toggle('selected', selected);
    card.setAttribute('aria-pressed', String(selected));
  });
  const candidate = candidates.find((item) => item.job_id === jobId);
  if (!candidate) return;
  const seed = candidate.generation?.resolved_seed || 'unknown';
  $('#selectedGenerationCandidateSummary').textContent = `${candidateModelLabel(candidate)} · seed ${seed} · ${candidate.export.frame_count} timeline frames`;
}

function showGenerationCandidates(workflow, candidates = state.generationCandidates[workflow]) {
  if (!candidates?.length) return;
  state.activeCandidateWorkflow = workflow;
  state.generationCandidates[workflow] = candidates;
  const grid = $('#generationCandidateGrid');
  grid.innerHTML = '';
  candidates.forEach((candidate, index) => {
    const card = document.createElement('button');
    const seed = candidate.generation?.resolved_seed || 'unknown';
    const skipped = candidate.source?.rejected_indices?.length || 0;
    card.type = 'button';
    card.className = 'generation-candidate-card';
    card.dataset.jobId = candidate.job_id;
    card.innerHTML = `<span class="candidate-card-heading"><strong>Candidate ${index + 1}</strong><em>Seed ${seed}</em></span><span class="candidate-animation checkerboard"><img src="${candidate.export.animation_url}" alt="Animated preview of candidate ${index + 1}"></span><span class="candidate-card-meta"><b></b><span>${candidate.export.frame_count} frames${skipped ? ` · ${skipped} rejected` : ''}</span></span>`;
    card.querySelector('.candidate-card-meta b').textContent = candidateModelLabel(candidate);
    card.addEventListener('click', () => selectGenerationCandidate(candidate.job_id));
    grid.appendChild(card);
  });
  $('#generationCandidateSummary').textContent = `${candidates.length} complete local render${candidates.length === 1 ? '' : 's'}. Each candidate keeps its own source video, masters, exports and seed.`;
  selectGenerationCandidate(candidates[0].job_id);
  const dialog = $('#generationCandidatesDialog');
  if (!dialog.open) { dialog.showModal(); grid.firstElementChild.focus(); }
}

function storeGenerationCandidates(workflow, candidates) {
  state.generationCandidates[workflow] = candidates;
  $(`#review${workflow === 'prompt' ? 'Prompt' : 'Guided'}CandidatesButton`).classList.toggle('hidden', candidates.length === 0);
}

function activateStage(stage, persist = true) {
  const tab = $(`.stage-tab[data-stage="${stage}"]`);
  if (!tab || tab.disabled) stage = 'setup';
  state.activeStage = stage;
  $$('.stage-view').forEach((view) => view.classList.toggle('active', view.dataset.stageView === stage));
  $$('.stage-tab').forEach((button) => {
    const active = button.dataset.stage === stage;
    button.classList.toggle('active', active);
    if (active) button.setAttribute('aria-current', 'page'); else button.removeAttribute('aria-current');
  });
  if (persist) localStorage.setItem('spriteStudioActiveStage', stage);
  if (stage === 'curation') refreshPreview();
  if (stage === 'setup') loadUnfinished();
}

$$('.stage-tab').forEach((button) => button.addEventListener('click', () => activateStage(button.dataset.stage)));

function setJobStagesEnabled(enabled) {
  $$('.stage-tab[data-stage="curation"], .stage-tab[data-stage="export"]').forEach((button) => { button.disabled = !enabled; });
}

const DOCKS = { source: ['--source-dock-width', 'spriteStudioSourceDockWidth'], inspector: ['--inspector-dock-width', 'spriteStudioInspectorDockWidth'] };
const dockWidth = (kind) => Number.parseFloat(getComputedStyle(document.documentElement).getPropertyValue(DOCKS[kind][0]));
const roomForDocks = () => window.innerWidth - 350;  // the rest belongs to the middle

/** Gives the side panels the widths someone chose, or less where the window is too small for both. */
function fitDocks() {
  const { style } = document.documentElement;
  Object.values(DOCKS).forEach(([property]) => style.removeProperty(property));
  const chosen = [];
  let room = roomForDocks();
  for (const [kind, [property, key]] of Object.entries(DOCKS)) {
    const width = Number(localStorage.getItem(key));
    if (width) chosen.push([property, width]); else room -= dockWidth(kind);
  }
  const scale = Math.max(0, Math.min(1, room / chosen.reduce((sum, [, width]) => sum + width, 0)));
  chosen.forEach(([property, width]) => style.setProperty(property, `${Math.floor(width * scale)}px`));
}

function installDockSplitters() {
  const root = document.documentElement;
  fitDocks();
  $$('.setup-grid').forEach((grid) => {
    const docks = [...grid.children].filter((child) => child.classList.contains('dock'));
    if (docks.length !== 3) return;
    const left = document.createElement('div');
    left.className = 'dock-splitter'; left.dataset.splitter = 'source'; left.setAttribute('role', 'separator'); left.setAttribute('aria-label', 'Resize the source panel');
    const right = document.createElement('div');
    right.className = 'dock-splitter'; right.dataset.splitter = 'inspector'; right.setAttribute('role', 'separator'); right.setAttribute('aria-label', 'Resize the inspector');
    grid.insertBefore(left, docks[1]);
    grid.insertBefore(right, docks[2]);
  });
  $$('.dock-splitter').forEach((splitter) => splitter.addEventListener('pointerdown', (event) => {
    event.preventDefault();
    splitter.setPointerCapture(event.pointerId);
    splitter.classList.add('dragging'); document.body.classList.add('resizing');
    const kind = splitter.dataset.splitter;
    const [property, key] = DOCKS[kind];
    const other = kind === 'source' ? 'inspector' : 'source', otherWidth = dockWidth(other), otherKey = DOCKS[other][1];
    const most = roomForDocks() - otherWidth;
    const move = (pointer) => {
      const width = kind === 'source'
        ? Math.max(210, Math.min(460, most, pointer.clientX))
        : Math.max(280, Math.min(540, most, window.innerWidth - pointer.clientX));
      root.style.setProperty(property, `${width}px`);
      localStorage.setItem(key, String(Math.round(width)));
      if (localStorage.getItem(otherKey)) localStorage.setItem(otherKey, String(otherWidth));  // as it looks now, or the next start would share the room out differently
    };
    const up = () => { splitter.classList.remove('dragging'); document.body.classList.remove('resizing'); splitter.removeEventListener('pointermove', move); splitter.removeEventListener('pointerup', up); };
    splitter.addEventListener('pointermove', move); splitter.addEventListener('pointerup', up);
  }));
}

function setConsoleOpen(open) {
  const drawer = $('#consoleDrawer');
  const saved = Math.max(180, Number(localStorage.getItem('spriteStudioConsoleHeight')) || 310);
  const maximumOpenHeight = Math.max(180, window.innerHeight - appBarHeight() - 420);
  const height = open ? Math.min(saved, maximumOpenHeight) : 44;
  document.documentElement.style.setProperty('--console-height', `${height}px`);
  fitTimelineToWorkspace(height);
  $('#consoleTab').setAttribute('aria-expanded', String(open));
  $('#consoleBody').classList.toggle('hidden', !open);
  drawer.classList.toggle('open', open);
}

function appBarHeight() { return $('.app-bar').offsetHeight; }

function fitTimelineToWorkspace(consoleHeight) {
  const preferred = Math.max(170, Number(localStorage.getItem('spriteStudioTimelineHeight')) || 250);
  const maximum = Math.max(170, window.innerHeight - appBarHeight() - consoleHeight - 205);
  document.documentElement.style.setProperty('--timeline-height', `${Math.min(preferred, maximum)}px`);
}

function installVerticalResizers() {
  const root = document.documentElement;
  const timelineSaved = Number(localStorage.getItem('spriteStudioTimelineHeight'));
  if (timelineSaved) root.style.setProperty('--timeline-height', `${timelineSaved}px`);
  const consoleHandle = $('#consoleResizeHandle');
  consoleHandle.addEventListener('pointerdown', (event) => {
    event.preventDefault(); setConsoleOpen(true); consoleHandle.setPointerCapture(event.pointerId); consoleHandle.classList.add('dragging');
    const move = (pointer) => { const height = Math.max(180, Math.min(window.innerHeight * .68, window.innerHeight - pointer.clientY)); root.style.setProperty('--console-height', `${height}px`); fitTimelineToWorkspace(height); localStorage.setItem('spriteStudioConsoleHeight', String(Math.round(height))); };
    const up = () => { consoleHandle.classList.remove('dragging'); consoleHandle.removeEventListener('pointermove', move); consoleHandle.removeEventListener('pointerup', up); };
    consoleHandle.addEventListener('pointermove', move); consoleHandle.addEventListener('pointerup', up);
  });
  const timelineDock = $('.timeline-dock');
  timelineDock.addEventListener('pointermove', (event) => timelineDock.classList.toggle('resize-hover', event.clientY - timelineDock.getBoundingClientRect().top < 8));
  timelineDock.addEventListener('pointerdown', (event) => {
    if (event.clientY - timelineDock.getBoundingClientRect().top >= 8) return;
    event.preventDefault(); timelineDock.setPointerCapture(event.pointerId);
    const bottom = Number.parseFloat(getComputedStyle(root).getPropertyValue('--timeline-height')) + event.clientY;
    const move = (pointer) => { const height = Math.max(170, Math.min(440, bottom - pointer.clientY)); root.style.setProperty('--timeline-height', `${height}px`); localStorage.setItem('spriteStudioTimelineHeight', String(Math.round(height))); };
    const up = () => { timelineDock.removeEventListener('pointermove', move); timelineDock.removeEventListener('pointerup', up); };
    timelineDock.addEventListener('pointermove', move); timelineDock.addEventListener('pointerup', up);
  });
}

window.addEventListener('resize', () => {
  fitDocks();
  setConsoleOpen($('#consoleDrawer').classList.contains('open'));
});

function setViewerSplitRatio(ratio) {
  const split = $('#viewerSplit');
  if (!split) return;
  const safe = Math.max(0.3, Math.min(0.7, Number(ratio) || 0.5));
  split.style.gridTemplateColumns = `minmax(0, ${safe * 100}fr) 5px minmax(324px, ${(1 - safe) * 100}fr)`;  // its controls need this width
  $('#viewerSplitHandle')?.setAttribute('aria-valuenow', String(Math.round(safe * 100)));
  localStorage.setItem('spriteStudioViewerSplitRatio', String(safe));
}

function installViewerSplitter() {
  const split = $('#viewerSplit');
  const handle = $('#viewerSplitHandle');
  if (!split || !handle) return;
  setViewerSplitRatio(Number(localStorage.getItem('spriteStudioViewerSplitRatio')) || 0.5);
  handle.setAttribute('aria-valuemin', '30');
  handle.setAttribute('aria-valuemax', '70');
  handle.addEventListener('pointerdown', (event) => {
    event.preventDefault();
    handle.setPointerCapture(event.pointerId);
    handle.classList.add('dragging');
    document.body.classList.add('resizing');
    const move = (pointer) => {
      const rect = split.getBoundingClientRect();
      setViewerSplitRatio((pointer.clientX - rect.left) / Math.max(1, rect.width));
    };
    const up = () => {
      handle.classList.remove('dragging');
      document.body.classList.remove('resizing');
      handle.removeEventListener('pointermove', move);
      handle.removeEventListener('pointerup', up);
    };
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', up);
  });
  handle.addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    const current = Number(localStorage.getItem('spriteStudioViewerSplitRatio')) || 0.5;
    setViewerSplitRatio(current + (event.key === 'ArrowLeft' ? -0.05 : 0.05));
  });
}

function toast(message, error = false) {
  const element = $('#toast');
  element.textContent = message;
  element.classList.toggle('error', error);
  element.classList.remove('hidden');
  if (element.showPopover) { if (element.matches(':popover-open')) element.hidePopover(); element.showPopover(); }  // shown last: above an open dialog
  clearTimeout(element._timer);
  element._timer = setTimeout(() => element.classList.add('hidden'), 4500);
}

function cacheBust(url) {
  return `${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}`;
}

async function readResponse(response) {
  const text = await response.text();
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text.trim() || `Request failed with HTTP ${response.status}.` };
  }
}

async function copyText(text, successMessage) {
  try {
    await navigator.clipboard.writeText(text);
    toast(successMessage);
  } catch {
    toast('Clipboard access was unavailable.', true);
  }
}

function formatActivityEntry(entry) {
  const stamp = entry.timestamp ? `[${entry.timestamp}] ` : '';
  const level = entry.level && entry.level !== 'info' ? `${entry.level.toUpperCase()}: ` : '';
  return `${stamp}${entry.source === 'comfy' ? '[COMFY] ' : ''}${level}${entry.message}`;
}

function renderConsole(entries) {
  const output = $('#consoleOutput');
  const nearBottom = output.scrollHeight - output.scrollTop - output.clientHeight < 36;
  const visible = entries.filter((entry) => !state.hiddenLogIds.has(entry.id));
  output.textContent = visible.map(formatActivityEntry).join('\n');
  if (nearBottom) output.scrollTop = output.scrollHeight;
}

function updateWarningBadge() {
  $('#consoleWarningCount').textContent = String(state.unreadWarnings);
  $('#consoleWarning').classList.toggle('hidden', state.unreadWarnings === 0);
}

async function pollActivity() {
  try {
    const response = await fetch('/api/activity', { cache: 'no-store' });
    const data = await readResponse(response);
    $('#activityStage').textContent = String(data.stage || 'idle').replaceAll('_', ' ');
    $('#activityStage').classList.toggle('error', data.stage === 'error');
    $('#activityMessage').textContent = data.message || '';
    if (state.generationActive && !data.active) loadUnfinished();  // it may have been an agent's, or begun before this page was reloaded
    state.generationActive = Boolean(data.active);
    clearTimeout(state.followTimer);
    if (data.active && !activityWatchers) state.followTimer = setTimeout(pollActivity, 2000);  // nothing on this page waits for it
    $('#cancelButton').disabled = !data.active;
    const progressTotal = Math.max(1, Number(data.progress_total) || 7);
    const progressCurrent = Math.max(0, Math.min(progressTotal, Number(data.progress_current) || 0));
    const progress = $('#generationProgress');
    progress.classList.toggle('active', Boolean(data.active));
    progress.setAttribute('aria-valuenow', String(progressCurrent));
    progress.setAttribute('aria-valuemax', String(progressTotal));
    $('#generationProgressFill').style.width = `${(progressCurrent / progressTotal) * 100}%`;
    const entries = data.entries || [
      ...(data.events || []).map((message, index) => ({ id: `legacy-app-${index}`, message, level: 'info', source: 'sprite-studio', timestamp: '' })),
      ...(data.backend_log || []).map((message, index) => ({ id: `legacy-comfy-${index}`, message, level: 'info', source: 'comfy', timestamp: '' })),
    ];
    const drawerOpen = $('#consoleTab').getAttribute('aria-expanded') === 'true';
    entries.forEach((entry) => {
      if ((entry.level === 'warning' || entry.level === 'error') && !state.seenWarningIds.has(entry.id)) {
        state.seenWarningIds.add(entry.id);
        if (!drawerOpen) state.unreadWarnings += 1;
      }
    });
    state.activityEntries = entries;
    updateWarningBadge();
    renderConsole(entries);
  } catch (error) {
    $('#activityMessage').textContent = `Could not read local activity: ${error.message}`;
    $('#generationProgress').classList.remove('active');
  }
}

let activityWatchers = 0;  // two things can wait at once: a render, and one that is refused because of it

function startActivityPolling() {
  activityWatchers += 1;
  if (state.activityTimer) clearInterval(state.activityTimer);
  pollActivity();
  state.activityTimer = setInterval(pollActivity, 1000);
}

function stopActivityPolling() {
  activityWatchers -= 1;
  if (!activityWatchers) {
    clearInterval(state.activityTimer);
    state.activityTimer = null;
  }
  pollActivity();
}

$('#consoleTab').addEventListener('click', () => {
  const open = $('#consoleTab').getAttribute('aria-expanded') === 'true';
  setConsoleOpen(!open);
  if (!open) {
    state.unreadWarnings = 0;
    updateWarningBadge();
    const output = $('#consoleOutput');
    output.scrollTop = output.scrollHeight;
    pollActivity();
  }
});

$('#copyLogsButton').addEventListener('click', () => copyText($('#consoleOutput').textContent, 'Console copied.'));
$('#clearLogsButton').addEventListener('click', () => {
  state.activityEntries.forEach((entry) => state.hiddenLogIds.add(entry.id));
  renderConsole(state.activityEntries);
});

$('#closeAppButton').addEventListener('click', async () => {
  const button = $('#closeAppButton');
  button.disabled = true;
  button.textContent = 'Closing…';
  try {
    let data;
    if (window.pywebview?.api?.close_app) {
      data = await window.pywebview.api.close_app();
      if (!data.closing) { button.disabled = false; button.textContent = 'Close app'; return; }
    } else {
      if (state.generationActive && !window.confirm('A generation is still running. Close SpriteTake Studio and cancel it?')) { button.disabled = false; button.textContent = 'Close app'; return; }
      const response = await fetch('/api/shutdown', { method: 'POST' });
      data = await readResponse(response);
      if (!response.ok) throw new Error(data.detail || 'SpriteTake Studio could not close cleanly.');
    }
    if (state.activityTimer) clearInterval(state.activityTimer);
    if (state.curationTimer) clearTimeout(state.curationTimer);
    if (state.previewTimer) clearTimeout(state.previewTimer);
    if (state.promptTimer) clearTimeout(state.promptTimer);
    $('#shutdownScreen').classList.remove('hidden');
    if (!window.pywebview?.api) window.setTimeout(() => window.close(), 350);
  } catch (error) {
    button.disabled = false;
    button.textContent = 'Close app';
    toast(`Close failed: ${error.message}`, true);
  }
});

const IMAGE_USES = { reference: 'Identity/style reference', first_frame: 'First frame / return to start', first_last: 'First + last frames' };

function activeModel() {
  return state.model || { id: 'minimax_h3', label: 'the video model', fps: 24, resolution: [768, 768], length_options: [124, 192], conditioning_modes: {} };
}
const usesH3 = () => activeModel().id === 'minimax_h3';

function closestLength(frames) {  // presets give lengths in H3's 24 fps frames; other models are matched by duration
  const { length_options: lengths, fps } = activeModel();
  if (lengths.includes(frames)) return frames;
  return lengths.reduce((best, n) => (Math.abs(n - (frames / 24) * fps) < Math.abs(best - (frames / 24) * fps) ? n : best));
}

async function loadStatus() {
  try {
    const response = await fetch('/api/status');
    const data = await readResponse(response);
    state.model = data.video_models?.[data.active_model];
    state.features = data.features || {};
    state.comfyReady = data.comfy_ready;
    const model = activeModel();
    const ready = model.prompt_ready || model.guided_ready;
    $('#statusPill').textContent = !data.comfy_ready ? 'ComfyUI not connected' : `${model.label} · ${ready ? 'ready' : 'files missing'}`;
    $('#statusPill').dataset.state = data.comfy_ready && ready ? 'ready' : 'missing';
    $('#modelsButton').classList.toggle('attention', !data.comfy_ready || !ready);
    state.availableModels = data.available_models || [];
    const qwenReady = Boolean(data.qwen_preparation?.ready);
    $('#qwenPrepOption').disabled = !qwenReady;
    $('#qwenPrepOption').textContent = qwenReady ? 'Local Qwen pose preparation' : 'Local Qwen preparation · see Models';
    syncModelOptions();
    syncPromptUI();
    syncGuidedMotionUI();
    if (!data.comfy_ready && !state.modelsOffered) {
      state.modelsOffered = true;
      window.openModels?.();
    }
  } catch {
    $('#statusPill').textContent = 'Status unavailable';
    delete $('#statusPill').dataset.state;
  }
}
window.refreshModelStatus = loadStatus;

function syncModelPicker() {
  const model = activeModel();
  for (const select of $$('.engine-select')) {
    const guided = Boolean(select.closest('#guidedForm'));
    const fits = (modes) => (guided ? modes.includes('guided') : modes.some((mode) => mode in IMAGE_USES));
    const groups = [['Ready to use', []], [state.comfyReady ? 'Needs a download' : 'Connect ComfyUI to see which you have', []],
      [guided ? 'Cannot follow a motion clip' : 'Only follows motion clips', []]];
    for (const item of state.availableModels) {
      const modes = Object.keys(item.missing_bytes);
      const place = !fits(modes) ? 2 : fits(item.ready_modes) ? 0 : 1;
      const least = Math.min(...modes.filter((mode) => fits([mode])).map((mode) => item.missing_bytes[mode]));
      const size = place === 1 && state.comfyReady && least ? ` · ${(least / 1e9).toFixed(1)} GB` : '';
      const option = new Option(item.label + size, item.id);
      option.disabled = place === 2;
      option.dataset.download = place === 1 ? 'yes' : '';
      groups[place][1].push(option);
    }
    select.replaceChildren(...groups.filter(([, options]) => options.length).map(([label, options]) => {
      const group = document.createElement('optgroup');
      group.label = label;
      group.append(...options);
      return group;
    }), new Option('More models…', 'more'));
    select.value = model.id;
    const active = state.availableModels.find((item) => item.id === model.id);
    select.nextElementSibling.textContent = guided && guidedUsesKimodo() ? 'Generated motion always uses MiniMax H3.'
      : !active || fits(Object.keys(active.missing_bytes)) ? `${model.resolution.join('×')} · ${model.fps} FPS`
        : guided ? `${model.label} cannot follow a motion clip. Choose another model.`
          : `${model.label} only follows motion clips. Choose another model, or use Guided animation.`;
  }
}

async function chooseModel(select) {
  const { value } = select;
  if (value === 'more' || select.selectedOptions[0].dataset.download) {
    syncModelPicker();  // the choice counts once the files are there
    window.openModels?.(value === 'more' ? null : value);
    return;
  }
  try {
    const response = await fetch('/api/setup/pack', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ pack: value }),
    });
    const data = await readResponse(response);
    if (!response.ok) throw new Error(data.detail || 'Could not change the model.');
  } catch (error) {
    toast(error.message, true);
  }
  await loadStatus();
}
$$('.engine-select').forEach((select) => select.addEventListener('change', () => chooseModel(select)));

function syncModelOptions() {
  const model = activeModel();
  const uses = $('#conditioningMode');
  for (const option of uses.options) {
    const mode = model.conditioning_modes[option.value];
    option.hidden = Boolean(mode?.unsupported);
    option.disabled = !mode?.ready;
    const missing = !mode?.ready && !mode?.unsupported;
    option.toggleAttribute('data-missing', missing);
    option.textContent = `${IMAGE_USES[option.value]}${missing ? ' · see Models' : ''}`;
  }
  if (uses.selectedOptions[0]?.disabled) {
    const usable = [...uses.options].find((option) => !option.disabled) || [...uses.options].find((option) => !option.hidden);
    if (uses.value === 'first_frame' && $('#endingBehavior').value === 'vanish') state.firstFrameWanted = true;
    if (usable) uses.value = usable.value;
  }
  if (state.firstFrameWanted && $('#endingBehavior').value === 'vanish') useFirstFrame(true);
  const lengths = $('#videoFrames');
  const wanted = Number(lengths.value) || 124;
  lengths.replaceChildren(...model.length_options.map((n) => new Option(`${n} frames · ${Number((n / model.fps).toFixed(2))} seconds`, String(n))));
  lengths.value = String(closestLength(wanted));
  $('#promptRunNote').textContent = `Renders on this computer with ${model.label}.`;
  $('#guidedMotionSource option[value="upload"]').disabled = !model.guided_ready;
  $('#guidedMotionSource option[value="kimodo"]').hidden = !state.features.pose_control;
  $('#inbetweenGroup').classList.toggle('hidden', !state.features.inbetween);
  syncSubject();
}

function syncPromptUI() {
  const model = activeModel();
  const offered = Object.values(model.conditioning_modes).some((mode) => !mode.unsupported);
  $('#promptAvailability').textContent = !state.comfyReady ? 'Connect ComfyUI in Models' : model.prompt_ready ? `Ready · ${model.label}` : offered ? `${model.label} · files missing` : 'Not offered by this model';
  $('#promptAvailability').classList.toggle('attention', !state.comfyReady || (offered && !model.prompt_ready));
  $('#rawH3PromptWarning').classList.toggle('hidden', $('#enhancePrompt').checked);
  syncEndpointControls();
  showPresetAdvice(selectedPreset());
  schedulePromptPreview();
}

$('#conditioningMode').addEventListener('change', () => { state.firstFrameChosen = state.firstFrameWanted = false; syncEndpointControls(); schedulePromptPreview(); });
$('#videoFrames').addEventListener('change', schedulePromptPreview);

function guidedUsesKimodo() {
  return $('#guidedMotionSource').value === 'kimodo';
}

function guidedButtonLabel() {
  return guidedUsesKimodo() ? 'Generate from the described motion' : 'Generate guided animation';
}

function syncGuidedMotionUI() {
  const kimodo = guidedUsesKimodo();
  $('#guidedMotionFields').classList.toggle('hidden', !kimodo);
  $('#guidedVideoHeading').classList.toggle('hidden', kimodo);
  $('#guidedVideoDrop').classList.toggle('hidden', kimodo);
  $('#guidedSeamlessLoop').closest('label').classList.toggle('hidden', kimodo);
  $('#h3GuidedNotice').classList.toggle('hidden', kimodo || !usesH3());
  $('#guidedRunNote').textContent = kimodo
    ? 'Kimodo generates the motion from your prompt in about a minute (the first one also downloads about 17.5 GB, see docs/kimodo.md); H3 then follows its keypoints frame for frame through the Fun ControlNet at 768×768. Each candidate uses a different motion seed.'
    : usesH3() ? 'The driving clip is fitted to 24 FPS and 768×768 without cropping. Maximum duration is 15.08 seconds.'
      : `The driving clip is fitted to ${activeModel().fps} FPS and ${activeModel().resolution.join('×')} without cropping. A clip longer than this model can make is refused.`;
  const model = activeModel();
  const unsupported = !model.guided_ready && !model.supported_workflows?.includes('guided_motion_reference');
  state.guidedAvailable = kimodo ? Boolean(state.features?.pose_control) : Boolean(model.guided_ready);
  state.guidedMessage = !state.comfyReady ? 'Connect ComfyUI in Models first.'
    : unsupported && !kimodo ? `${model.label} cannot follow a motion clip. Choose another video model.`
      : !state.guidedAvailable ? `${model.label} needs more files to follow a motion clip. Open Models to download them.`
        : usesH3() || kimodo ? 'MiniMax H3 reads an uploaded driving clip as a generative motion reference, or follows a Kimodo motion frame for frame.'
          : `${model.label} follows the motion clip you upload.`;
  $('#generationNotice').textContent = state.guidedMessage;
  $('#guidedAvailability').textContent = !state.guidedAvailable ? (unsupported && state.comfyReady ? 'Not offered by this model' : 'See Models')
    : kimodo ? 'Ready · generated motion, pose control' : 'Ready · follows a motion clip';
  $('#guidedAvailability').classList.toggle('attention', !state.guidedAvailable && !(unsupported && state.comfyReady));
  $('#guidedGenerateButton').textContent = guidedButtonLabel();
  syncModelPicker();
  scheduleGuidedPromptPreview();
}

$('#guidedMotionSource').addEventListener('change', syncGuidedMotionUI);

$('#statusPill').addEventListener('click', () => window.openModels?.());

$$('.mode-card').forEach((button) => {
  button.addEventListener('click', () => {
    $$('.mode-card').forEach((item) => { item.classList.toggle('active', item === button); item.setAttribute('aria-pressed', String(item === button)); });
    const mode = button.dataset.mode;
    $('#generationForm').classList.toggle('hidden', mode !== 'prompt');
    $('#guidedForm').classList.toggle('hidden', mode !== 'guided');
    $('#processForm').classList.toggle('hidden', mode !== 'import');
    $('#generationNotice').classList.toggle('hidden', mode !== 'guided');
    if (mode === 'guided') $('#generationNotice').textContent = state.guidedMessage;
  });
});

function syncPreparationControls() {
  $('#preparedOrientation').disabled = $('#firstFramePrep').value !== 'qwen';
}
function syncEndpointControls() {
  const pair = $('#conditioningMode').value === 'first_last';
  $('#lastFrameField').classList.toggle('hidden', !pair);
  if (pair && !state.endpointSettings) {
    state.endpointSettings = { ending: $('#endingBehavior').value, preparation: $('#firstFramePrep').value };
  }
  if (pair) {
    $('#endingBehavior').value = 'hold';
    $('#firstFramePrep').value = 'normalize';
  } else if (state.endpointSettings) {
    $('#endingBehavior').value = state.endpointSettings.ending;
    $('#firstFramePrep').value = state.endpointSettings.preparation;
    state.endpointSettings = null;
  }
  const endings = pair ? null : activeModel().conditioning_modes[$('#conditioningMode').value]?.endings;
  for (const option of $('#endingBehavior').options) option.disabled = Boolean(endings && !endings.includes(option.value));
  if ($('#endingBehavior').selectedOptions[0]?.disabled) $('#endingBehavior').value = endings[0];
  $('#endingBehavior').disabled = pair;
  $('#firstFramePrep').disabled = pair;
  $('#subjectRoom').disabled = pair;  // two pictures keep their own places
  syncPreparationControls();
  syncBackgroundModes();
}
$('#firstFramePrep').addEventListener('change', syncPreparationControls);
syncPreparationControls();

function validReference(file) {
  const extension = file?.name?.split('.').pop()?.toLowerCase();
  return Boolean(file && (['image/png', 'image/jpeg', 'image/webp'].includes(file.type) || ['png', 'jpg', 'jpeg', 'webp'].includes(extension)));
}

/** The name of the chosen file in its zone, or the invitation when there is none. */
function showFileName(selector, file, invitation) {
  $(selector).textContent = file?.name || invitation;
  $(selector).title = file?.name || '';
}

function setReferenceFile(file) {
  if (file && !validReference(file)) {
    toast('Reference image must be PNG, JPEG or WebP.', true);
    return;
  }
  if (state.referenceUrl) URL.revokeObjectURL(state.referenceUrl);
  state.referenceFile = file || null;
  state.referenceUrl = file ? URL.createObjectURL(file) : null;
  showFileName('#referenceName', file, 'or choose a PNG, JPEG or WebP');
  $('#referencePreview').classList.toggle('hidden', !file);
  $('#referenceActions').classList.toggle('hidden', !file);
  $('#referenceDrop').classList.toggle('has-file', Boolean(file));
  if (file) $('#referencePreview').src = state.referenceUrl;
  else $('#referenceInput').value = '';
  schedulePromptPreview();  // its colours can decide the backdrop
}

wireDropZone('#referenceDrop', '#referenceInput', setReferenceFile);
acceptDrops('#referenceDrop', setReferenceFile, '#referenceActions');  // these two buttons lie over the picture
$('#replaceReference').addEventListener('click', () => $('#referenceInput').click());
$('#removeReference').addEventListener('click', () => setReferenceFile(null));
function setLastFrameFile(file) {
  if (file && !validReference(file)) return toast('Ending image must be PNG, JPEG or WebP.', true);
  if (state.lastFrameUrl) URL.revokeObjectURL(state.lastFrameUrl);
  state.lastFrameFile = file || null;
  state.lastFrameUrl = file ? URL.createObjectURL(file) : null;
  showFileName('#lastFrameName', file, 'or choose PNG, JPEG or WebP');
  $('#lastFramePreview').classList.toggle('hidden', !file);
  $('#removeLastFrame').classList.toggle('hidden', !file);
  $('#lastFrameDrop').classList.toggle('has-file', Boolean(file));
  if (file) $('#lastFramePreview').src = state.lastFrameUrl;
  else { $('#lastFrameInput').value = ''; $('#lastFramePreview').removeAttribute('src'); }
  schedulePromptPreview();
}
wireDropZone('#lastFrameDrop', '#lastFrameInput', setLastFrameFile);
$('#removeLastFrame').addEventListener('click', () => setLastFrameFile(null));
/** Shows a chosen clip in its zone. The picture replaces the text only once there is one: a page cannot play a GIF or AVI. */
function previewClip(zoneSelector, previewSelector, nameSelector, url) {
  const zone = $(zoneSelector), preview = $(previewSelector);
  const show = (visible) => { preview.classList.toggle('hidden', !visible); zone.classList.toggle('has-file', visible); };
  show(false);
  zone.classList.toggle('chosen', Boolean(url));
  const noPicture = () => {
    if (!preview.classList.contains('hidden')) return;
    preview.onloadeddata = preview.onerror = null;
    $(nameSelector).textContent += ' · no preview for this format';
  };
  preview.onloadeddata = () => {
    if (!preview.videoWidth) return noPicture();  // only its sound can be played
    show(true);
    preview.play().catch(() => {});
  };
  preview.onerror = noPicture;
  if (url) preview.src = url; else preview.removeAttribute('src');
}

const WRONG_VIDEO = 'The motion video must be MP4, WebM, MOV, MKV, AVI or GIF.';
$('#videoInput').addEventListener('change', (event) => {
  let file = event.target.files[0];
  if (file && !validVideo(file)) {
    toast(WRONG_VIDEO, true);
    event.target.value = '';
    file = null;
  }
  showFileName('#videoName', file, 'or choose a local file');
  if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
  state.videoUrl = file ? URL.createObjectURL(file) : null;
  previewClip('#videoDrop', '#videoPreview', '#videoName', state.videoUrl);
});
acceptDrops('#videoDrop', (file) => {
  if (!file) return;
  if (!validVideo(file)) return toast(WRONG_VIDEO, true);
  const chosen = new DataTransfer();
  chosen.items.add(file);
  $('#videoInput').files = chosen.files;
  $('#videoInput').dispatchEvent(new Event('change', { bubbles: true }));
});

function setGuidedReferenceFile(file) {
  if (file && !validReference(file)) return toast('Guided reference must be PNG, JPEG or WebP.', true);
  if (state.guidedReferenceUrl) URL.revokeObjectURL(state.guidedReferenceUrl);
  state.guidedReferenceFile = file || null;
  state.guidedReferenceUrl = file ? URL.createObjectURL(file) : null;
  showFileName('#guidedReferenceName', file, 'or choose a PNG, JPEG or WebP');
  $('#guidedReferencePreview').classList.toggle('hidden', !file);
  $('#guidedReferenceDrop').classList.toggle('has-file', Boolean(file));
  if (file) $('#guidedReferencePreview').src = state.guidedReferenceUrl;
  else $('#guidedReferenceInput').value = '';
  scheduleGuidedPromptPreview();
}

function validVideo(file) {
  const extension = file?.name?.split('.').pop()?.toLowerCase();
  return Boolean(file && (file.type?.startsWith('video/') || ['mp4', 'webm', 'mov', 'mkv', 'avi', 'gif'].includes(extension)));
}

function setGuidedVideoFile(file) {
  if (file && !validVideo(file)) return toast('Driving clip must be MP4, WebM, MOV, MKV, AVI or GIF.', true);
  if (state.guidedVideoUrl) URL.revokeObjectURL(state.guidedVideoUrl);
  state.guidedVideoFile = file || null;
  state.guidedVideoUrl = file ? URL.createObjectURL(file) : null;
  showFileName('#guidedVideoName', file, 'or choose MP4, WebM, MOV, MKV, AVI or GIF');
  state.guidedVideoDuration = 0;
  $('#h3GuidedDuration').textContent = '';
  if (!file) $('#guidedVideoInput').value = '';
  $('#guidedVideoPreview').onloadedmetadata = () => {
    state.guidedVideoDuration = Number($('#guidedVideoPreview').duration) || 0;
    if (!usesH3()) return;
    const rawFrames = Math.round(state.guidedVideoDuration * 24);
    const effectiveFrames = Math.max(124, Math.min(362, 17 * Math.round((rawFrames - 5) / 17) + 5));
    $('#h3GuidedDuration').textContent = state.guidedVideoDuration > 15.08
      ? `This clip is ${state.guidedVideoDuration.toFixed(2)}s and exceeds H3’s 15.08s limit.`
      : `Effective H3 duration: ${effectiveFrames} frames / ${(effectiveFrames / 24).toFixed(2)}s.`;
  };
  previewClip('#guidedVideoDrop', '#guidedVideoPreview', '#guidedVideoName', state.guidedVideoUrl);
}

function wireDropZone(zoneSelector, inputSelector, setter) {
  const zone = $(zoneSelector);
  const input = $(inputSelector);
  zone.addEventListener('click', () => input.click());
  zone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      input.click();
    }
  });
  acceptDrops(zoneSelector, setter);
  input.addEventListener('change', () => {
    const [file] = input.files;
    input.value = '';  // so that the same file can be chosen again later
    if (file) setter(file);
  });
}

/** Takes a file dropped on the zone, or on another element that stands for it. */
function acceptDrops(zoneSelector, setter, onSelector = zoneSelector) {
  const zone = $(zoneSelector), target = $(onSelector);
  ['dragenter', 'dragover'].forEach((name) => target.addEventListener(name, (event) => {
    event.preventDefault();
    zone.classList.add('dragging');
  }));
  ['dragleave', 'dragend'].forEach((name) => target.addEventListener(name, () => zone.classList.remove('dragging')));
  target.addEventListener('drop', (event) => {
    event.preventDefault();
    zone.classList.remove('dragging');
    if (!event.dataTransfer.files.length) return;  // the picture in the zone itself was dragged a little
    if (event.dataTransfer.files.length > 1) return toast('Drop one file at a time.', true);
    setter(event.dataTransfer.files[0]);
  });
}

// A file dropped beside a zone would replace the app with that file
document.addEventListener('dragover', (event) => {
  if (event.defaultPrevented || !event.dataTransfer?.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'none';
});

wireDropZone('#guidedReferenceDrop', '#guidedReferenceInput', setGuidedReferenceFile);
wireDropZone('#guidedVideoDrop', '#guidedVideoInput', setGuidedVideoFile);

// Both forms show the final prompt open or folded, as it was left
$$('.prompt-preview').forEach((details, _, all) => {
  details.open = localStorage.getItem('spriteStudioFinalPrompt') !== 'closed';
  details.addEventListener('toggle', () => {
    localStorage.setItem('spriteStudioFinalPrompt', details.open ? 'open' : 'closed');
    all.forEach((other) => { if (other.open !== details.open) other.open = details.open; });
  });
});

/* What is being animated decides the wording, the presets, the hints and a few settings in all three forms. */
const GUIDED_ACTION = 'The character follows the driving performance exactly, with clear readable full-body poses.';
state.guidedBaseline = GUIDED_ACTION;  // what the page itself wrote there
const SUBJECTS = {
  character: { names: ['Knight', 'Wizard', 'Soldier', 'Ninja', 'Robot', 'Zombie', 'Skeleton'],
    best: 'Full body, readable feet, simple background, and the intended facing direction.' },
  creature: { names: ['Dog', 'Cat', 'Horse', 'Wolf', 'Bird', 'Bat', 'Fish', 'Spider', 'Slime', 'Dragon'],
    best: 'The whole animal with every leg and wing in view, a simple background, and the intended facing direction.' },
  vehicle: { names: ['Space ship', 'Car', 'Truck', 'Tank', 'Motorbike', 'Boat', 'Plane', 'Helicopter', 'Drone'],
    best: 'The whole vehicle as your game shows it, from the side or from above, on a simple background.' },
  object: { names: ['Coin', 'Gem', 'Key', 'Chest', 'Crate', 'Barrel', 'Door', 'Potion', 'Sword', 'Ball'],
    best: 'The whole object as your game shows it, on a simple background.' },
  effect: { names: ['Grenade', 'Bomb', 'Barrel', 'Flame', 'Campfire', 'Torch', 'Fireball', 'Smoke cloud', 'Magic orb', 'Water drop'],
    best: 'What it happens to, such as a grenade, or the effect itself, such as a flame. It is drawn small, so the effect has room to grow.' },
};
const hasBody = () => ['character', 'creature'].includes(state.subject);

function rememberSubject() {
  localStorage.setItem('spriteStudioSubject', JSON.stringify({ kind: state.subject, name: state.subjectName }));
}

/** Shows the choice in every form and sets what follows from it. */
function syncSubject() {
  $$('.subject-select').forEach((select) => { select.value = state.subject; });
  $$('.subject-name').forEach((input) => { if (input !== document.activeElement) input.value = state.subjectName; });
  $('#bestInput').textContent = SUBJECTS[state.subject].best;
  const kimodo = $('#guidedMotionSource option[value="kimodo"]');
  kimodo.disabled = !state.features?.pose_control || state.subject !== 'character';
  const source = $('#guidedMotionSource');
  if (kimodo.disabled) {
    if (source.value === 'kimodo') source.dataset.wanted = 'yes';
    source.value = 'upload';
  } else {
    if (!activeModel().guided_ready || (source.dataset.wanted && !state.guidedVideoFile)) source.value = 'kimodo';
    source.dataset.wanted = '';
  }
  const guided = $('#guidedActionPrompt');
  if (!guided.value.trim() || guided.value === state.guidedBaseline) {
    guided.value = state.subject === 'character' && !state.subjectName ? GUIDED_ACTION
      : `The ${state.subjectName || state.subject.replace('effect', 'subject')} follows the movement of the driving clip exactly.`;
    state.guidedBaseline = guided.value;
  }
  syncBackgroundModes();
}

/** Video matte and Subject only follow one solid outline, which fire, smoke and anything that disappears do not have. */
function syncBackgroundModes() {
  for (const select of $$('select[name="background_mode"]')) {
    const seeThrough = state.subject === 'effect' || (select.form.id === 'generationForm' && $('#endingBehavior').value === 'vanish');
    for (const option of select.options) option.disabled = seeThrough && ['video_matte', 'character_only'].includes(option.value);
    if (select.selectedOptions[0]?.disabled) {
      select.dataset.wanted = select.value;
      select.value = 'chroma';
    } else if (!seeThrough && select.dataset.wanted) {  // the choice comes back with a sprite that allows it
      if (select.value === 'chroma') select.value = select.dataset.wanted;
      select.dataset.wanted = '';
    }
  }
}

const firstPreset = (kind) => state.presets.find((item) => item.built_in && item.subject === kind);

function setSubject(kind, name = '', { preset = true } = {}) {
  const other = kind !== state.subject;
  const chosen = selectedPreset();
  state.subject = kind;
  state.subjectName = name;
  rememberSubject();
  if (other) {
    $$('#positionLock, #guidedPositionLock').forEach((box) => { box.checked = hasBody(); });
    renderPresetOptions();
  }
  syncSubject();
  if (preset && !state.promptDirty) {
    if (other && (!chosen || chosen.built_in)) applyPreset(firstPreset(kind), true);
    else if (chosen?.built_in) applyPreset(chosen, true, true);
  } else if (preset && other && (!chosen || chosen.built_in)) {  // the text stays; its preset and that preset's ending were for something else
    if (chosen) applyPreset(null);
    if (state.startEnding && firstPreset(kind)) setEnding(firstPreset(kind).ending_behavior, true);
  }
  syncGuidedMotionUI();
  schedulePromptPreview();
}

/** With First + last frames the ending is held; the one meant here comes back with another image use. */
function setEnding(ending, start = false) {
  state.startEnding = start;  // only what this kind starts with, chosen by nobody
  if (state.endpointSettings) state.endpointSettings.ending = ending;
  else $('#endingBehavior').value = ending;
  useFirstFrame(ending === 'vanish');
  syncEndpointControls();
}

/** What bursts or disappears starts from exactly the picture; with a loose reference the model may redraw it.
    A flame that keeps burning does not: it would stop at that same picture once a cycle. */
function useFirstFrame(wanted) {
  const uses = $('#conditioningMode');
  if (uses.value === 'first_last' || (!wanted && !state.firstFrameChosen)) return;
  const option = uses.querySelector(`option[value="${wanted ? 'first_frame' : 'reference'}"]`);
  state.firstFrameWanted = wanted && (option.disabled || option.hidden);
  if (option.disabled || option.hidden) return;
  state.firstFrameChosen = wanted && (state.firstFrameChosen || uses.value !== 'first_frame');
  uses.value = option.value;
  syncEndpointControls();
}

function presetPrompt(preset) {
  const name = state.subjectName;
  if (!name || !preset.built_in) return preset.prompt;
  return preset.template ? preset.template.replaceAll('{subject}', () => name) : preset.prompt.replace(/\b(the) character\b/gi, (_, the) => `${the} ${name}`);
}

/** Fit to stand after "the" in a sentence, by the same rules as the server (app/subjects.py). */
function cleanName(text) {
  return text.replace(/[<>[\]{}"]/g, ' ').replace(/\s+/g, ' ').replace(/^[ .,;:!?]+|[ .,;:!?]+$/g, '').replace(/^(the|an?)\s+/i, '');
}

$$('.subject-select').forEach((select) => select.addEventListener('change', () => setSubject(select.value)));
$$('.subject-name').forEach((input) => input.addEventListener('change', () => {
  const name = cleanName(input.value);
  input.value = name;
  if (name !== state.subjectName) { state.nameGiven = false; setSubject(state.subject, name); }
}));

function selectedPreset() {
  return state.presets.find((preset) => preset.id === state.activePresetId) || null;
}

function renderPresetOptions(selectedId = state.activePresetId) {
  const select = $('#presetSelect');
  select.innerHTML = '<option value="">Custom prompt…</option>';
  const groups = new Map();
  state.presets.filter((preset) => !preset.built_in || preset.subject === state.subject).forEach((preset) => {
    if (!groups.has(preset.group)) groups.set(preset.group, []);
    groups.get(preset.group).push(preset);
  });
  groups.forEach((presets, name) => {
    const group = document.createElement('optgroup');
    group.label = name;
    presets.forEach((preset) => {
      const option = document.createElement('option');
      option.value = preset.id;
      option.textContent = preset.name;
      group.appendChild(option);
    });
    select.appendChild(group);
  });
  select.value = selectedId || '';
}

function showPresetAdvice(preset) {
  $('#presetAdvice').classList.toggle('hidden', !preset);
  const custom = preset && !preset.built_in;
  $('#editPresetButton').classList.toggle('hidden', !custom);
  $('#deletePresetButton').classList.toggle('hidden', !custom);
  if (!preset) return;
  const values = preset.recommendations;
  $('#orientationAdvice').textContent = `Input: ${preset.orientation}`;
  $('#recommendationText').textContent = `Recommended: ${closestLength(values.video_frames)} source frames · ${values.frame_count} sprite frames · ${values.fps} FPS`;
}

/** renamed: the same preset again, only with another name in its text. */
function applyPreset(preset, force = false, renamed = false) {
  if (!preset) {
    state.activePresetId = '';
    renderPresetOptions('');
    showPresetAdvice(null);
    return;
  }
  if (!force && state.promptDirty && $('#actionPrompt').value.trim() && !window.confirm('Replace your edited prompt with this preset?')) {
    renderPresetOptions(state.activePresetId);
    return;
  }
  state.activePresetId = preset.id;
  const kind = preset.subject || 'character';
  const name = preset.built_in ? '' : preset.subject_name || '';  // the word its own text uses
  if (kind !== state.subject || (name ? name !== state.subjectName : state.nameGiven)) setSubject(kind, name, { preset: false });
  if (!renamed) state.nameGiven = Boolean(name);  // the page's own, not typed
  $('#actionPrompt').value = presetPrompt(preset);
  if (!renamed) {
    $('#subjectRoom').value = preset.built_in ? 'auto' : preset.room || 'auto';
    setEnding(preset.ending_behavior, preset === firstPreset(kind));
  }
  state.promptBaseline = $('#actionPrompt').value;
  state.promptDirty = false;
  renderPresetOptions(preset.id);
  showPresetAdvice(preset);
  schedulePromptPreview();
}

async function loadPresets(selectId = null) {
  const response = await fetch('/api/prompt-presets', { cache: 'no-store' });
  const data = await readResponse(response);
  if (!response.ok) throw new Error(data.detail || 'Could not load prompt presets.');
  state.presets = data.presets;
  renderPresetOptions(selectId || state.activePresetId);
  if (selectId) applyPreset(state.presets.find((preset) => preset.id === selectId), true, true);
  else if (!$('#actionPrompt').value) applyPreset(state.presets.find((preset) => preset.built_in && preset.subject === state.subject), true);
}

$('#presetSelect').addEventListener('change', (event) => {
  if (!event.target.value) return applyPreset(null);
  applyPreset(state.presets.find((preset) => preset.id === event.target.value));
});
$('#actionPrompt').addEventListener('input', () => {
  state.promptDirty = $('#actionPrompt').value !== state.promptBaseline;
  schedulePromptPreview();
});
$('#endingBehavior').addEventListener('change', (event) => { setEnding(event.target.value); schedulePromptPreview(); });
$('#generationForm select[name="background_hex"]').addEventListener('change', schedulePromptPreview);
$('#enhancePrompt').addEventListener('change', () => {
  $('#rawH3PromptWarning').classList.toggle('hidden', $('#enhancePrompt').checked);
  schedulePromptPreview();
});

$('#applyRecommendations').addEventListener('click', () => {
  const preset = selectedPreset();
  if (!preset) return;
  const values = preset.recommendations;
  $('#videoFrames').value = String(closestLength(values.video_frames));
  $('#spriteFrames').value = String(values.frame_count);
  $('#generationFps').value = String(values.fps);
  toast('Recommended settings applied.');
});

function customPresetPayload() {
  const from = selectedPreset();
  const edited = state.presets.find((item) => item.id === state.editingPresetId);
  const room = $('#subjectRoom').value;
  return {
    name: $('#customPresetName').value.trim(),
    group: $('#customPresetGroup').value.trim() || 'My presets',
    orientation: $('#customPresetOrientation').value.trim() || 'Match the intended in-game facing direction',
    prompt: $('#actionPrompt').value.trim(),
    ending_behavior: (state.endpointSettings && edited?.ending_behavior) || $('#endingBehavior').value,  // with two pictures the field only says 'hold'
    subject: state.subject,
    subject_name: state.subjectName,
    room: room === 'auto' ? from?.room || 'auto' : room,  // Automatic followed the preset this one was made from
    centred: Boolean(from?.centred),
    recommendations: {
      video_frames: Number($('#videoFrames').value) / activeModel().fps < 6.6 ? 124 : 192,  // presets are stored in H3 lengths
      frame_count: Number($('#spriteFrames').value),
      fps: Number($('#generationFps').value),
    },
  };
}

function openPresetDialog(preset = null) {
  if (!$('#actionPrompt').value.trim()) return toast('Write an action prompt before saving a preset.', true);
  state.editingPresetId = preset?.id || null;
  $('#presetDialogTitle').textContent = preset ? 'Edit custom preset' : 'Save custom preset';
  $('#customPresetName').value = preset?.name || '';
  $('#customPresetGroup').value = preset?.group || 'My presets';
  $('#customPresetOrientation').value = preset?.orientation || 'Match the intended in-game facing direction';
  $('#presetDialog').showModal();
}

$('#savePresetButton').addEventListener('click', () => openPresetDialog());
$('#editPresetButton').addEventListener('click', () => openPresetDialog(selectedPreset()));
$('#cancelPresetDialog').addEventListener('click', () => $('#presetDialog').close());
$('#presetDialogForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  const payload = customPresetPayload();
  if (!payload.name || !payload.prompt) return;
  const editing = state.editingPresetId;
  try {
    const response = await fetch(editing ? `/api/prompt-presets/${editing}` : '/api/prompt-presets', {
      method: editing ? 'PUT' : 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await readResponse(response);
    if (!response.ok) throw new Error(data.detail || 'Could not save the preset.');
    $('#presetDialog').close();
    await loadPresets(data.preset.id);
    toast(editing ? 'Custom preset updated.' : 'Custom preset saved.');
  } catch (error) {
    toast(error.message, true);
  }
});

$('#deletePresetButton').addEventListener('click', async () => {
  const preset = selectedPreset();
  if (!preset || preset.built_in || !window.confirm(`Delete custom preset “${preset.name}”?`)) return;
  try {
    const response = await fetch(`/api/prompt-presets/${preset.id}`, { method: 'DELETE' });
    const data = await readResponse(response);
    if (!response.ok) throw new Error(data.detail || 'Could not delete the preset.');
    state.activePresetId = '';
    state.promptBaseline = '';
    state.promptDirty = Boolean($('#actionPrompt').value);  // the text in the box is the only copy now
    await loadPresets();
    renderPresetOptions('');
    showPresetAdvice(null);
    toast('Custom preset deleted.');
  } catch (error) {
    toast(error.message, true);
  }
});

/** The backdrop Automatic gives this picture, so that the shown prompt is the one that is sent. */
async function screenFor(file, ending, last = null) {
  if (!file || (state.subject !== 'effect' && ending !== 'vanish')) return '';
  const known = state.screens.get(file);
  if (known?.last === last) return known.colour;
  const body = new FormData();
  body.set('picture', file, file.name);
  if (last) body.set('last', last, last.name);
  const response = await fetch('/api/backdrop', { method: 'POST', body });
  if (!response.ok) return '';
  const colour = (await readResponse(response)).background_hex;
  state.screens.set(file, { last, colour });
  return colour;
}

function schedulePromptPreview() {
  clearTimeout(state.promptTimer);
  const asked = state.promptAsked = (state.promptAsked || 0) + 1;  // a slow answer may come after a newer one
  const action = $('#actionPrompt').value.trim();
  if (!action) {
    $('#effectivePrompt').textContent = 'Enter an action to preview the exact prompt sent to the selected model.';
    return;
  }
  state.promptTimer = setTimeout(async () => {
    try {
      const ending = $('#endingBehavior').value;
      const response = await fetch('/api/prompt-preview', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action,
          ending_behavior: ending,
          subject: state.subject,
          subject_name: state.subjectName,
          background_hex: $('#generationForm select[name="background_hex"]').value || await screenFor(state.referenceFile, ending, $('#conditioningMode').value === 'first_last' ? state.lastFrameFile : null),
          enhance_prompt: $('#enhancePrompt').checked,
          conditioning_mode: $('#conditioningMode').value,
          video_frames: Number($('#videoFrames').value),
        }),
      });
      const data = await readResponse(response);
      if (response.ok && asked === state.promptAsked) $('#effectivePrompt').textContent = data.effective_prompt;
    } catch { /* Preview failure must not block generation. */ }
  }, 220);
}

function scheduleGuidedPromptPreview() {
  clearTimeout(state.guidedPromptTimer);
  const asked = state.guidedPromptAsked = (state.guidedPromptAsked || 0) + 1;
  const action = $('#guidedActionPrompt').value.trim();
  if (guidedUsesKimodo()) {
    $('#guidedEffectivePrompt').textContent = 'The prompt timeline is written from the generated motion when you generate; it is saved with the job.';
    return;
  }
  if (!action) {
    $('#guidedEffectivePrompt').textContent = 'Enter an action to preview the exact prompt sent to the selected model.';
    return;
  }
  state.guidedPromptTimer = setTimeout(async () => {
    try {
      const response = await fetch('/api/prompt-preview', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action,
          ending_behavior: $('#guidedSeamlessLoop').checked ? 'loop' : 'hold',
          subject: state.subject,
          subject_name: state.subjectName,
          background_hex: await screenFor(state.guidedReferenceFile, ''),
          enhance_prompt: $('#guidedEnhancePrompt').checked,
          conditioning_mode: 'reference',
          video_frames: 124,
          guided: true,
        }),
      });
      const data = await readResponse(response);
      if (response.ok && asked === state.guidedPromptAsked) $('#guidedEffectivePrompt').textContent = data.effective_prompt;
    } catch { /* Preview failure must not block generation. */ }
  }, 220);
}

$('#guidedActionPrompt').addEventListener('input', scheduleGuidedPromptPreview);
$('#guidedEnhancePrompt').addEventListener('change', scheduleGuidedPromptPreview);
$('#guidedSeamlessLoop').addEventListener('change', scheduleGuidedPromptPreview);

let pinnedHelpButton = null;
let shownHelpButton = null;
function positionHelp(button) {
  const popover = $('#helpPopover');
  shownHelpButton = button;
  popover.textContent = button.dataset.help;
  popover.classList.remove('hidden');
  const rect = button.getBoundingClientRect();
  const left = Math.min(window.innerWidth - popover.offsetWidth - 12, Math.max(12, rect.left));
  popover.style.left = `${left}px`;
  const below = rect.bottom + 8;
  const fits = below + popover.offsetHeight + 12 <= window.innerHeight;
  popover.style.top = `${fits ? below : Math.max(12, rect.top - popover.offsetHeight - 8)}px`;
}
function closeHelp() { pinnedHelpButton = null; $('#helpPopover').classList.add('hidden'); }
function hideHelp() { if (pinnedHelpButton) positionHelp(pinnedHelpButton); else closeHelp(); }
document.addEventListener('scroll', () => {  // the text moves with its button, and goes when the button does
  if ($('#helpPopover').classList.contains('hidden')) return;
  const rect = shownHelpButton.getBoundingClientRect();
  if (document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2) === shownHelpButton) positionHelp(shownHelpButton);
  else closeHelp();
}, true);
$$('.info-button').forEach((button) => {
  button.addEventListener('mouseenter', () => positionHelp(button));
  button.addEventListener('mouseleave', hideHelp);
  button.addEventListener('focus', () => positionHelp(button));
  button.addEventListener('blur', hideHelp);
  button.addEventListener('click', (event) => {
    event.stopPropagation();
    pinnedHelpButton = pinnedHelpButton === button ? null : button;
    if (pinnedHelpButton) positionHelp(button); else closeHelp();
  });
});
document.addEventListener('click', closeHelp);
document.addEventListener('keydown', (event) => { if (event.key === 'Escape') closeHelp(); });

function normalizeJobFrames(data) {
  if (data.frames?.length) {
    const sources = new Map(data.frames.map((frame) => [frame.source_id || frame.frame_id, frame]));
    if (data.curation?.length) {
      return data.curation
        .map((item) => ({ ...item, source_id: item.source_id || item.frame_id, item_id: item.item_id || item.frame_id }))
        .filter((item) => sources.has(item.source_id))
        .map((item) => ({ ...sources.get(item.source_id), ...item, enabled: item.enabled, image: null }));
    }
    return data.frames.map((frame) => ({ ...frame, source_id: frame.source_id || frame.frame_id, item_id: frame.source_id || frame.frame_id, enabled: true, image: null }));
  }
  return (data.export?.frame_urls || []).map((url, index) => {
    const id = `frame_${String(index).padStart(3, '0')}`;
    return { frame_id: id, source_id: id, item_id: id, original_index: index, kind: 'original', url, enabled: true, image: null };
  });
}

// Browsers keep localStorage apart for each port, and SpriteTake Studio's port can differ between starts.
// A cookie is shared by all of them, so the last job reopens whichever port it was made on.
const lastJob = {
  get: () => document.cookie.match(/(?:^|; )spriteStudioLastJob=([a-f0-9]+)/)?.[1] || localStorage.getItem('spriteStudioLastJob'),
  set: (id) => { document.cookie = `spriteStudioLastJob=${id}; path=/; max-age=31536000; SameSite=Strict`; },
  clear: () => { document.cookie = 'spriteStudioLastJob=; path=/; max-age=0'; localStorage.removeItem('spriteStudioLastJob'); },
};

function acceptJob(data, options = {}) {
  state.jobId = data.job_id;
  state.endpointIds = [];
  state.undoStack = [];
  state.redoStack = [];
  state.curationSavePending = null;
  clearTimeout(state.curationTimer);
  lastJob.set(data.job_id);
  state.frames = normalizeJobFrames(data);
  const firstFrameId = state.frames[0]?.item_id || null;
  state.selectedIds = new Set(firstFrameId ? [firstFrameId] : []);
  state.selectionAnchor = firstFrameId;
  state.focusedFrameId = firstFrameId;
  state.playbackFrameId = state.frames.find((frame) => frame.enabled)?.item_id || null;
  state.previewPlaying = true;
  updateHistoryToolbar();
  $('#exportColumns').value = data.export.columns;
  $('#exportFps').value = data.export.fps;
  $('#previewFps').value = data.export.fps;
  $('#exportCellSize').value = data.export.cell_size;
  $('#exportDownscale').value = data.export.downscale_mode || data.manifest?.downscale_mode || 'nearest';
  $('#resolvedSeed').textContent = data.generation?.resolved_seed || '';
  $('#seedResult').classList.toggle('hidden', !data.generation?.resolved_seed);
  const generation = data.generation || {};
  const hasQualityData = Boolean(generation.quality_profile || generation.prepared_reference_url);
  $('#qualityDiagnostics').classList.toggle('hidden', !hasQualityData);
  if (hasQualityData) {
    const render = generation.render_width && generation.render_height ? `${generation.render_width}×${generation.render_height}` : `${generation.quality_profile || '?'} profile`;
    const master = generation.master_width && generation.master_height ? `${generation.master_width}×${generation.master_height}` : 'legacy';
    const modelName = generation.video_model_label || 'MiniMax H3';  // stored LTX 2.3 jobs carry their own label
    $('#qualitySummary').textContent = `${modelName} ${render} · masters ${master} · export ${data.export.cell_size}×${data.export.cell_size}`;
    const prep = generation.first_frame_prep === 'qwen' ? `Qwen-prepared ${generation.prepared_orientation || ''}` : 'Normalized supplied reference';
    const anchor = generation.anchor_mode === 'first_last'
      ? 'first/last anchored'
      : (generation.anchor_mode === 'guided_first_frame'
        ? 'SDPose + first-frame identity'
        : (generation.anchor_mode === 'identity_reference' || generation.anchor_mode === 'identity_and_motion_reference' ? 'identity reference' : 'first-frame anchored'));
    const control = generation.generation_mode === 'guided'
      ? (generation.control_type === 'generative_motion_reference' ? ' · semantic motion reference' : ` · pose strength ${generation.control_strength}`)
      : '';
    const seed = generation.resolved_seed ? ` · seed ${generation.resolved_seed}` : '';
    $('#qualityDetails').textContent = `${prep} · ${anchor}${control} · ${data.export.downscale_mode || 'nearest'} export${seed}`;
    const preview = $('#preparedReferencePreview');
    preview.classList.toggle('hidden', !generation.prepared_reference_url);
    if (generation.prepared_reference_url) preview.src = cacheBust(generation.prepared_reference_url);
    const drivingPreview = $('#drivingGuidePreview');
    drivingPreview.classList.toggle('hidden', !generation.driving_video_url);
    if (generation.driving_video_url) drivingPreview.src = cacheBust(generation.driving_video_url);
    else drivingPreview.removeAttribute('src');
  }
  renderTimeline();
  applyExport(data.export);
  refreshPreview();
  const { frame_order: order, source_order: sources } = data.manifest || {};
  state.exportedFrames = sources?.length && order?.length === sources.length
    ? order.map((item, index) => `${item}:${sources[index]}`).join('|')
    : shownFrames();  // exports from before the order was recorded
  state.exportedSettings = exportSettings();
  syncExportDirty();
  $('#resultPanel').classList.remove('hidden');
  $('#exportPanel').classList.remove('hidden');
  $('#jobContext').textContent = `Job ${data.job_id.slice(0, 8)}`;
  $('#jobContext').title = data.job_id;
  setJobStagesEnabled(true);
  activateStage(options.stage || 'curation');
}

async function restoreLastJob() {
  const jobId = lastJob.get();
  if (!jobId) return;
  try {
    const response = await fetch(`/api/jobs/${jobId}`, { cache: 'no-store' });
    if (response.status === 404) {
      lastJob.clear();
      return;
    }
    const data = await readResponse(response);
    if (!response.ok) throw new Error(data.detail || 'Could not restore the previous job.');
    const remembered = localStorage.getItem('spriteStudioActiveStage');
    acceptJob(data, { stage: remembered === 'export' || remembered === 'curation' ? remembered : 'curation' });
  } catch (error) {
    toast(error.message, true);
  }
}

/** A newer version on GitHub. Hide keeps this version's message away; the next version shows its own. */
const HIDDEN_UPDATE = 'spriteStudioHiddenUpdate';

async function loadUpdate() {
  let update;
  try {
    const response = await fetch('/api/update', { cache: 'no-store' });
    if (!response.ok) return;
    update = await response.json();
  } catch { return; }
  if (!update.newer || localStorage.getItem(HIDDEN_UPDATE) === update.latest) return;
  $('#updateNote strong').textContent = `Version ${update.latest} is available. You have ${update.version}.`;
  $('#updateNote a').href = update.url;
  $('#hideUpdate').onclick = () => { localStorage.setItem(HIDDEN_UPDATE, update.latest); $('#updateNote').classList.add('hidden'); };
  $('#updateNote').classList.remove('hidden');
}

/** Finished videos whose frames were never made: a later step failed, or the app closed. They need no new render. */
let unfinishedRenders = [];
let shownUnfinished = null;  // the one in the window; Make and Delete act on this one
let finishingUnfinished = null;  // the one whose frames are being made now; the server does not list it

async function loadUnfinished() {
  try {
    const response = await fetch('/api/unfinished', { cache: 'no-store' });
    if (!response.ok) return;
    unfinishedRenders = (await response.json()).renders;
  } catch { return; }  // the next look finds them
  noteUnfinished();
  if ($('#unfinishedDialog').open) listUnfinished();
}

function noteUnfinished() {
  const count = unfinishedRenders.length;
  $('#unfinishedButton').classList.toggle('hidden', !count && !finishingUnfinished);
  $('#unfinishedButton strong').textContent = finishingUnfinished ? 'Making the frames of a finished video…'
    : count === 1 ? '1 finished video has no frames yet' : `${count} finished videos have no frames yet`;
  $('#unfinishedButton span').textContent = finishingUnfinished ? 'Show which one' : 'Finish it without rendering again';
}

function listUnfinished() {
  const listed = unfinishedRenders.some((item) => item.job_id === shownUnfinished.job_id);
  const items = listed ? unfinishedRenders : [shownUnfinished, ...unfinishedRenders];
  $('#unfinishedRender').replaceChildren(...items.map((item) => new Option(`${item.title} · ${new Date(item.made_at * 1000).toLocaleString()}`, item.job_id)));
  $('#unfinishedRender').value = shownUnfinished.job_id;
  $('#unfinishedPick').classList.toggle('hidden', items.length < 2);
}

function showUnfinished(render) {
  shownUnfinished = render;
  listUnfinished();
  const busy = render === finishingUnfinished;
  $('#unfinishedTitle').textContent = render.title;
  $('#unfinishedReason').textContent = busy ? 'The frames are being made now.'
    : render.error ? `What went wrong: ${render.error}` : 'The frames were not made yet. SpriteTake Studio was probably closed too early.';
  $('#unfinishedVideo').src = render.video_url;
  const needsModel = !['none', 'chroma'].includes(render.background_mode);
  $('#unfinishedBackground').value = render.error && needsModel && !busy ? 'chroma' : render.background_mode;
  $('#unfinishedFrames').value = render.frame_count;
  if (!$('#unfinishedDialog').open) $('#unfinishedDialog').showModal();
}

/** Says what went wrong with a render. When its video was kept, that is offered straight away, unless quiet. */
async function reportFailedRender(error, quiet) {
  if (error.unfinishedJobId) await loadUnfinished();
  const render = unfinishedRenders.find((item) => item.job_id === error.unfinishedJobId);
  if (render && !quiet) showUnfinished({ ...render, error: error.reason });  // a full disk keeps it out of the record
  else toast(error.message, true);
}

function failedRender(data, fallback) {
  return Object.assign(new Error(typeof data.detail === 'string' ? data.detail : fallback), { unfinishedJobId: data.unfinished_job_id, reason: data.reason });
}

function lockUnfinished(locked) {
  $$('#unfinishedForm :is(button, select, input):not(#closeUnfinished)').forEach((control) => { control.disabled = locked; });
  $('#finishUnfinished').textContent = locked ? 'Making the frames…' : 'Make the frames';
}

function closeUnfinishedVideo() {  // Windows cannot delete a video that is still open
  $('#unfinishedVideo').removeAttribute('src');
  $('#unfinishedVideo').load();
}

const unfinishedShown = (jobId) => $('#unfinishedDialog').open && shownUnfinished.job_id === jobId;

/** The video in the window is gone: show the next one, or close. */
async function leaveUnfinished(jobId) {
  await loadUnfinished();
  if (!unfinishedShown(jobId)) return;
  const next = unfinishedRenders.find((item) => item.job_id !== jobId);
  if (next) showUnfinished(next);
  else $('#unfinishedDialog').close();
}

const GONE = 'This video is not waiting any more. It was finished or deleted somewhere else.';

$('#unfinishedButton').addEventListener('click', async () => {
  await loadUnfinished();  // it may have been finished in another window
  const render = finishingUnfinished || unfinishedRenders[0];
  if (render) showUnfinished(render);
});
$('#unfinishedRender').addEventListener('change', (event) => showUnfinished(unfinishedRenders.find((item) => item.job_id === event.target.value) || shownUnfinished));
$('#closeUnfinished').addEventListener('click', () => $('#unfinishedDialog').close());
$('#unfinishedDialog').addEventListener('close', closeUnfinishedVideo);

$('#unfinishedForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  const jobId = shownUnfinished.job_id;
  const changes = { background_mode: $('#unfinishedBackground').value, frame_count: Number($('#unfinishedFrames').value) };
  finishingUnfinished = { ...shownUnfinished, ...changes };
  $('#unfinishedReason').textContent = 'The frames are being made now.';
  noteUnfinished();
  lockUnfinished(true);
  startActivityPolling();
  try {
    const response = await fetch(`/api/unfinished/${jobId}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(changes) });
    const data = await readResponse(response);
    if (response.status === 404) {
      await leaveUnfinished(jobId);
      return toast(GONE, true);
    }
    if (!response.ok) throw failedRender(data, 'The frames could not be made.');
    $('#unfinishedDialog').close();
    acceptJob(data);
    toast(`Made ${data.export.frame_count} frames from the finished video.`);
  } catch (error) {
    if (unfinishedShown(jobId)) $('#unfinishedReason').textContent = `That did not work: ${error.reason || error.message}`;
    else toast(error.message, true);
  } finally {
    finishingUnfinished = null;
    lockUnfinished(false);
    stopActivityPolling();
    loadUnfinished();
  }
});

$('#deleteUnfinished').addEventListener('click', async () => {
  const { job_id: jobId, title } = shownUnfinished;
  if (!window.confirm(`Delete the video “${title}” for good? Making it again means rendering again.`)) return;
  lockUnfinished(true);
  closeUnfinishedVideo();
  try {
    const response = await fetch(`/api/unfinished/${jobId}`, { method: 'DELETE' });
    const data = await readResponse(response);
    if (!response.ok && response.status !== 404) throw new Error(data.detail || 'The video could not be deleted.');
    await leaveUnfinished(jobId);
    toast(response.ok ? 'Video deleted.' : GONE, !response.ok);
  } catch (error) {
    if (!unfinishedShown(jobId)) return toast(error.message, true);
    $('#unfinishedReason').textContent = error.message;
    $('#unfinishedVideo').src = shownUnfinished.video_url;
  } finally {
    lockUnfinished(false);
  }
});

$('#copySeed').addEventListener('click', () => copyText($('#resolvedSeed').textContent, 'Seed copied.'));
$('#reuseSeed').addEventListener('click', () => { $('#seedInput').value = $('#resolvedSeed').textContent; toast('Resolved seed loaded into the form.'); });
$('#candidateCount').value = localStorage.getItem('spriteStudioPromptCandidateCount') || '1';
$('#guidedCandidateCount').value = localStorage.getItem('spriteStudioGuidedCandidateCount') || '1';
$('#candidateCount').addEventListener('change', (event) => localStorage.setItem('spriteStudioPromptCandidateCount', event.target.value));
$('#guidedCandidateCount').addEventListener('change', (event) => localStorage.setItem('spriteStudioGuidedCandidateCount', event.target.value));
$('#reviewPromptCandidatesButton').addEventListener('click', () => showGenerationCandidates('prompt'));
$('#reviewGuidedCandidatesButton').addEventListener('click', () => showGenerationCandidates('guided'));
$('#closeGenerationCandidatesButton').addEventListener('click', () => $('#generationCandidatesDialog').close());
$('#useGenerationCandidateButton').addEventListener('click', () => {
  const candidate = state.generationCandidates[state.activeCandidateWorkflow]
    .find((item) => item.job_id === state.selectedGenerationCandidateId);
  if (!candidate) return;
  $('#generationCandidatesDialog').close();
  acceptJob(candidate);
  toast(`Candidate selected · seed ${candidate.generation?.resolved_seed || 'unknown'}.`);
});

$('#generationForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!state.referenceFile) return toast('Choose a starting image.', true);
  const pair = $('#conditioningMode').value === 'first_last';
  if (pair && !state.lastFrameFile) return toast('Choose an ending image for first + last conditioning.', true);
  const button = $('#generateButton');
  button.disabled = true;
  const form = event.currentTarget;  // gone from the event once the first render is awaited
  const candidateCount = Math.max(1, Math.min(3, Number($('#candidateCount').value) || 1));
  const requestedSeed = String($('#seedInput').value || '-1');
  const candidates = [];
  storeGenerationCandidates('prompt', []);
  startActivityPolling();
  try {
    for (let index = 0; index < candidateCount; index += 1) {
      button.textContent = candidateCount === 1
        ? 'Generating locally · this can take several minutes…'
        : `Generating candidate ${index + 1} of ${candidateCount}…`;
      const body = gameFormData(form);
      body.delete('last_frame');
      if (pair) {
        body.set('last_frame', state.lastFrameFile, state.lastFrameFile.name);
        body.set('ending_behavior', 'hold');
        body.set('first_frame_prep', 'normalize');
      }
      body.set('reference', state.referenceFile, state.referenceFile.name);
      body.set('seed', seedForCandidate(requestedSeed, index));
      body.set('position_lock', $('#positionLock').checked ? 'true' : 'false');
      body.set('enhance_prompt', $('#enhancePrompt').checked ? 'true' : 'false');
      if (body.get('workflow')) body.delete('background_hex');  // plain renders only
      const response = await fetch('/api/generate', { method: 'POST', body });
      const data = await readResponse(response);
      if (!response.ok) throw failedRender(data, `Candidate ${index + 1} failed.`);
      candidates.push(data);
    }
    storeGenerationCandidates('prompt', candidates);
    if (candidates.length === 1) {
      acceptJob(candidates[0]);
      const skipped = candidates[0].source?.rejected_indices?.length || 0;
      toast(skipped ? `Generated ${candidates[0].export.frame_count} stable frames; skipped ${skipped} near-black collapse frames.` : `Generated and extracted ${candidates[0].export.frame_count} stable frames.`);
    } else {
      showGenerationCandidates('prompt', candidates);
      toast(`${candidates.length} complete animation candidates are ready to compare.`);
    }
  } catch (error) {
    if (candidates.length) {
      storeGenerationCandidates('prompt', candidates);
      showGenerationCandidates('prompt', candidates);
    }
    await reportFailedRender(error, candidates.length > 0);
  } finally {
    button.disabled = false;
    button.textContent = 'Generate animation';
    stopActivityPolling();
  }
});

$('#guidedForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!state.guidedAvailable) return toast(state.guidedMessage || 'Guided Animation dependencies are missing.', true);
  if (!state.guidedReferenceFile) return toast('Choose a starting image.', true);
  const kimodo = guidedUsesKimodo();
  if (!kimodo && !state.guidedVideoFile) return toast('Choose a driving animation.', true);
  if (kimodo && !$('#guidedMotionPrompt').value.trim()) return toast('Describe the motion for Kimodo.', true);
  if (!kimodo && usesH3() && state.guidedVideoDuration > 15.08) return toast('MiniMax H3 driving clips must be 15.08 seconds or shorter.', true);
  const button = $('#guidedGenerateButton');
  button.disabled = true;
  const form = event.currentTarget;
  const candidateCount = Math.max(1, Math.min(3, Number($('#guidedCandidateCount').value) || 1));
  const requestedSeed = String($('#guidedSeedInput').value || '-1');
  const candidates = [];
  storeGenerationCandidates('guided', []);
  startActivityPolling();
  try {
    for (let index = 0; index < candidateCount; index += 1) {
      button.textContent = candidateCount === 1
        ? 'Generating locally · this can take several minutes…'
        : `Generating guided candidate ${index + 1} of ${candidateCount}…`;
      const body = gameFormData(form);
      body.set('reference', state.guidedReferenceFile, state.guidedReferenceFile.name);
      if (kimodo) {
        body.delete('driving_video');
        if (body.get('action').trim() === state.guidedBaseline) body.set('action', '');
        const base = Number(requestedSeed) > 0 ? Number(requestedSeed) : 1;
        body.set('motion_seed', String(base + index));  // each candidate gets its own motion
      } else {
        body.set('driving_video', state.guidedVideoFile, state.guidedVideoFile.name);
      }
      body.set('seed', seedForCandidate(requestedSeed, index));
      body.set('position_lock', $('#guidedPositionLock').checked ? 'true' : 'false');
      body.set('enhance_prompt', $('#guidedEnhancePrompt').checked ? 'true' : 'false');
      body.set('seamless_loop', $('#guidedSeamlessLoop').checked ? 'true' : 'false');
      body.set('video_frames', '124');  // an uploaded clip sets its own length; a Kimodo motion is 124 frames
      const response = await fetch('/api/generate-guided', { method: 'POST', body });
      const data = await readResponse(response);
      if (!response.ok) throw failedRender(data, `Guided candidate ${index + 1} failed.`);
      candidates.push(data);
    }
    storeGenerationCandidates('guided', candidates);
    if (candidates.length === 1) {
      acceptJob(candidates[0]);
      const skipped = candidates[0].source?.rejected_indices?.length || 0;
      toast(skipped
        ? `Generated ${candidates[0].export.frame_count} guided frames; skipped ${skipped} near-black collapse frames.`
        : `Generated and extracted ${candidates[0].export.frame_count} guided frames.`);
    } else {
      showGenerationCandidates('guided', candidates);
      toast(`${candidates.length} complete guided candidates are ready to compare.`);
    }
  } catch (error) {
    if (candidates.length) {
      storeGenerationCandidates('guided', candidates);
      showGenerationCandidates('guided', candidates);
    }
    await reportFailedRender(error, candidates.length > 0);
  } finally {
    button.disabled = false;
    button.textContent = guidedButtonLabel();
    stopActivityPolling();
    loadStatus();
  }
});

$('#cancelButton').addEventListener('click', async () => {
  const button = $('#cancelButton');
  button.disabled = true;
  try {
    const response = await fetch('/api/cancel', { method: 'POST' });
    const data = await readResponse(response);
    toast(data.message, !data.cancelled);
    pollActivity();
  } catch (error) { toast(`Cancellation failed: ${error.message}`, true); }
});

$('#processForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  if ($('.mode-card.active')?.dataset.mode !== 'import') return;
  const file = $('#videoInput').files[0];
  if (!file) return toast('Choose a video first.', true);
  const button = $('#processButton');
  button.disabled = true;
  button.textContent = 'Processing locally…';
  try {
    const response = await fetch('/api/process', { method: 'POST', body: gameFormData(event.currentTarget) });
    const data = await readResponse(response);
    if (!response.ok) throw new Error(data.detail || 'Processing failed.');
    acceptJob(data);
    const skipped = data.source?.rejected_indices?.length || 0;
    toast(skipped ? `Extracted ${data.export.frame_count} stable frames; skipped ${skipped} near-black source frames.` : `Extracted ${data.export.frame_count} stable frames.`);
  } catch (error) { toast(error.message, true); }
  finally { button.disabled = false; button.textContent = 'Extract and stabilise frames'; }
});

function curationPayload() {
  return state.frames.map((frame) => ({ item_id: frame.item_id, source_id: frame.source_id, enabled: frame.enabled }));
}

async function drainCurationSaves() {
  if (state.curationSavePromise || !state.jobId) return state.curationSavePromise;
  state.curationSavePromise = (async () => {
    while (state.curationSavePending) {
      const pending = state.curationSavePending;
      state.curationSavePending = null;
      try {
        const response = await fetch(`/api/jobs/${pending.jobId}/curation`, {
          method: 'PUT', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ frames: pending.frames }),
        });
        const data = await readResponse(response);
        if (!response.ok) throw new Error(data.detail || 'Could not save frame choices.');
      } catch (error) {
        toast(error.message, true);
        break;
      }
    }
  })().finally(() => { state.curationSavePromise = null; });
  return state.curationSavePromise;
}

function scheduleCurationSave() {
  clearTimeout(state.curationTimer);
  state.curationSavePending = { jobId: state.jobId, frames: curationPayload() };
  state.curationTimer = setTimeout(drainCurationSaves, 300);
}

async function flushCurationSaves() {
  clearTimeout(state.curationTimer);
  do {
    await drainCurationSaves();
  } while (state.curationSavePending && !state.curationSavePromise);
}

function cloneTimelineFrame(frame) {
  return { ...frame, image: null };
}

function timelineSnapshot() {
  return {
    frames: state.frames.map(cloneTimelineFrame),
    selectedIds: [...state.selectedIds],
    selectionAnchor: state.selectionAnchor,
    focusedFrameId: state.focusedFrameId,
    endpointIds: [...state.endpointIds],
  };
}

function updateHistoryToolbar() {
  const undo = $('#undoTimelineButton');
  const redo = $('#redoTimelineButton');
  if (!undo || !redo) return;
  undo.disabled = state.undoStack.length === 0;
  redo.disabled = state.redoStack.length === 0;
  undo.title = state.undoStack.length ? `Undo ${state.undoStack.at(-1).label} (Ctrl+Z)` : 'Nothing to undo';
  redo.title = state.redoStack.length ? `Redo ${state.redoStack.at(-1).label} (Ctrl+Y)` : 'Nothing to redo';
}

function pushTimelineHistory(label, snapshot) {
  state.undoStack.push({ label, snapshot });
  if (state.undoStack.length > TIMELINE_HISTORY_LIMIT) state.undoStack.shift();
  state.redoStack = [];
  updateHistoryToolbar();
}

function restoreTimelineSnapshot(snapshot) {
  state.frames = snapshot.frames.map(cloneTimelineFrame);
  state.selectedIds = new Set(snapshot.selectedIds);
  state.selectionAnchor = snapshot.selectionAnchor;
  state.focusedFrameId = snapshot.focusedFrameId;
  state.endpointIds = [...snapshot.endpointIds];
}

function commitTimelineMutation(label, mutate) {
  const before = timelineSnapshot();
  if (mutate() === false) return false;
  pushTimelineHistory(label, before);
  markCurationChanged();
  return true;
}

function undoTimelineEdit() {
  const entry = state.undoStack.pop();
  if (!entry) return;
  state.redoStack.push({ label: entry.label, snapshot: timelineSnapshot() });
  restoreTimelineSnapshot(entry.snapshot);
  markCurationChanged();
  updateHistoryToolbar();
}

function redoTimelineEdit() {
  const entry = state.redoStack.pop();
  if (!entry) return;
  state.undoStack.push({ label: entry.label, snapshot: timelineSnapshot() });
  restoreTimelineSnapshot(entry.snapshot);
  markCurationChanged();
  updateHistoryToolbar();
}

/** The export settings as they stand, to compare with those of the last export. */
const exportSettings = () => ['#exportColumns', '#exportFps', '#exportCellSize', '#exportDownscale'].map((id) => $(id).value).join('|');

/** The frames an export would contain now, in order. */
const shownFrames = (frames = state.frames) => frames.filter((frame) => frame.enabled).map((frame) => `${frame.item_id}:${frame.source_id}`).join('|');

function syncExportDirty() {
  $('#exportDirty').classList.toggle('hidden', shownFrames() === state.exportedFrames && exportSettings() === state.exportedSettings);
}

function markCurationChanged({ persist = true } = {}) {
  syncExportDirty();
  renderTimeline();
  refreshPreview();
  if (persist) scheduleCurationSave();
}

function updateInbetweenSelection() {
  state.endpointIds = state.endpointIds.map((id) => (state.frames.some((frame) => frame.item_id === id) ? id : ''));
  const keys = state.endpointIds.filter(Boolean);
  const button = $('#generateInbetweenButton');
  if (keys.length !== 2) {
    $('#inbetweenSelection').textContent = keys.length === 1 ? 'Assign the neighbouring frame to the remaining key.' : 'Assign Key A and Key B to two adjacent frames.';
    button.disabled = true;
    return;
  }
  const positions = keys.map((id) => state.frames.findIndex((frame) => frame.item_id === id)).sort((a, b) => a - b);
  const adjacent = positions[0] >= 0 && positions[1] - positions[0] === 1;
  $('#inbetweenSelection').textContent = adjacent
    ? `Frames ${positions[0] + 1} → ${positions[1] + 1} selected. The new frames are inserted between them.`
    : `Frames ${positions[0] + 1} and ${positions[1] + 1} are not neighbours. Choose two adjacent frames.`;
  button.disabled = !adjacent;
}

function selectedFrameIds() {
  return state.frames.filter((frame) => state.selectedIds.has(frame.item_id)).map((frame) => frame.item_id);
}

function updateSelectionToolbar() {
  const ids = selectedFrameIds();
  const count = ids.length;
  $('#timelineSelectionCount').textContent = count ? `${count} frame${count === 1 ? '' : 's'} selected` : 'No frames selected';
  ['#enableSelectedButton', '#disableSelectedButton', '#duplicateSelectedButton', '#moveSelectedLeftButton', '#moveSelectedRightButton'].forEach((selector) => { $(selector).disabled = count === 0; });
  const deleteButton = $('#deleteSelectedButton');
  const protectedSources = new Set(
    state.frames
      .filter((frame) => frame.kind !== 'generated')
      .map((frame) => frame.source_id)
      .filter((sourceId) => !state.frames.some((frame) => frame.source_id === sourceId && !state.selectedIds.has(frame.item_id))),
  );
  const canRemove = count > 0 && protectedSources.size === 0;
  deleteButton.disabled = !canRemove;
  deleteButton.title = count === 0
    ? 'Select generated frames or surplus duplicates to remove.'
    : (canRemove ? 'Remove selected sequence items' : 'An original master frame must remain in the timeline. Hide it instead.');
  $('#setKeyAButton').disabled = count !== 1;
  $('#setKeyBButton').disabled = count !== 1;
  updateHistoryToolbar();
}

function selectFrame(itemId, event = {}) {
  const index = state.frames.findIndex((frame) => frame.item_id === itemId);
  if (index < 0) return;
  if (event.shiftKey && state.selectionAnchor) {
    const anchor = state.frames.findIndex((frame) => frame.item_id === state.selectionAnchor);
    if (!event.ctrlKey && !event.metaKey) state.selectedIds.clear();
    const [start, end] = [anchor < 0 ? index : anchor, index].sort((a, b) => a - b);
    state.frames.slice(start, end + 1).forEach((frame) => state.selectedIds.add(frame.item_id));
  } else if (event.ctrlKey || event.metaKey) {
    if (state.selectedIds.has(itemId)) state.selectedIds.delete(itemId); else state.selectedIds.add(itemId);
    state.selectionAnchor = itemId;
  } else {
    state.selectedIds = new Set([itemId]);
    state.selectionAnchor = itemId;
  }
  if (state.selectedIds.has(itemId)) state.focusedFrameId = itemId;
  else if (!state.selectedIds.has(state.focusedFrameId)) state.focusedFrameId = [...state.selectedIds].at(-1) || null;
  renderTimeline();
}

function mutateSelectedEnabled(enabled) {
  if (!state.selectedIds.size) return;
  commitTimelineMutation(enabled ? 'show frames' : 'hide frames', () => {
    let changed = false;
    state.frames.forEach((frame) => {
      if (state.selectedIds.has(frame.item_id) && frame.enabled !== enabled) { frame.enabled = enabled; changed = true; }
    });
    return changed;
  });
}

function setFrameVisibility(itemId, enabled) {
  const affected = state.selectedIds.has(itemId) ? new Set(selectedFrameIds()) : new Set([itemId]);
  commitTimelineMutation(enabled ? 'show frames' : 'hide frames', () => {
    let changed = false;
    state.frames.forEach((frame) => {
      if (affected.has(frame.item_id) && frame.enabled !== enabled) { frame.enabled = enabled; changed = true; }
    });
    return changed;
  });
}

function duplicateSelectedFrames() {
  const selected = new Set(selectedFrameIds());
  if (!selected.size) return;
  commitTimelineMutation('duplicate frames', () => {
    const next = [];
    const duplicateIds = [];
    state.frames.forEach((frame) => {
      next.push(frame);
      if (selected.has(frame.item_id)) {
        const itemId = `item_${crypto.randomUUID().replaceAll('-', '').slice(0, 16)}`;
        next.push({ ...frame, item_id: itemId, image: null });
        duplicateIds.push(itemId);
      }
    });
    state.frames = next;
    state.selectedIds = new Set(duplicateIds);
    state.selectionAnchor = duplicateIds.at(-1) || null;
    state.focusedFrameId = duplicateIds.at(-1) || null;
    toast(`${duplicateIds.length} frame${duplicateIds.length === 1 ? '' : 's'} duplicated.`);
    return duplicateIds.length > 0;
  });
}

function removeSelectedFrames() {
  const selected = new Set(selectedFrameIds());
  if (!selected.size || $('#deleteSelectedButton').disabled) return;
  const firstIndex = state.frames.findIndex((frame) => selected.has(frame.item_id));
  commitTimelineMutation('remove frames', () => {
    state.frames = state.frames.filter((frame) => !selected.has(frame.item_id));
    state.endpointIds = state.endpointIds.map((id) => (selected.has(id) ? '' : id));
    const replacement = state.frames[Math.min(firstIndex, state.frames.length - 1)] || null;
    state.selectedIds = new Set(replacement ? [replacement.item_id] : []);
    state.selectionAnchor = replacement?.item_id || null;
    state.focusedFrameId = replacement?.item_id || null;
    return true;
  });
}

function moveSelectedFrames(delta) {
  const selected = state.selectedIds;
  if (!selected.size) return;
  commitTimelineMutation('move frames', () => {
    let changed = false;
    if (delta < 0) {
      for (let index = 1; index < state.frames.length; index += 1) {
        if (selected.has(state.frames[index].item_id) && !selected.has(state.frames[index - 1].item_id)) {
          [state.frames[index - 1], state.frames[index]] = [state.frames[index], state.frames[index - 1]];
          changed = true;
        }
      }
    } else {
      for (let index = state.frames.length - 2; index >= 0; index -= 1) {
        if (selected.has(state.frames[index].item_id) && !selected.has(state.frames[index + 1].item_id)) {
          [state.frames[index], state.frames[index + 1]] = [state.frames[index + 1], state.frames[index]];
          changed = true;
        }
      }
    }
    return changed;
  });
}

function setSelectedEndpoint(slot) {
  const ids = selectedFrameIds();
  if (ids.length !== 1) return;
  const keys = [0, 1].map((index) => (state.endpointIds[index] === ids[0] ? '' : state.endpointIds[index] || ''));
  keys[slot] = ids[0];
  state.endpointIds = keys;
  renderTimeline();
}

function renderTimeline() {
  const timeline = $('#timeline');
  state.selectedIds = new Set([...state.selectedIds].filter((id) => state.frames.some((frame) => frame.item_id === id)));
  if (!state.selectedIds.has(state.focusedFrameId)) state.focusedFrameId = [...state.selectedIds].at(-1) || null;
  const eye = document.activeElement?.matches('.frame-visibility') ? document.activeElement.closest('.frame-card').dataset.itemId : null;
  timeline.innerHTML = '';
  state.frames.forEach((frame, position) => {
    const card = document.createElement('div');
    const endpointIndex = state.endpointIds.indexOf(frame.item_id);
    const selected = state.selectedIds.has(frame.item_id);
    const sourceLabel = frame.kind === 'generated' ? 'AI' : String((frame.original_index ?? position) + 1).padStart(2, '0');
    const playing = frame.item_id === state.playbackFrameId;
    // The source number is news only where frames were moved, copied or removed
    const note = [Number(sourceLabel) === position + 1 ? '' : sourceLabel, frame.enabled ? '' : 'hidden'].filter(Boolean).join(' · ');
    card.className = `frame-card ${frame.enabled ? '' : 'excluded'} ${selected ? 'selected' : ''} ${playing ? 'playing' : ''} ${endpointIndex >= 0 ? 'endpoint-selected' : ''}`;
    card.dataset.itemId = frame.item_id;
    card.dataset.endpoint = endpointIndex >= 0 ? String.fromCharCode(65 + endpointIndex) : '';
    card.draggable = true; card.setAttribute('role', 'option'); card.setAttribute('aria-selected', String(selected));
    card.innerHTML = `<div class="frame-thumb"><img src="${frame.url}" alt="Frame ${position + 1}"><input class="frame-visibility" type="checkbox" ${frame.enabled ? 'checked' : ''} aria-label="${frame.enabled ? 'Hide' : 'Show'} frame ${position + 1}" title="${frame.enabled ? 'Included in animation' : 'Hidden from animation'}"></div><span class="frame-caption"><b>${String(position + 1).padStart(2, '0')}</b><em title="${frame.kind === 'generated' ? 'Generated in-between' : `Source frame ${sourceLabel}`}">${note}</em></span>`;
    card.addEventListener('click', (event) => { selectFrame(frame.item_id, event); timeline.focus({ preventScroll: true }); });
    const visibility = card.querySelector('.frame-visibility');
    ['click', 'pointerdown', 'mousedown', 'dblclick'].forEach((type) => visibility.addEventListener(type, (event) => event.stopPropagation()));
    visibility.addEventListener('dragstart', (event) => { event.preventDefault(); event.stopPropagation(); });
    visibility.addEventListener('click', (event) => { if (event.detail) timeline.focus({ preventScroll: true }); });  // by mouse: the arrow keys go on with the frames
    visibility.addEventListener('change', () => setFrameVisibility(frame.item_id, visibility.checked));
    card.addEventListener('dragstart', (event) => {
      if (!state.selectedIds.has(frame.item_id)) { state.selectedIds = new Set([frame.item_id]); state.selectionAnchor = frame.item_id; }
      state.focusedFrameId = frame.item_id;
      state.dragId = frame.item_id; event.dataTransfer.effectAllowed = 'move'; card.classList.add('dragging-frame'); updateSelectionToolbar();
    });
    card.addEventListener('dragend', () => { state.dragId = null; card.classList.remove('dragging-frame'); $$('.drop-target').forEach((item) => item.classList.remove('drop-target')); });
    card.addEventListener('dragover', (event) => { event.preventDefault(); card.classList.add('drop-target'); });
    card.addEventListener('dragleave', () => card.classList.remove('drop-target'));
    card.addEventListener('drop', (event) => {
      event.preventDefault(); card.classList.remove('drop-target');
      const movingIds = state.selectedIds.has(state.dragId) ? new Set(selectedFrameIds()) : new Set([state.dragId]);
      if (movingIds.has(frame.item_id)) return;
      const moving = state.frames.filter((candidate) => movingIds.has(candidate.item_id));
      const remaining = state.frames.filter((candidate) => !movingIds.has(candidate.item_id));
      let target = remaining.findIndex((candidate) => candidate.item_id === frame.item_id);
      if (target < 0) target = remaining.length;
      const placeAfter = event.clientX > card.getBoundingClientRect().left + card.offsetWidth / 2;
      commitTimelineMutation('reorder frames', () => {
        remaining.splice(target + (placeAfter ? 1 : 0), 0, ...moving);
        state.frames = remaining;
        return true;
      });
    });
    timeline.appendChild(card);
  });
  if (eye) timeline.querySelector(`[data-item-id="${eye}"] .frame-visibility`)?.focus({ preventScroll: true });
  updateInbetweenSelection();
  updateSelectionToolbar();
  updateSelectedFramePreview();
}

function ensureFrameImage(frame) {
  if (!frame.image) {
    frame.image = new Image();
    frame.image.onload = () => {
      if (state.focusedFrameId) updateSelectedFramePreview();
      if (state.playbackFrameId === frame.item_id) updatePlaybackFrame();
    };
    frame.image.src = frame.url;
    return false;
  }
  return Boolean(frame.image.complete && frame.image.naturalWidth);
}

function drawFrameToCanvas(frame, canvas) {
  const context = canvas.getContext('2d');
  if (!ensureFrameImage(frame)) return false;
  canvas.width = frame.image.naturalWidth;
  canvas.height = frame.image.naturalHeight;
  context.imageSmoothingEnabled = false;
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(frame.image, 0, 0);
  return true;
}

function drawTintedOnionFrame(context, frame, width, height, colour, opacity) {
  if (!ensureFrameImage(frame)) return false;
  const layer = document.createElement('canvas');
  layer.width = width;
  layer.height = height;
  const layerContext = layer.getContext('2d');
  layerContext.imageSmoothingEnabled = false;
  layerContext.drawImage(frame.image, 0, 0, width, height);
  layerContext.globalCompositeOperation = 'source-atop';
  layerContext.fillStyle = colour;
  layerContext.fillRect(0, 0, width, height);
  context.save();
  context.globalAlpha = opacity;
  context.drawImage(layer, 0, 0);
  context.restore();
  return true;
}

function drawSelectedFrameWithOnions(frame, canvas) {
  if (!ensureFrameImage(frame)) return false;
  const width = frame.image.naturalWidth;
  const height = frame.image.naturalHeight;
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  context.imageSmoothingEnabled = false;
  context.clearRect(0, 0, width, height);
  const currentIndex = state.frames.findIndex((candidate) => candidate.item_id === frame.item_id);
  const settings = state.onionSkin;
  if (settings.enabled && currentIndex >= 0) {
    const colours = getComputedStyle(document.documentElement);
    const previousColour = colours.getPropertyValue('--onion-previous').trim(), nextColour = colours.getPropertyValue('--onion-next').trim();
    for (let distance = settings.range; distance >= 1; distance -= 1) {
      const distanceOpacity = settings.opacity * ((settings.range - distance + 1) / settings.range);
      if (settings.previous && currentIndex - distance >= 0) {
        drawTintedOnionFrame(context, state.frames[currentIndex - distance], width, height, previousColour, distanceOpacity);
      }
      if (settings.next && currentIndex + distance < state.frames.length) {
        drawTintedOnionFrame(context, state.frames[currentIndex + distance], width, height, nextColour, distanceOpacity);
      }
    }
  }
  context.globalAlpha = 1;
  context.globalCompositeOperation = 'source-over';
  context.drawImage(frame.image, 0, 0, width, height);
  return true;
}

function timelineFrameNumber(frame) {
  const index = state.frames.findIndex((candidate) => candidate.item_id === frame?.item_id);
  return index < 0 ? null : index + 1;
}

function updateSelectedFramePreview() {
  const frame = state.frames.find((candidate) => candidate.item_id === state.focusedFrameId && state.selectedIds.has(candidate.item_id));
  const canvas = $('#selectedFrameCanvas');
  const empty = $('#selectedFrameEmpty');
  const badge = $('#selectedFrameBadge');
  const pane = $('#selectedFramePane');
  if (!frame) {
    canvas.classList.add('hidden');
    empty.classList.remove('hidden');
    badge.classList.add('hidden');
    badge.textContent = '';
    $('#onionSkinBadge').classList.add('hidden');
    $('#selectedFrameMeta').textContent = 'Select a timeline frame';
    pane.setAttribute('aria-label', 'Selected frame: none');
    return;
  }
  const number = timelineFrameNumber(frame);
  const source = frame.kind === 'generated' ? 'AI-generated in-between' : `Source ${String((frame.original_index ?? number - 1) + 1).padStart(2, '0')}`;
  canvas.classList.remove('hidden');
  empty.classList.add('hidden');
  badge.classList.remove('hidden');
  badge.textContent = String(number).padStart(2, '0');
  badge.setAttribute('aria-label', `Selected frame ${number}`);
  pane.setAttribute('aria-label', `Selected frame ${number}, ${frame.enabled ? 'visible' : 'hidden'}`);
  $('#selectedFrameMeta').textContent = `${source} · ${frame.enabled ? 'Visible' : 'Hidden'}`;
  const currentIndex = state.frames.findIndex((candidate) => candidate.item_id === frame.item_id);
  const previousCount = state.onionSkin.enabled && state.onionSkin.previous ? Math.min(state.onionSkin.range, currentIndex) : 0;
  const nextCount = state.onionSkin.enabled && state.onionSkin.next ? Math.min(state.onionSkin.range, state.frames.length - currentIndex - 1) : 0;
  $('#onionSkinBadge').classList.toggle('hidden', !state.onionSkin.enabled || (!state.onionSkin.previous && !state.onionSkin.next));
  $('#onionSkinDescription').textContent = state.onionSkin.enabled
    ? `Frame ${number}: ${previousCount} previous and ${nextCount} next pose${previousCount + nextCount === 1 ? '' : 's'} overlaid. Hidden frames are included.`
    : 'Enable to compare the selected pose with neighbouring timeline frames. Hidden frames are included.';
  drawSelectedFrameWithOnions(frame, canvas);
}

function enabledTimelineFrames() {
  return state.frames.filter((frame) => frame.enabled);
}

function updatePlaybackIndicators() {
  $$('.frame-card').forEach((card) => card.classList.toggle('playing', card.dataset.itemId === state.playbackFrameId));
}

function updatePlaybackControls(enabled = enabledTimelineFrames()) {
  const index = enabled.findIndex((frame) => frame.item_id === state.playbackFrameId);
  const hasMultiple = enabled.length > 1;
  const play = $('#previewPlayButton');
  $('#previewFirstButton').disabled = !hasMultiple || index <= 0;
  $('#previewPreviousButton').disabled = !hasMultiple;
  $('#previewNextButton').disabled = !hasMultiple;
  play.disabled = !hasMultiple;
  play.textContent = state.previewPlaying && hasMultiple ? 'Pause' : 'Play';
  play.setAttribute('aria-label', state.previewPlaying && hasMultiple ? 'Pause animation' : 'Play animation');
  const scrubber = $('#previewScrubber');
  scrubber.disabled = !hasMultiple;
  scrubber.max = String(Math.max(0, enabled.length - 1));
  scrubber.value = String(Math.max(0, index));
  const number = index >= 0 ? timelineFrameNumber(enabled[index]) : null;
  scrubber.setAttribute('aria-valuetext', number ? `Frame ${number}` : 'No enabled frame');
}

function updatePlaybackFrame() {
  const frame = state.frames.find((candidate) => candidate.item_id === state.playbackFrameId && candidate.enabled);
  const badge = $('#playingFrameBadge');
  const pane = $('#loopPreviewPane');
  if (!frame) {
    badge.classList.add('hidden');
    badge.textContent = '';
    pane.setAttribute('aria-label', 'Animation preview: no enabled frames');
    updatePlaybackIndicators();
    return;
  }
  const number = timelineFrameNumber(frame);
  state.playbackTimelineIndex = Math.max(0, number - 1);
  drawFrameToCanvas(frame, $('#loopCanvas'));
  badge.classList.remove('hidden');
  badge.textContent = String(number).padStart(2, '0');
  badge.setAttribute('aria-label', `Playing frame ${number}`);
  pane.setAttribute('aria-label', `Animation preview, playing frame ${number}`);
  updatePlaybackIndicators();
}

function chooseNearestEnabledFrame(enabled) {
  if (!enabled.length) return null;
  const oldIndex = state.frames.findIndex((frame) => frame.item_id === state.playbackFrameId);
  const referenceIndex = oldIndex < 0 ? state.playbackTimelineIndex : oldIndex;
  return enabled.reduce((nearest, frame) => {
    const distance = Math.abs(state.frames.indexOf(frame) - referenceIndex);
    const nearestDistance = Math.abs(state.frames.indexOf(nearest) - referenceIndex);
    return distance < nearestDistance ? frame : nearest;
  }, enabled[0]);
}

function refreshPreview() {
  clearInterval(state.previewTimer);
  const enabled = enabledTimelineFrames();
  const empty = enabled.length === 0;
  $('#previewEmpty').classList.toggle('hidden', !empty);
  $('#loopCanvas').classList.toggle('hidden', empty);
  $('#rebuildButton').disabled = empty;
  if (empty) {
    state.playbackFrameId = null;
    state.previewIndex = 0;
    updatePlaybackFrame();
    updatePlaybackControls(enabled);
    return;
  }
  let index = enabled.findIndex((frame) => frame.item_id === state.playbackFrameId);
  if (index < 0) {
    const nearest = chooseNearestEnabledFrame(enabled);
    state.playbackFrameId = nearest.item_id;
    index = enabled.indexOf(nearest);
  }
  state.previewIndex = index;
  updatePlaybackFrame();
  updatePlaybackControls(enabled);
  if (!state.previewPlaying || enabled.length === 1) return;
  const fps = Math.max(0.1, Number($('#previewFps').value) || 12);
  state.previewTimer = setInterval(() => {
    const currentEnabled = enabledTimelineFrames();
    if (currentEnabled.length < 2) return refreshPreview();
    const current = currentEnabled.findIndex((frame) => frame.item_id === state.playbackFrameId);
    state.previewIndex = (Math.max(-1, current) + 1) % currentEnabled.length;
    state.playbackFrameId = currentEnabled[state.previewIndex].item_id;
    updatePlaybackFrame();
    updatePlaybackControls(currentEnabled);
  }, 1000 / fps);
}

function setPreviewPlaying(playing) {
  state.previewPlaying = Boolean(playing);
  refreshPreview();
}

function stepPreview(delta, first = false) {
  const enabled = enabledTimelineFrames();
  if (!enabled.length) return;
  state.previewPlaying = false;
  const current = Math.max(0, enabled.findIndex((frame) => frame.item_id === state.playbackFrameId));
  const next = first ? 0 : (current + delta + enabled.length) % enabled.length;
  state.playbackFrameId = enabled[next].item_id;
  refreshPreview();
}

function applyExport(data) {
  $('#sheetPreview').src = cacheBust(data.sprite_sheet_url);
  $('#sheetLink').href = data.sprite_sheet_url;
  $('#animationLink').href = data.animation_url;
  $('#manifestLink').href = data.manifest_url;
}

function saveOnionSkinPreferences() {
  localStorage.setItem('spriteStudioOnionSkin', JSON.stringify(state.onionSkin));
}

function syncOnionSkinControls(redraw = true) {
  state.onionSkin.range = Math.max(1, Math.min(3, Number(state.onionSkin.range) || 1));
  state.onionSkin.opacity = Math.max(0.05, Math.min(0.6, Number(state.onionSkin.opacity) || 0.25));
  $('#onionSkinEnabled').checked = Boolean(state.onionSkin.enabled);
  $('#onionSkinPrevious').checked = Boolean(state.onionSkin.previous);
  $('#onionSkinNext').checked = Boolean(state.onionSkin.next);
  $('#onionSkinRange').value = String(state.onionSkin.range);
  $('#onionSkinOpacity').value = String(Math.round(state.onionSkin.opacity * 100));
  const opacityText = `${Math.round(state.onionSkin.opacity * 100)}%`;
  $('#onionSkinOpacityValue').value = opacityText;
  $('#onionSkinOpacityValue').textContent = opacityText;
  $('#onionSkinOpacity').setAttribute('aria-valuetext', opacityText);
  [$('#onionSkinPrevious'), $('#onionSkinNext'), $('#onionSkinRange'), $('#onionSkinOpacity')]
    .forEach((control) => { control.disabled = !state.onionSkin.enabled; });
  saveOnionSkinPreferences();
  if (redraw) updateSelectedFramePreview();
}

$('#onionSkinEnabled').addEventListener('change', (event) => { state.onionSkin.enabled = event.target.checked; syncOnionSkinControls(); });
$('#onionSkinPrevious').addEventListener('change', (event) => { state.onionSkin.previous = event.target.checked; syncOnionSkinControls(); });
$('#onionSkinNext').addEventListener('change', (event) => { state.onionSkin.next = event.target.checked; syncOnionSkinControls(); });
$('#onionSkinRange').addEventListener('change', (event) => { state.onionSkin.range = Number(event.target.value); syncOnionSkinControls(); });
$('#onionSkinOpacity').addEventListener('input', (event) => { state.onionSkin.opacity = Number(event.target.value) / 100; syncOnionSkinControls(); });
syncOnionSkinControls(false);

$('#previewFps').addEventListener('input', () => { $('#exportFps').value = $('#previewFps').value; syncExportDirty(); refreshPreview(); });
$('#exportFps').addEventListener('input', () => { $('#previewFps').value = $('#exportFps').value; syncExportDirty(); refreshPreview(); });
$('#exportColumns').addEventListener('input', syncExportDirty);
$('#exportCellSize').addEventListener('input', syncExportDirty);
$('#exportDownscale').addEventListener('change', syncExportDirty);

$('#previewFirstButton').addEventListener('click', () => stepPreview(0, true));
$('#previewPreviousButton').addEventListener('click', () => stepPreview(-1));
$('#previewNextButton').addEventListener('click', () => stepPreview(1));
$('#previewPlayButton').addEventListener('click', () => setPreviewPlaying(!state.previewPlaying));
$('#previewScrubber').addEventListener('input', (event) => {
  const enabled = enabledTimelineFrames();
  const frame = enabled[Math.max(0, Math.min(enabled.length - 1, Number(event.currentTarget.value) || 0))];
  if (!frame) return;
  state.previewPlaying = false;
  state.playbackFrameId = frame.item_id;
  refreshPreview();
});

$('#clearEndpointsButton').addEventListener('click', () => {
  state.endpointIds = [];
  renderTimeline();
});

$('#enableSelectedButton').addEventListener('click', () => mutateSelectedEnabled(true));
$('#disableSelectedButton').addEventListener('click', () => mutateSelectedEnabled(false));
$('#undoTimelineButton').addEventListener('click', undoTimelineEdit);
$('#redoTimelineButton').addEventListener('click', redoTimelineEdit);
$('#duplicateSelectedButton').addEventListener('click', duplicateSelectedFrames);
$('#deleteSelectedButton').addEventListener('click', removeSelectedFrames);
$('#moveSelectedLeftButton').addEventListener('click', () => moveSelectedFrames(-1));
$('#moveSelectedRightButton').addEventListener('click', () => moveSelectedFrames(1));
$('#setKeyAButton').addEventListener('click', () => setSelectedEndpoint(0));
$('#setKeyBButton').addEventListener('click', () => setSelectedEndpoint(1));

$('#timeline').addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'a') {
    event.preventDefault(); state.frames.forEach((frame) => state.selectedIds.add(frame.item_id)); renderTimeline(); return;
  }
  if (event.altKey && (event.key === 'ArrowLeft' || event.key === 'ArrowRight')) {
    event.preventDefault(); moveSelectedFrames(event.key === 'ArrowLeft' ? -1 : 1); return;
  }
  if (event.key === 'Delete') { event.preventDefault(); removeSelectedFrames(); return; }
  if (event.key === ' ') {
    if (event.target.matches('.frame-visibility')) return;  // it switches its own frame
    event.preventDefault();
    const selected = state.frames.filter((frame) => state.selectedIds.has(frame.item_id));
    if (selected.length) mutateSelectedEnabled(!selected.every((frame) => frame.enabled));
    return;
  }
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
  event.preventDefault();
  const currentId = (event.shiftKey ? state.focusedFrameId : state.selectionAnchor) || selectedFrameIds().at(-1) || state.frames[0]?.item_id;
  const current = Math.max(0, state.frames.findIndex((frame) => frame.item_id === currentId));
  const next = Math.max(0, Math.min(state.frames.length - 1, current + (event.key === 'ArrowLeft' ? -1 : 1)));
  const frame = state.frames[next];
  if (!frame) return;
  selectFrame(frame.item_id, { shiftKey: event.shiftKey, ctrlKey: event.ctrlKey, metaKey: event.metaKey });
  $(`.frame-card[data-item-id="${frame.item_id}"]`)?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
});

document.addEventListener('keydown', (event) => {
  if (state.activeStage !== 'curation') return;
  const target = event.target;
  if (target instanceof HTMLElement && !target.matches('.frame-visibility') && (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))) return;
  const key = event.key.toLowerCase();
  if (key === 'o' && !event.ctrlKey && !event.metaKey && !event.altKey) {
    event.preventDefault();
    state.onionSkin.enabled = !state.onionSkin.enabled;
    syncOnionSkinControls();
    toast(`Onion skin ${state.onionSkin.enabled ? 'enabled' : 'disabled'}.`);
    return;
  }
  if (!(event.ctrlKey || event.metaKey)) return;
  if (key === 'z' && event.shiftKey) { event.preventDefault(); redoTimelineEdit(); }
  else if (key === 'z') { event.preventDefault(); undoTimelineEdit(); }
  else if (key === 'y') { event.preventDefault(); redoTimelineEdit(); }
});

$('#generateInbetweenButton').addEventListener('click', async () => {
  if (!state.jobId || state.endpointIds.filter(Boolean).length !== 2) return;
  const selected = state.endpointIds
    .map((id) => ({ id, index: state.frames.findIndex((frame) => frame.item_id === id) }))
    .sort((a, b) => a.index - b.index);
  if (selected[0].index < 0 || selected[1].index - selected[0].index !== 1) return toast('Choose two adjacent frames.', true);
  const button = $('#generateInbetweenButton');
  const before = timelineSnapshot();
  button.disabled = true;
  button.textContent = 'Rendering in-betweens locally…';
  startActivityPolling();
  try {
    await flushCurationSaves();
    const jobId = state.jobId;
    const response = await fetch(`/api/jobs/${jobId}/inbetween`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        first_item_id: selected[0].id,
        last_item_id: selected[1].id,
        prompt: $('#inbetweenPrompt').value,
        seed: String($('#inbetweenSeed').value || '-1'),
        frame_count: Math.max(1, Math.min(7, Number($('#inbetweenFrameCount').value) || 1)),
      }),
    });
    const data = await readResponse(response);
    if (!response.ok) throw new Error(data.detail || 'In-between generation failed.');
    if (state.jobId !== jobId) return toast('The in-betweens are ready in the animation you had open before.');
    const insertedIds = new Set((data.generated_sources || []).map((source) => source.source_id));
    state.frames = normalizeJobFrames(data);
    const inserted = state.frames.filter((frame) => insertedIds.has(frame.source_id)).map((frame) => frame.item_id);
    state.selectedIds = new Set(inserted);
    state.selectionAnchor = inserted.at(-1) || null;
    state.focusedFrameId = inserted.at(-1) || null;
    state.endpointIds = [];
    $('#inbetweenSeed').value = data.resolved_seed;
    pushTimelineHistory('insert in-betweens', before);
    markCurationChanged({ persist: false });
    toast(`${inserted.length} in-between frame${inserted.length === 1 ? '' : 's'} inserted. Undo is available.`);
  } catch (error) { toast(error.message, true); }
  finally {
    button.textContent = 'Generate in-betweens';
    updateInbetweenSelection();
    stopActivityPolling();
  }
});

$('#resetFramesButton').addEventListener('click', async () => {
  if (!state.jobId) return;
  clearTimeout(state.curationTimer);
  const before = timelineSnapshot();
  const button = $('#resetFramesButton');
  button.disabled = true;
  $('#rebuildButton').disabled = true;
  try {
    await flushCurationSaves();
    const jobId = state.jobId;
    const response = await fetch(`/api/jobs/${jobId}/curation/reset`, { method: 'POST' });
    const data = await readResponse(response);
    if (!response.ok) throw new Error(data.detail || 'Could not reset frames.');
    if (state.jobId !== jobId) return;
    state.frames = normalizeJobFrames(data);
    state.endpointIds = [];
    const firstId = state.frames[0]?.item_id || null;
    state.selectedIds = new Set(firstId ? [firstId] : []);
    state.selectionAnchor = firstId;
    state.focusedFrameId = firstId;
    pushTimelineHistory('reset frames', before);
    markCurationChanged({ persist: false });
    toast('Original frame order and visibility restored. Rebuild when ready.');
  } catch (error) { toast(error.message, true); }
  finally {
    button.disabled = false;
    $('#rebuildButton').disabled = !state.frames.some((frame) => frame.enabled);
  }
});

$('#rebuildButton').addEventListener('click', async () => {
  if (!state.jobId) return;
  if (!state.frames.some((frame) => frame.enabled)) return toast('Enable at least one frame.', true);
  clearTimeout(state.curationTimer);
  const button = $('#rebuildButton');
  button.disabled = true;
  $('#resetFramesButton').disabled = true;
  try {
    await flushCurationSaves();
    const jobId = state.jobId;
    const settings = exportSettings();
    const frames = curationPayload();
    const response = await fetch('/api/export', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        job_id: jobId,
        frames,
        columns: Number($('#exportColumns').value),
        fps: Number($('#exportFps').value),
        cell_size: Number($('#exportCellSize').value),
        downscale_mode: $('#exportDownscale').value,
      }),
    });
    const data = await readResponse(response);
    if (!response.ok) throw new Error(data.detail || 'Export failed.');
    if (state.jobId !== jobId) return toast('The exports of the animation you had open before are rebuilt.');
    if (JSON.stringify(curationPayload()) === JSON.stringify(frames)) {
      state.frames = normalizeJobFrames(data);
      renderTimeline(); refreshPreview();
    } else scheduleCurationSave();  // edited meanwhile: the edit counts, and the rebuild saved the timeline from before it
    applyExport(data.export);
    state.exportedFrames = shownFrames(frames);
    state.exportedSettings = settings;
    syncExportDirty();
    toast('Exports rebuilt without removing hidden source frames.');
  } catch (error) { toast(error.message, true); }
  finally {
    button.disabled = !state.frames.some((frame) => frame.enabled);
    $('#resetFramesButton').disabled = false;
  }
});

['#seedInput', '#guidedSeedInput', '#inbetweenSeed'].forEach((field) => Pickers.seed($(field)));
$$('input[name="frame_count"]').forEach((input) => Pickers.list(input, 'frames'));
[...$$('input[name="fps"]'), $('#previewFps'), $('#exportFps')].forEach((input) => Pickers.list(input, 'fps'));
[...$$('input[name="columns"]'), $('#exportColumns')].forEach((input) => Pickers.list(input, 'columns'));
[...$$('input[name="cell_size"]'), $('#exportCellSize')].forEach((input) => Pickers.list(input, 'cell'));
$$('input[name="threshold"], input[name="feather"]').forEach((input) => Pickers.slider(input));
$$('.subject-name').forEach((input) => Pickers.choices(input, () => [['', 'Not named'], ...SUBJECTS[state.subject].names.map((name) => [name.toLowerCase(), name])],
  { other: 'Something else…', text: (name) => name.charAt(0).toUpperCase() + name.slice(1) }));
Pickers.choices($('#inbetweenFrameCount'), [1, 2, 3, 4, 5, 6, 7], { other: null });
Pickers.choices($('#guidedCharacterHeight'), [[0.5, 'Small creature · 0.5 m'], [1, 'Small child · 1 m'], [1.3, 'Child · 1.3 m'],
  [1.7, 'Adult · 1.7 m'], [1.85, 'Tall adult · 1.85 m'], [2.5, 'Giant · 2.5 m']], { text: (n) => `${n} m` });
Pickers.colour($('#processForm input[name="background_hex"]'), [['', 'Find it automatically'], ['#808080', 'Neutral grey'], ['#00ff00', 'Bright green'],
  ['#00b140', 'Chroma green'], ['#0000ff', 'Blue'], ['#ff00ff', 'Magenta'], ['#ffffff', 'White'], ['#000000', 'Black']]);
Pickers.choices($('#customPresetGroup'), () => [...new Set(['My presets', ...state.presets.map((preset) => preset.group)])], { other: 'New group…' });
Pickers.choices($('#customPresetOrientation'), [['Match the intended in-game facing direction', 'The direction it faces in the game'],
  ['Start with a right-facing side-profile image', 'Side view, facing right'], ['Start with a left-facing side-profile image', 'Side view, facing left'],
  ['Start with a front-facing image', 'Facing the camera'], ['One clear picture, seen the way your game shows it', 'It has no direction'], ['Any full-body orientation', 'Any direction']], { other: 'Something else…' });

// A label belongs to the first control in it, which would be its info button: say which field is meant.
$$('.info-button').forEach((button, index) => {
  if (!button.hasAttribute('aria-label')) button.setAttribute('aria-label', `Help: ${button.previousSibling.textContent.trim()}`);
  const label = button.closest('label');
  if (!label) return;
  const field = [...label.querySelectorAll('select, textarea, input')].find((node) => !node.matches('.picker-away, .picker-hidden'));
  field.id ||= `field${index}`;
  label.htmlFor = field.id;
  if (!field.hasAttribute('aria-label')) field.setAttribute('aria-label', Pickers.nameOf(field));
});

installDockSplitters();
installVerticalResizers();
installViewerSplitter();
setConsoleOpen(false);
setJobStagesEnabled(false);
activateStage('setup', false);
try {
  const saved = JSON.parse(localStorage.getItem('spriteStudioSubject') || 'null');
  if (saved && SUBJECTS[saved.kind]) setSubject(saved.kind, String(saved.name || '').slice(0, 60), { preset: false });
} catch { /* A choice that cannot be read is made again. */ }
Promise.all([loadStatus(), loadPresets().catch((error) => toast(error.message, true)), pollActivity(), restoreLastJob()]);
loadUpdate();
window.addEventListener('focus', () => { pollActivity(); loadUnfinished(); });  // an agent may have been at work
