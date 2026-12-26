/* Calibrated editor uses the same HTTP contracts as MCP. */
(() => {
  const css = document.createElement('link'); css.rel = 'stylesheet'; css.href = '/static/game-ui.css?v=11'; document.head.append(css);
  const open = document.createElement('button'); open.type = 'button'; open.textContent = 'Game workflow'; open.className = 'secondary models-button'; document.querySelector('#modelsButton').before(open);
  const dialog = document.createElement('dialog'); dialog.className = 'game-dialog'; dialog.setAttribute('aria-label', 'Calibrated game animation');
  dialog.innerHTML = `<header class="game-header"><h2>Calibrated game animation</h2><button data-action="close">Close</button></header>
    <div id="gameStatus" class="game-status" role="status" aria-live="polite">Load a job or create a calibrated copy.</div>
    <div class="game-body"><aside class="game-sidebar">
      <label>Animation<input id="gameJob" /></label><button data-action="load">Reload</button><button data-action="convert">Create calibrated copy</button>
      <p class="game-help">Legacy jobs stay available. A calibrated copy uses retained native source frames.</p>
      <label>Character profile<select id="gameProfile"></select></label>
      <label><input id="gameGenerate" type="checkbox" /> Use these settings for new renders/imports</label>
      <label>Motion<select id="gameMotion"><option value="idle">Idle</option><option value="in_place_gait">In-place gait</option><option value="foot_pivot_turn">Foot-pivot turn</option><option value="jump">Jump</option><option value="travelling_interaction">Travelling interaction</option><option value="fall">Fall</option></select></label>
      <label>Camera<select id="gameCamera"><option value="fixed">Fixed</option><option value="tracking">Tracking translation</option></select></label>
      <div class="game-row"><label>Entry facing<input id="gameFacing" value="right" /></label><label>Exit facing<input id="gameEndFacing" /></label></div>
      <label>Playback<select id="gamePlayback"><option value="once">Once</option><option value="loop">Loop</option><option value="hold">Hold</option></select></label>
      <label>Motion application<select id="gamePolicy"><option value="preserve">Preserve source placement</option><option value="authored_root">Consumer applies authored root</option><option value="physics_controlled">Consumer uses physics root</option></select></label>
      <label>Timing<select id="gameTiming"><option value="preserve_source">Preserve source duration</option><option value="retime">Explicit retiming</option><option value="uniform">Uniform playback</option></select></label>
      <div class="game-row"><label>Rate<input id="gameFps" type="number" min="1" max="120" step="any" value="24" /></label><label>Duration (s)<input id="gameDuration" type="number" min="0.001" step="0.01" /></label></div>
      <div class="game-row"><label>Render-to-export scale<input id="gameScale" type="number" min="0.001" step="0.001" value="1" /></label><label>Corrective scale<input id="gameCorrection" type="number" min="0.001" step="0.001" value="1" /></label></div>
      <div class="game-row"><label>Target standing height (export px)<input id="gameTargetHeight" type="number" min="1" step="0.1" placeholder="From the profile" /></label><label>Reason for override<input id="gameTargetReason" type="text" placeholder="e.g. library authored at 634 px, 768 render" /></label></div>
      <div class="game-row"><label>Logical width<input id="gameWidth" type="number" min="1" /></label><label>Logical height<input id="gameHeight" type="number" min="1" /></label></div>
      <button data-action="save">Save workflow</button>
      <details><summary>Profile and hub library</summary><p class="game-help">Reference preparation needs a measured scale and translation. Saving creates a new immutable revision.</p><textarea id="gameProfileJson" rows="18" aria-label="Profile settings"></textarea><button data-action="profile">Save new revision</button><label>Hub name<input id="gameHubName" value="Stand" /></label><button data-action="hub">Store selected frame as hub</button></details>
    </aside><main class="game-main">
      <div class="game-row"><label>Frame<select id="gameFrame"></select></label><label>Landmark<select id="gameLandmark"><option value="root">Root</option><option value="head">Head</option><option value="left_foot">Left foot</option><option value="right_foot">Right foot</option><option value="left_hand">Left hand</option><option value="right_hand">Right hand</option><option value="ground">Ground</option><option value="ledge_corner">Ledge corner</option><option value="ledge_top">Ledge top</option><option value="landing_floor">Landing floor</option></select></label><label>View<select id="gameView"><option value="source">Source / render coordinates</option><option value="logical">Exported local sprite</option><option value="world">Reconstructed world motion</option></select></label></div>
      <button data-action="play">Play / pause exported sequence</button><div class="game-canvas-wrap"><canvas id="gameCanvas" class="game-canvas" tabindex="0" aria-label="Frame landmark editor"></canvas></div>
      <p id="gameCanvasHelp" class="game-help"></p>
      <div class="game-row"><label>X<input id="gameX" type="number" step="0.1" /></label><label>Y<input id="gameY" type="number" step="0.1" /></label><button data-action="point">Set landmark</button><button data-action="measure">Measure standing from head + ground</button><button data-action="proposals">Get landmark proposals</button><button data-action="contacts">Auto-mark foot contacts</button></div>
      <div class="game-row"><label>Event name<input id="gameEvent" value="landing" /></label><button data-action="event">Add event</button><label>Phase/support start<select id="gameStart"></select></label><label>End<select id="gameEnd"></select></label></div>
      <div class="game-row"><label>Phase name<input id="gamePhase" value="Air" /></label><button data-action="phase">Add phase</button><label>Support anatomy<select id="gameAnatomy"><option value="left_foot">Left foot</option><option value="right_foot">Right foot</option><option value="left_hand">Left hand</option><option value="right_hand">Right hand</option></select></label><button data-action="support">Add support interval</button></div>
      <details><summary>Guides and tracking</summary><div class="game-row"><label>Ground Y<input id="gameGround" type="number" /></label><button data-action="pickGround">Pick on the frame</button><label>Ledge X<input id="gameLedgeX" type="number" /></label><button data-action="pickLedge">Pick on the frame</button><label>Requested height (m)<input id="gameTier" type="number" step="0.05" /></label><button data-action="guide">Build guide layers</button></div><div id="gameGuidePreview"></div><p class="game-help">Authored trajectories or two static features per frame provide translation tracking. Edit them in advanced settings. Zoom, rotation and deforming guides require review.</p></details>
      <details><summary>Cross-clip joins and transitions</summary><p class="game-help">A transition runs from the start below to the target. With Guide on Automatic, a change between two looping clips pins real frames of both loops and H3 renders only the change between them, at the loops' own pace; other endpoints use their artworks as first and last frames.</p>
        <div class="game-row"><label>Start from<select id="gameFromHub"><option value="">Selected frame of this job</option></select></label><label>Target hub<select id="gameTargetHub"><option value="">Manual endpoint</option></select></label></div>
        <div class="game-row"><label>Source length<select id="gameTransitionFrames"><option value="124">124 frames · 5.17 seconds</option><option value="192">192 frames · 8 seconds</option></select></label><label>Output duration (seconds)<input id="gameTransitionDuration" type="number" min="0.01" step="0.01" value="0.3" /></label></div>
        <div class="game-row"><label>Guide<select id="gameTransitionGuide"><option value="auto">Automatic</option><option value="anchored">Pin both loops</option><option value="loops">Motion guide from both loops</option><option value="none">First and last frames only</option></select></label><label>Pinned outgoing frames<select id="gameAnchorHead"><option value="">Automatic</option><option>5</option><option>22</option><option>39</option><option>56</option></select></label><label>Pinned incoming frames<select id="gameAnchorTail"><option value="">Automatic</option><option>5</option><option>22</option><option>39</option><option>56</option></select></label><label>Pinned render model<select id="gameAnchorModel"><option value="i2v">Image to video</option><option value="reference">Reference to video</option></select></label></div>
        <div class="game-row"><label>Generation background<select id="gameTransitionBackground"><option value="">Automatic (grey; the clip&#39;s own colour for effects)</option><option value="#00ff00">Bright green #00ff00</option><option value="#00b140">Chroma green #00b140</option><option value="#0000ff">Bright blue #0000ff</option><option value="#ff00ff">Magenta #ff00ff</option></select></label><label>Seed<input id="gameTransitionSeed" value="-1" /></label></div>
        <label>Transition prompt<textarea id="gameTransitionPrompt" rows="2">Move naturally between the declared hubs</textarea></label>
        <label><input id="gameExactJoin" type="checkbox" checked /> Preserve exact endpoint artwork</label><p class="game-help">Output duration retimes a plain transition; pinned renders keep the loops' pace. Keep 124 frames for pinned renders: longer bridges lose the background. H3 endpoints must fit 768×768 at their calibrated scale.</p>
        <div class="game-row"><label>Other animation<input id="gameOtherJob" /></label><label>Its frame<select id="gameOtherFrame"></select></label><img id="gameOtherPicture" class="game-other-picture" alt="The chosen frame of the other animation" hidden /></div><div class="game-row"><button data-action="join">Compare join</button><button data-action="transition">Generate transition</button><button data-action="cycle">Remove duplicate closure</button></div><div id="gameJoinPreview"></div></details>
      <details><summary>Advanced annotations, phases, motion and manual cleanup</summary><p class="game-help">All settings are editable here. Confirmed landmarks are observations; guide heights are requests. Cleanup masks erase only explicitly selected regions.</p><textarea id="gameWorkflowJson" rows="20" aria-label="Advanced workflow settings"></textarea><button data-action="advanced">Apply advanced settings</button></details>
      <details><summary>Erase part of a frame</summary><p class="game-help">Draw around the pixels to remove: each click on the frame adds a corner. The original frame is kept.</p><div class="game-row"><button data-action="drawArea">Draw on the frame</button><button data-action="undoArea">Undo corner</button><button data-action="clearArea">Clear</button><button data-action="cleanup">Erase this area in a new source</button></div><p id="gameAreaNote" class="game-help" role="status">No area drawn.</p></details>
      <details open><summary>Game delivery</summary><div class="game-row"><label>Format<select id="gameFormat"><option value="atlas">Packed atlas</option><option value="uniform">Uniform cells</option></select></label><label>Clip name<input id="gameName" value="Animation" /></label><label>Page limit<input id="gamePage" type="number" value="2048" min="16" max="16383" /></label><label>Gutter<input id="gameGutter" type="number" value="2" min="0" max="64" /></label></div><label><input id="gameStrict" type="checkbox" /> Strict validated delivery</label><label>Delivery folder (optional)<input id="gameDestination" placeholder="Only in SpriteTake Studio" /></label><button data-action="browse">Browse…</button><button data-action="export">Build game export</button><div id="gameAssets"></div><table><thead><tr><th>Check</th><th>Result</th><th>Evidence / reason</th><th>Review</th></tr></thead><tbody id="gameChecks"></tbody></table><div id="gameReviewEditor" hidden><label>Check<input id="gameReviewCheck" readonly /></label><label>Decision<select id="gameReviewDecision"><option value="passed">Passed manual inspection</option><option value="failed">Failed inspection</option><option value="overridden">Override with reason</option></select></label><label>Reason<input id="gameReviewReason" /></label><label>Evidence<input id="gameReviewEvidence" /></label><button data-action="review">Record review</button></div><img id="gamePreview" class="game-preview" alt="Actual exported playback" hidden /></details>
    </main></div>`;
  document.body.append(dialog);
  const el = id => dialog.querySelector(`#game${id}`);
  const status = value => { el('Status').textContent = value; };
  let workflow = { profile_id: '', calibration: {}, timing: {}, controls: {}, motion: {}, guide: {}, landmarks: [], events: [], supports: [], phases: [], reviews: {}, deviations: [] };
  let frames = [], profile = null, manifest = null, loadedId = null, selectedImage = null;
  let playbackToken = 0, playing = false;
  let tool = null;                      // what a click on the frame does: 'area', 'Ground' or 'LedgeX'; null = place the landmark
  let area = [];                        // corners of the area to erase
  let otherFrames = [], otherTurn = 0;  // the frames of the animation chosen for a join or transition
  const imageCache = new Map();
  const TOOLS = {area: 'Click around the pixels to remove. Press Draw on the frame again when you are done.', Ground: 'Click the ground line on the frame.', LedgeX: 'Click the edge of the ledge on the frame.'};
  function setTool(next) {
    tool = next;
    el('CanvasHelp').textContent = TOOLS[tool] || 'Click to place the chosen landmark. Left and right always mean the character\'s own. Use source view for measurements. Numeric coordinates are available below.';
    el('CanvasHelp').classList.toggle('active', Boolean(tool));
    dialog.querySelector('[data-action="drawArea"]').setAttribute('aria-pressed', String(tool === 'area'));
    if (!tool) return;
    if (!current()) setTool(null);
    needFrame();
    if (el('View').value !== 'source') { el('View').value = 'source'; draw(); }
    el('Canvas').parentElement.scrollIntoView({block: 'nearest'});
  }
  function drawArea(context) {
    if (!area.length) return;
    context.beginPath(); area.forEach(([x, y]) => context.lineTo(x, y)); context.closePath();
    context.fillStyle = '#ff5a4d66'; context.strokeStyle = '#ff5a4d'; context.lineWidth = Math.max(1, context.canvas.width / 400); context.fill(); context.stroke();
    context.fillStyle = '#ffffff'; for (const [x, y] of area) context.fillRect(x - context.lineWidth, y - context.lineWidth, context.lineWidth * 2, context.lineWidth * 2);
  }
  function clicked(x, y) {
    if (!tool) { point(x, y); return; }
    if (el('View').value !== 'source') { el('View').value = 'source'; draw(); throw new Error('Marks are placed in source view, which is shown now. Click there.'); }
    if (tool === 'area') { area.push([Math.round(x), Math.round(y)]); draw(); return; }
    const field = tool; el(field).value = Math.round(field === 'Ground' ? y : x); setTool(null); status(`${field === 'Ground' ? 'Ground Y' : 'Ledge X'} set to ${el(field).value}.`);
  }
  function otherFrame() { const frame = otherFrames.find(f => f.item_id === el('OtherFrame').value); if (!frame) throw new Error('Choose the other animation and its frame first.'); return frame; }
  function showOther() { const frame = otherFrames.find(f => f.item_id === el('OtherFrame').value); el('OtherPicture').hidden = !frame; if (frame) el('OtherPicture').src = frame.url; }
  async function loadOther(sourceId) {
    const mine = ++otherTurn, id = el('OtherJob').value.trim();
    otherFrames = []; el('OtherFrame').replaceChildren(); showOther();
    if (!id) return;
    const data = await request(`/api/game/jobs/${id}`);
    if (mine !== otherTurn) return;
    otherFrames = data.frames; otherFrames.forEach((f, n) => el('OtherFrame').add(new Option(`Frame ${n + 1}`, f.item_id)));
    if (sourceId) {
      el('OtherFrame').value = otherFrames.find(f => f.source_id === sourceId)?.item_id ?? '';
      if (!el('OtherFrame').value) status('This hub\'s frame is hidden or was replaced in that animation. Choose the frame to use.');
    }
    showOther();
  }
  function stopPlayback() { playing = false; playbackToken += 1; }
  async function request(url, method = 'GET', body) {
    const response = await fetch(url, { method, headers: body ? {'Content-Type':'application/json'} : {}, body: body ? JSON.stringify(body) : undefined });
    const data = await response.json(); if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)); return data;
  }
  function sync() {
    el('Motion').value = workflow.controls.motion_mode || 'idle'; el('Camera').value = workflow.controls.camera_mode || 'fixed';
    el('Facing').value = workflow.controls.facing || 'right'; el('EndFacing').value = workflow.controls.end_facing || '';
    el('Policy').value = workflow.motion.policy || 'preserve'; el('Timing').value = workflow.timing.policy || 'preserve_source';
    el('Playback').value = workflow.timing.playback || 'once'; el('Fps').value = workflow.timing.fps || 24; el('Duration').value = workflow.timing.duration_seconds || '';
    el('Scale').value = workflow.calibration.scale || 1; el('Correction').value = workflow.calibration.corrective_scale || 1;
    el('TargetHeight').value = workflow.calibration.target_standing_height ?? ''; el('TargetReason').value = workflow.calibration.target_standing_height_provenance || '';
    el('Width').value = workflow.logical_width || ''; el('Height').value = workflow.logical_height || '';
    el('Ground').value = workflow.guide.ground_y ?? ''; el('LedgeX').value = workflow.guide.ledge?.x ?? ''; el('Tier').value = workflow.guide.height_metres ?? '';
    el('WorkflowJson').value = JSON.stringify(workflow, null, 2); el('Profile').value = workflow.profile_id;
    syncHubs();
  }
  function syncHubs() {
    for (const [id, blank] of [['TargetHub', 'Manual endpoint'], ['FromHub', 'Selected frame of this job']]) {
      const selected = el(id).value; el(id).replaceChildren(new Option(blank, ''));
      for (const hub of profile?.hubs || []) el(id).add(new Option(hub.name, hub.name));
      el(id).value = selected;
    }
    el('HubName').value = el('HubName').value;  // its list shows the profile's hubs
  }
  function hubEndpoint(name) { return {profile_id: profile.profile_id, profile_revision: profile.revision, hub_name: name}; }
  function transitionRequest() {
    let first;
    if (el('FromHub').value) first = hubEndpoint(el('FromHub').value);
    else { if (!loadedId || !current()) throw new Error('Load a job and choose its start frame, or choose a start hub.'); first = {job_id: loadedId, source_id: current().source_id}; }
    const last = el('TargetHub').value ? hubEndpoint(el('TargetHub').value) : {job_id: el('OtherJob').value, source_id: otherFrame().source_id};
    const body = {first, last, exact_anchor: el('ExactJoin').checked, video_frames: Number(el('TransitionFrames').value),
      duration_seconds: Number(el('TransitionDuration').value), guide: el('TransitionGuide').value, anchor_model: el('AnchorModel').value,
      prompt: el('TransitionPrompt').value.trim() || 'Move naturally between the declared hubs', seed: el('TransitionSeed').value.trim() || '-1'};
    if (el('AnchorHead').value) body.anchor_head = Number(el('AnchorHead').value);
    if (el('AnchorTail').value) body.anchor_tail = Number(el('AnchorTail').value);
    if (el('TransitionBackground').value) body.background_hex = el('TransitionBackground').value;
    return body;
  }
  function collect() {
    workflow.profile_id = el('Profile').value; workflow.controls.motion_mode = el('Motion').value; workflow.controls.camera_mode = el('Camera').value;
    workflow.controls.facing = el('Facing').value; workflow.controls.end_facing = el('EndFacing').value || null;
    workflow.motion.policy = el('Policy').value; workflow.timing.policy = el('Timing').value; workflow.timing.playback = el('Playback').value;
    workflow.timing.fps = Number(el('Fps').value); workflow.timing.duration_seconds = el('Duration').value ? Number(el('Duration').value) : null;
    workflow.calibration.scale = Number(el('Scale').value); workflow.calibration.corrective_scale = Number(el('Correction').value);
    workflow.calibration.target_standing_height = el('TargetHeight').value ? Number(el('TargetHeight').value) : null;
    workflow.calibration.target_standing_height_provenance = el('TargetReason').value.trim() || null;
    workflow.guide.ground_y = el('Ground').value ? Number(el('Ground').value) : null; workflow.guide.height_metres = el('Tier').value ? Number(el('Tier').value) : null;
    workflow.guide.ledge = el('LedgeX').value ? {y: 0, ...workflow.guide.ledge, x: Number(el('LedgeX').value)} : null;
    workflow.logical_width = el('Width').value ? Number(el('Width').value) : null; workflow.logical_height = el('Height').value ? Number(el('Height').value) : null;
    return workflow;
  }
  async function loadProfiles() {
    const data = await request('/api/game/profiles'); el('Profile').replaceChildren();
    for (const p of data.profiles) { const option = new Option(`${p.character_id} · revision ${p.revision}`, p.profile_id); el('Profile').add(option); }
    if (!data.profiles.length) {
      // No character is built in: start the editor from a character-free template.
      const templates = (await request('/api/game/profile-templates')).templates;
      const template = templates[0] ? {...templates[0]} : {hubs: [], required_edges: []};
      delete template.template_id; delete template.description;
      profile = null; el('ProfileJson').value = JSON.stringify({character_id: 'my-character', profile_id: 'my-character', standing_height: 400, ...template}, null, 2);
      status('No character profiles yet. Edit the template in Profile and hub library, then save it.'); syncHubs(); return;
    }
    if (!workflow.profile_id || !data.profiles.some(p => p.profile_id === workflow.profile_id)) workflow.profile_id = data.profiles[0].profile_id;
    el('Profile').value = workflow.profile_id; await loadProfile();
  }
  async function loadProfile() { if (!el('Profile').value) return; profile = await request(`/api/game/profiles/${el('Profile').value}`); el('ProfileJson').value = JSON.stringify(profile, null, 2); syncHubs(); }
  async function load() {
    stopPlayback();
    const id = el('Job').value.trim(); if (!id) throw new Error('Choose an animation first.');
    const data = await request(`/api/game/jobs/${id}`);
    loadedId = id; area = []; setTool(null);
    workflow = data.workflow; frames = data.frames; profile = data.profile; manifest = null;
    for (const id of ['Frame','Start','End']) { el(id).replaceChildren(); frames.forEach((f, n) => el(id).add(new Option(`Frame ${n + 1}`, f.item_id))); }
    if (frames.length) el('End').value = frames.at(-1).item_id;
    el('ProfileJson').value = JSON.stringify(profile, null, 2); sync(); await draw();
    status(`Loaded ${loadedId}. Native ${data.source.width}×${data.source.height}; calibration: ${workflow.calibration.provenance}.`);
    if (data.latest_export) await showExport(data.latest_export);
  }
  async function save() { if (!loadedId) throw new Error('Load a calibrated job first.'); await request(`/api/game/jobs/${loadedId}`, 'PUT', collect()); sync(); }
  function current() { return frames.find(f => f.item_id === el('Frame').value); }
  function needFrame() { if (!current()) throw new Error('Load an animation first.'); }
  async function image(url) { if (!imageCache.has(url)) { const img = new Image(); img.src = url; imageCache.set(url, img.decode().then(()=>img)); } return imageCache.get(url); }
  async function draw(outputIndex) {
    el('AreaNote').textContent = area.length ? `${area.length} corner${area.length === 1 ? '' : 's'} drawn${area.length < 3 ? '; at least three are needed' : ''}.` : 'No area drawn.';
    const frame = Number.isInteger(outputIndex) && manifest ? frames.find(f=>f.item_id===manifest.timing.frames[outputIndex].item_id) : current(); if (!frame) return;
    const canvas = el('Canvas'), context = canvas.getContext('2d');
    if (el('View').value === 'source' || !manifest) {
      selectedImage = await image(frame.url); canvas.width = selectedImage.width; canvas.height = selectedImage.height; context.drawImage(selectedImage, 0, 0);
      const px = canvas.width / (canvas.clientWidth || canvas.width);  // one screen pixel, so marks and their names keep a readable size
      for (const p of workflow.landmarks.filter(p => p.item_id === frame.item_id && p.coordinate_space === 'render')) {
        context.fillStyle = p.confirmed ? '#ffdb61' : '#f397c6'; context.beginPath(); context.arc(p.position.x, p.position.y, 4 * px, 0, Math.PI*2); context.font = `500 ${12 * px}px Inter, sans-serif`; context.lineWidth = 3 * px; context.strokeStyle = '#000000b3'; context.lineJoin = 'round';
        context.stroke(); context.fill(); context.strokeText(p.name, p.position.x + 8 * px, p.position.y + 4 * px); context.fillText(p.name, p.position.x + 8 * px, p.position.y + 4 * px);
      }
      drawArea(context);
      return;
    }
    const n = Number.isInteger(outputIndex) ? outputIndex : manifest.timing.frames.findIndex(f => f.item_id === frame.item_id); if (n < 0) return;
    const packed = manifest.packing.frames[n], size = packed.logical_size; canvas.width = size.width; canvas.height = size.height;
    let ox = 0, oy = 0;
    if (el('View').value === 'world' && manifest.motion.policy !== 'preserve') {
      const roots = manifest.motion.root_offsets, xs = roots.map(r => r?.[0] || 0), ys = roots.map(r => r?.[1] || 0);
      const minx = Math.floor(Math.min(0,...xs)), miny = Math.floor(Math.min(0,...ys)); canvas.width += Math.ceil(Math.max(0,...xs))-minx; canvas.height += Math.ceil(Math.max(0,...ys))-miny;
      ox = (roots[n]?.[0] || 0)-minx; oy = (roots[n]?.[1] || 0)-miny;
    }
    if (!packed.empty) { const page = await image(manifest._base+manifest.packing.pages[packed.page].asset), r = packed.atlas_rect, t = packed.trim_rect; context.drawImage(page,r.x,r.y,r.width,r.height,t.x+ox,t.y+oy,r.width,r.height); }
  }
  function point(x,y) {
    if (el('View').value !== 'source') throw new Error('Place observations in source view.');
    const frame = current(); if (!frame) throw new Error('Choose a frame.');
    const name = el('Landmark').value; workflow.landmarks = workflow.landmarks.filter(p => !(p.item_id === frame.item_id && p.name === name));
    workflow.landmarks.push({item_id:frame.item_id,name,position:{x,y},coordinate_space:'render',provenance:'manual',confirmed:true,confidence:null});
    el('X').value=x.toFixed(2); el('Y').value=y.toFixed(2); el('WorkflowJson').value=JSON.stringify(workflow,null,2); draw();
  }
  el('Canvas').addEventListener('click', event => { try { const box=el('Canvas').getBoundingClientRect(); clicked((event.clientX-box.left)*el('Canvas').width/box.width,(event.clientY-box.top)*el('Canvas').height/box.height); } catch(e) {status(e.message);} });
  el('Frame').addEventListener('change', () => draw().catch(e=>status(e.message))); el('View').addEventListener('change', () => draw().catch(e=>status(e.message)));
  el('Profile').addEventListener('change', () => { workflow.profile_revision=null; loadProfile().catch(e=>status(e.message)); });
  el('TargetHub').addEventListener('change', async () => {try {const hub=profile.hubs.find(h=>h.name===el('TargetHub').value);if(!hub)return;el('OtherJob').value=hub.job_id||'';await loadOther(hub.source_id);}catch(e){status(e.message);}});
  el('OtherJob').addEventListener('change', () => { el('TargetHub').value = ''; loadOther().catch(e => status(e.message)); });
  el('OtherFrame').addEventListener('change', () => { el('TargetHub').value = ''; showOther(); });
  el('Job').addEventListener('change', () => load().catch(e => status(e.message)));
  const pages = [[1024, '1024 px'], [2048, '2048 px'], [4096, '4096 px'], [8192, '8192 px']];
  const sizes = [['', 'Automatic'], ...[128, 256, 384, 512, 640, 768, 1024, 1280, 1536, 2048].map(n => [n, `${n} px`])];
  const facings = [['right', 'Right'], ['left', 'Left'], ['front', 'Towards the camera'], ['back', 'Away from the camera']];
  Pickers.job(el('Job')); Pickers.job(el('OtherJob')); Pickers.seed(el('TransitionSeed')); Pickers.list(el('Fps'), 'fps');
  Pickers.choices(el('Facing'), facings, {other: 'Another direction…'}); Pickers.choices(el('EndFacing'), [['', 'Same as entry'], ...facings], {other: 'Another direction…'});
  Pickers.choices(el('Width'), sizes, {text: n => `${n} px`}); Pickers.choices(el('Height'), sizes, {text: n => `${n} px`});
  Pickers.choices(el('Page'), pages, {text: n => `${n} px`}); Pickers.slider(el('Gutter'));
  Pickers.choices(el('Event'), [['landing', 'Landing'], ['takeoff', 'Takeoff'], ['grip', 'Grip'], ['release', 'Release'], ['recovery', 'Recovery'], ['entry_contact', 'Entry contact'], ['exit_contact', 'Exit contact']], {other: 'Another name…'});
  Pickers.choices(el('Phase'), ['Takeoff', 'Air', 'Landing', 'Recovery', 'Transition', 'Accelerate', 'Decelerate'], {other: 'Another name…'});
  Pickers.choices(el('HubName'), () => [...new Set(['Stand', ...(profile?.hubs || []).map(hub => hub.name)])], {other: 'New hub…'});
  setTool(null);
  async function showExport(result) {
    manifest = await request(result.animation_url); manifest._base = result.animation_url.replace(/animation.json$/, '');
    const validation = await request(result.validation_url); status(`${validation.status}: ${result.frame_count} frames, ${result.duration_seconds.toFixed(3)} seconds; ${result.packing.stored_pixel_area} stored pixels.`);
    el('Assets').replaceChildren(); for(const [label,url] of [['Animation manifest',result.animation_url],['Validation',result.validation_url],['Playback',result.preview_url]]) { const a=document.createElement('a');a.href=url;a.target='_blank';a.textContent=label;el('Assets').append(a,document.createTextNode(' · ')); }
    el('Checks').replaceChildren(); for(const [name,check] of Object.entries(validation.checks)) { const tr=document.createElement('tr'); for(const text of [name,check.status,check.reason]) {const td=document.createElement('td');td.textContent=text;tr.append(td);} tr.children[1].dataset.result=check.status; const td=document.createElement('td'),button=document.createElement('button');button.textContent='Review';button.onclick=()=>{el('ReviewEditor').hidden=false;el('ReviewCheck').value=name;el('ReviewDecision').value=check.status==='failed'?'overridden':'passed';el('ReviewEditor').scrollIntoView({block:'nearest'});el('ReviewDecision').focus({preventScroll:true});};td.append(button);tr.append(td);el('Checks').append(tr); }
    el('Preview').src=result.preview_url;el('Preview').hidden=false; await draw();
  }
  async function poll(task) { let value=task; while(['queued','running'].includes(value.status)) {status(`Task ${value.task_id}: ${value.status}`);await new Promise(resolve=>setTimeout(resolve,1500));value=await request(`/api/automation/tasks/${value.task_id}`);} if(value.status!=='completed')throw new Error(value.error||value.status);return value.result; }
  async function playbackTick(token, n) {
    if (token !== playbackToken || !playing || !dialog.open) return;
    el('Frame').value=manifest.timing.frames[n].item_id; await draw(n);
    if (token !== playbackToken || !playing) return;
    const last=n===manifest.timing.frames.length-1;
    if(last && manifest.timing.settings.playback!=='loop') {stopPlayback();return;}
    setTimeout(()=>playbackTick(token,last?0:n+1).catch(e=>{stopPlayback();status(e.message);}),manifest.timing.frames[n].duration_seconds*1000);
  }
  const actions = {
    browse: async () => { const path = await window.choosePath('folder', 'Choose the delivery folder', el('Destination').value); if (path) el('Destination').value = path; },
    close: () => {stopPlayback();dialog.close();}, load,
    play: () => {if(!manifest)throw new Error('Build a game export before playing its timing and motion.');if(playing){stopPlayback();return;}playing=true;const token=++playbackToken;playbackTick(token,0).catch(e=>{stopPlayback();status(e.message);});},
    convert: async () => { const id=el('Job').value.trim(); const data=await request(`/api/game/jobs/${id}/convert`,'POST',{workflow:collect()});el('Job').value=data.job_id;await load();if(typeof acceptJob==='function')acceptJob(await request(`/api/jobs/${data.job_id}`)); },
    save: async () => {await save();status('Workflow saved. Prior reviews require a new inspection after changes.');},
    profile: async () => {collect();profile=await request('/api/game/profiles','POST',JSON.parse(el('ProfileJson').value));workflow.profile_revision=profile.revision;workflow.profile_id=profile.profile_id;await loadProfiles();sync();status(`Saved immutable profile revision ${profile.revision}. Save the workflow to adopt it.`);},
    hub: async () => {const f=current();if(!f)throw new Error('Choose a frame.');const p=JSON.parse(el('ProfileJson').value);p.hubs=p.hubs.filter(h=>h.name!==el('HubName').value);p.hubs.push({name:el('HubName').value,job_id:loadedId,source_id:f.source_id,facing:el('Facing').value,anchor:workflow.landmarks.find(p=>p.item_id===f.item_id&&p.name==='root')?.position||null});el('ProfileJson').value=JSON.stringify(p,null,2);await actions.profile();},
    point: () => point(Number(el('X').value),Number(el('Y').value)),
    measure: () => {collect();const f=current(),head=workflow.landmarks.find(p=>p.item_id===f.item_id&&p.name==='head'&&p.confirmed),ground=workflow.landmarks.find(p=>p.item_id===f.item_id&&p.name==='ground'&&p.confirmed);if(!head||!ground)throw new Error('Place confirmed head and ground landmarks on this standing frame first.');workflow.calibration.standing_source_id=f.source_id;workflow.calibration.standing_height_source_pixels=Math.abs(ground.position.y-head.position.y);workflow.calibration.measurement_method='manual head-to-ground landmarks';workflow.calibration.provenance=`Measured standing frame ${f.source_id}`;workflow.calibration.standing_measurements=(workflow.calibration.standing_measurements||[]).filter(m=>m.source_id!==f.source_id);workflow.calibration.standing_measurements.push({source_id:f.source_id,height_source_pixels:workflow.calibration.standing_height_source_pixels,method:workflow.calibration.measurement_method,confidence:null});sync();status(`Measured ${workflow.calibration.standing_height_source_pixels.toFixed(2)} source pixels. Corrective rescaling remains explicit.`);},
    proposals: async () => {needFrame();const p=await request(`/api/game/jobs/${loadedId}/proposals`);collect();workflow.landmarks.push(...p.proposals.filter(p=>!workflow.landmarks.some(q=>q.item_id===p.item_id&&q.name===p.name)));sync();await draw();status('Unconfirmed proposals added. Correct positions manually before using them as measurements.');},
    event: () => {needFrame();collect();workflow.events.push({event_id:crypto.randomUUID(),item_id:current().item_id,name:el('Event').value,anatomy:el('Anatomy').value,data:{provenance:'manual annotation'}});sync();status('Event attached to this frame occurrence with explicit anatomy.');},
    phase: () => {needFrame();collect();workflow.phases.push({name:el('Phase').value,start_item_id:el('Start').value,end_item_id:el('End').value,playback:el('Playback').value,entry_hub:null,exit_hub:null});sync();status('Phase added.');},
    support: () => {needFrame();collect();workflow.supports.push({name:el('Anatomy').value,anatomy:el('Anatomy').value,start_item_id:el('Start').value,end_item_id:el('End').value,surface:el('Anatomy').value.endsWith('hand')?'ledge':'ground'});sync();status('Support interval added.');},
    guide: async () => {await save();const g=await request(`/api/game/jobs/${loadedId}/guides`,'POST');el('GuidePreview').replaceChildren();if(g.layers.length){const img=document.createElement('img');img.className='game-preview';img.src=g.layers[0];img.alt='Calibrated guide, separate from character pixels';el('GuidePreview').append(img);}status('Separate guide layers generated.');},
    advanced: async () => {workflow=JSON.parse(el('WorkflowJson').value);sync();await save();await draw();status('Advanced settings saved.');},
    join: async () => {await save();const data=await request(`/api/game/jobs/${loadedId}/join`,'POST',{other_job_id:el('OtherJob').value,first_item_id:current().item_id,last_item_id:otherFrame().item_id,exact_anchor:el('ExactJoin').checked});el('JoinPreview').replaceChildren();const img=document.createElement('img');img.src=data.preview_url;img.className='game-preview';img.alt='Anchor-aligned join';el('JoinPreview').append(img);status(JSON.stringify(data,null,2));},
    transition: async () => {if(!el('FromHub').value)await save();const task=await request('/api/automation/operation','POST',{kind:'cross_clip',arguments:transitionRequest()});const data=await poll(task);el('Job').value=data.job_id;await load();},
    contacts: async () => { if (!loadedId) throw new Error('Load a clip first.'); await save(); const result = await request(`/api/game/jobs/${loadedId}/auto-contacts`, 'POST'); await load(); status(result.annotated === false ? result.reason : `Marked planted contacts automatically (${result.tracks ?? 0} tracks); hand-placed marks kept.`); },
    cycle: async () => {if(!frames.length)throw new Error('Load frames.');const data=await request(`/api/game/jobs/${loadedId}/join`,'POST',{other_job_id:loadedId,first_item_id:frames[0].item_id,last_item_id:frames.at(-1).item_id});if(!data.duplicate_endpoint)throw new Error('Closure is not an exact duplicate; select boundaries and inspect the seam.');const job=await request(`/api/jobs/${loadedId}`);job.curation.at(-1).enabled=false;await request(`/api/jobs/${loadedId}/curation`,'PUT',{frames:job.curation});await load();status('Duplicate closure hidden. Review cycle cadence and anatomical contact labels.');},
    pickGround: () => setTool('Ground'), pickLedge: () => setTool('LedgeX'),
    drawArea: () => setTool(tool === 'area' ? null : 'area'), undoArea: () => { area.pop(); return draw(); }, clearArea: () => { area = []; return draw(); },
    cleanup: async () => {if(area.length<3)throw new Error('Draw an area with at least three corners first.');await save();const polygons=[area.map(([x,y])=>({x,y}))];await request(`/api/game/jobs/${loadedId}/cleanup`,'POST',{item_id:current().item_id,polygons});await load();status('Cleanup saved as a new immutable source. Inspect contact pixels before export.');},
    export: async () => {await save();const result=await poll(await request('/api/automation/operation','POST',{kind:'game_export',job_id:loadedId,arguments:{mode:el('Format').value,clip_name:el('Name').value,page_size:Number(el('Page').value),gutter:Number(el('Gutter').value),strict:el('Strict').checked,delivery_root:el('Destination').value||null}}));await showExport(result);},
    review: async () => {const name=el('ReviewCheck').value;await request(`/api/game/jobs/${loadedId}/reviews`,'POST',{[name]:{status:el('ReviewDecision').value,reason:el('ReviewReason').value,evidence:el('ReviewEvidence').value}});workflow=(await request(`/api/game/jobs/${loadedId}`)).workflow;sync();status('Review recorded for the current pixels and timeline. Rebuild to check strict delivery.');}
  };
  dialog.addEventListener('click', async event => {const button=event.target.closest('[data-action]');if(!button)return;button.disabled=true;try{await actions[button.dataset.action]();}catch(error){status(error.message);if(!dialog.open){toast(error.message,true);loadUnfinished();}}finally{button.disabled=false;}});
  dialog.addEventListener('close', () => loadUnfinished());  // a transition made here may have left one
  open.onclick=async()=>{dialog.showModal();try{el('Job').value=typeof state!=='undefined'?(state.jobId||''):'';await loadProfiles();if(el('Job').value)await load();else sync();}catch(error){status(error.message);}};
  window.spriteGameWorkflow = () => {
    if(!el('Generate').checked)return '';
    const settings=structuredClone(collect());
    settings.landmarks=[];settings.events=[];settings.supports=[];settings.phases=[];settings.reviews={};
    settings.calibration.standing_source_id=null;settings.calibration.standing_height_source_pixels=null;settings.calibration.standing_measurements=[];
    settings.calibration.provenance=`Inherited profile and scale settings from ${loadedId||'manual setup'}; new output not yet measured.`;
    settings.controls.observed_facing=null;settings.controls.observed_entry_hub=null;settings.controls.observed_exit_hub=null;
    settings.motion.static_features={};settings.motion.reference_travel={};
    return JSON.stringify(settings);
  };
})();
