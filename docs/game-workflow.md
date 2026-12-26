# Calibrated game animation workflow

Open **Game workflow** in the desktop or browser app. Existing curation and export
remain available. Use **Create calibrated copy** for a legacy job: its retained
native samples become the copy's masters, and the original job is unchanged.
New video imports preserve native square or rectangular frames by default.
`preserve_source=false` explicitly requests the old fitted-import behavior.

## Profiles and reference preparation

SpriteTake Studio has no built-in character. Every character is a profile you
create: its standing height in export pixels, optional physical height in metres,
tolerances, hubs, required transitions and delivery paths. Start from a
character-free template in `config/profile-templates` (`GET
/api/game/profile-templates`, MCP `list_character_profile_templates`), add
`character_id`, `profile_id` and `standing_height`, then save it. Provisional
reference values are information only; the application never applies them as an
assumed model enlargement factor. Measure generated output instead.

A profile also suits things that are not characters, such as a ship or a chest.
Start from the `simple-object` template: `standing_height` is then the object's
height, and hubs, required transitions and contacts stay empty.

Saving a profile creates an immutable revision. Each calibrated job retains a
profile snapshot. Changing the live profile does not change an existing job.
Store hub artwork through **Profile and hub library**: Stand, Crouch, Air and
anatomical left/right gait contacts can reference frames from different jobs.
Cross-clip transitions accept direct `job_id/source_id` references or named
`profile_id/hub_name/profile_revision` endpoints. The editor's target hub selector
resolves the latter. Exact artwork joins retain the anchors; pose-tolerance joins
allow regenerated endpoints and report anatomical landmark differences. Both
require adjacent-motion review. Identity reference assets remain separately stored
on the profile; the current FLF provider conditions appearance through endpoint
artwork rather than offering an independent identity adapter.

Calibrated generation requires a measured reference transform. Set
`reference_transform` on the profile, or the job calibration for a reference
authored at a different scale. It contains `scale`, `translation:{x,y}`, source
dimensions, asset and measurement method. The transform applies to the full
reference coordinate system rather than fitting its visible pose. For example,
a crouch at half the standing source height remains half as tall after the same
transform. Manual landmark measurements can establish a different asset's
transform. An oversized reference produces a framing error before inference.
Qwen pose rewriting needs fresh calibration and is rejected in this pathway.

Render dimensions remain real limits. MiniMax H3 renders at 768×768. Calibrated
`controls.render_width` and `render_height` requests must match it.

Place head and ground landmarks on an actual standing frame and choose
**Measure standing**. Measurements identify the source frame and method.
Corrective scaling stays explicit and applies across the clip. Crouching-only
clips retain provenance without inventing an observed standing height.

Master padding preserves source detail; smaller requested masters are rejected.
Logical dimensions can expand independently. Atlas trimming removes authoring
padding without changing character scale. RGB beneath alpha zero is normalized
to zero in logical frames; retained sources stay available. Partially transparent
pixels retain their exact bytes when packed and reconstructed.

## Timing, annotation and validation

`preserve_source` timing preserves the trimmed action duration while selecting
fewer frames, with variable frame durations derived from presentation timestamps.
FFprobe supplies source timestamps when available; decoder/index-rate fallbacks
are labelled. Trim times address the source clock relative to the first frame.
Reordered occurrences carry their timing weights. Requested count changes need
an explicit hold-resampling policy, or curation/model-generated in-betweens.
`retime` explicitly sets another duration. Uniform count, rate and duration must
agree; 32 frames at 24 fps cannot silently become a 0.6–0.8 second run.

Landmarks, events, support intervals and phase boundaries address stable sequence
item IDs. Exports derive zero-based indices. Hidden or ambiguous event occurrences
and missing phase/support boundaries require review. Generated frames never
automatically inherit observed contacts. Alpha-bounds proposals are unconfirmed,
low-confidence suggestions; manually correct them before measurement.

Foot/hand names address anatomy, even during turns or crossings. An in-place
support foot may move backward in image space. Supply `motion.reference_travel`
for every occurrence to evaluate its stationary world position. Without it,
support velocity can suggest reference gait speed, but world contact remains
unchecked and the stationary-support assumption is disclosed. Profile physical
height supplies the pixels-per-metre conversion; requested targets are separate
from measured results.

Validation covers calibration, repeated standing-scale measurements, clipping, timing, marker mappings, contacts,
facing, joins, loops, interaction geometry, alpha contamination and guide removal.
Each result is passed, failed, unchecked or overridden. Manual passed/override
reviews require both reason and evidence and are tied to exact pixel/timeline/
profile/workflow fingerprints. Automated failures need an explicit override.
Any subsequent edit invalidates those reviews. Strict delivery blocks failed or
unchecked applicable checks. Draft delivery remains available and is labelled.

## Guides, tracking and motion

Structured motion/camera/facing/hub controls replace conflicting prompt heuristics
for calibrated generation. Advanced raw prompts remain available. Calibrated
ground, height tiers, ledges, authored poses and trajectories produce separate
PNG guide layers and a timed driving video. Guide geometry is never described as
an observed result. The guide canvas expands where necessary, recording its
translation and even-dimension codec padding. H3 offers broad generative motion
reference, not frame-accurate skeletal control.
Generated control adherence always requires review.

Tracking uses authored/manual camera trajectories, or translation consensus from
two or more annotated static features per frame. Feature disagreement reports
residual error and confidence. Zoom, rotation and unresolved/deforming guides are
flagged; root-local export requires resolved translation. Such footage can retain
source placement in a clearly flagged draft instead.

All coordinates have top-left origin, x right, y down; landmarks use pixel-edge
coordinates. Camera offsets are relative to output frame zero in export-pixel
world axes. With scale `s`, render position `p_i` and camera translation `c_i`:

```text
world_i = s * p_i + c_i
root_i  = world_i(root landmark) - world_0(root landmark)
logical_i = raster(s * p_i + c_i - root_i) + common_canvas_origin
```

The actual raster translation and root removal are recorded per frame. Measured
float trajectories and pivots retain precision; raster translation is rounded
explicitly. `preserve` placement keeps travel in pixels. `authored_root` removes
travel locally and asks the consumer to apply exported root offsets once.
`physics_controlled` uses the same local poses but the consumer supplies root
positions. For an already in-place gait, declared reference travel is exported
separately without subtracting it from the already-local source artwork.
Camera offsets never substitute for root measurements.

The editor can inspect source, exported local and reconstructed world views.
Polygon cleanup creates a new immutable source. Erase only explicitly marked
regions and inspect overlapping hands/feet; the restore operation can restore
pixels from the previous cleanup source. Original artwork remains available.

### Target standing height per clip

SpriteTake Studio is character-agnostic: profiles hold each character's standing
height, and nothing in the processing assumes a particular character. When a clip
is authored at a different scale from its profile (for example a library rendered
at 634 px while the profile targets 426 px), set
`calibration.target_standing_height` with `target_standing_height_provenance`
instead of editing the shared profile. It becomes the clip's calibration target
and pixels-per-metre basis, and the manifest records it as a deviation from the
profile. A measured standing frame still wins over any declared value.

## Continuity, pose graph and root travel

**Positional continuity.** Every export measures the head-and-torso centre
of each frame relative to its pivot (per-row median of the top 45% of opaque
rows) and reports every adjacent step in export pixels and metres. Link the
neighbouring loop with `continuity.linked_job_ids` (its latest export supplies
the reference step), or record `reference_max_step_px` with its provenance. The
`continuity` check fails when any step exceeds `factor` × the reference (profile
`continuity_factor`, default 1.5) and names the frames. Use `axis: "horizontal"`
when a clip legitimately changes height, such as Stand to Sneak. Image difference
is reported separately and never substitutes for position.

`compare_sprite_join` also measures three frames either side of the join, so an
exact join surrounded by a jump is still flagged.

To check packages delivered outside SpriteTake Studio:

    python tools/check_package_continuity.py <package> --linked <loop package> [--axis horizontal]

**Pose graph.** Profile hubs carry a `group` (Walk for both walk contacts),
an optional `side` and a `pose` (upper body and feet relative to the pivot).
A clip declares `controls.entry_hub`/`exit_hub`, `graph.windows` (frames where it
passes through a hub and the clips that may start there), `graph.interrupts`
(`committed`, `wait_for_window` or `cancel_anywhere` per frame range) and
`graph.distance_hubs` (export every frame's distance from those hubs). The
`pose_graph` check compares entry, exit and window poses with their hubs within
`pose_tolerance`; a missed exit fails. The clip exit is always listed as a window.

`GET /api/game/profiles/{id}/graph` (MCP `get_sprite_pose_graph`) builds the
character graph from SpriteTake Studio exports plus any `package_root` folders, with
a coverage report: missing `required_edges`, hubs that cannot be left or reached,
clips without hubs, and gait exits authored for only one contact side.
`POST .../graph/export` (MCP `export_sprite_pose_graph`) writes
`clips/graph_<character>.json` to each delivery root. `GET .../graph/transitions`
lists the legal changes from any frame without reading pixels.

**Root travel and speed contracts.** While an annotated support foot is
planted, the root moves by the opposite of the foot's local displacement. Steps
without a planted foot are interpolated in speed between planted steps and
labelled as such. At a transition's edges, the linked neighbouring gait's planted
step beside the join brackets that interpolation (labelled as borrowed), so the
curve is complete for playback. `root_travel` lists every step with provenance
and a `measured` flag; `speed_contract` gives entry/exit speeds and the curve.

Validation compares only planted (measured) boundary steps, never interpolated or
borrowed ones. A transition's first step is compared with the neighbouring loop's
nearest planted step leaving the matching hub window; its last step with the
nearest planted step arriving at the window where the loop resumes. The search
stays within a quarter cycle so the reference keeps the same phase, and the
frame offset is reported. Link the neighbours with
`continuity.entry_speed_job_id` / `exit_speed_job_id` (a gait job, or
`"stationary"`); tolerance is the profile's `speed_tolerance`.

A loop's drawn ground speed has one definition: cycle stride / cycle time from
its root travel. Speed varies within a cycle, so the planted-step mean is
reported only as a diagnostic. A loop is checked against an independent source
only when authored reference travel exists. Travel is never copied from a
requested speed.

## Measured checks

Speed comparisons pass when within the relative `speed_tolerance` or within the
measurement's own precision: `contact_tolerance` pixels per step (reported as
`measurement_uncertainty_px_per_second`). Targets are strictly phase-matched:
the loop's step out of (entry) or into (exit) the hub window. When that loop
step has no planted foot, the boundary is airborne and is reported as not
comparable rather than compared with another phase.

**General core and optional modules.** Every clip, whatever the subject (a
character, a bouncing ball, a bird), gets the same core checks: calibration and
scale, timing, anchor, clipping, positional continuity of the tracked centre,
join motion (the centre's velocity across each join against the neighbouring
clip at the same point), key-colour fringe and holes in the cut-out. Two modules add checks only when a
clip uses them:
`locomotion` (foot contacts, root travel, interaction geometry) and `pose_graph`
(hubs, windows, interrupt policy). They are inferred from the clip (supports or a
gait motion mode; declared hubs or windows) or set explicitly in
`workflow.modules`. Facing is checked only when a turn is declared or observed.
The tracked centre is the upper 45% of the silhouette for bipeds and the whole
silhouette otherwise (`continuity.region`: auto, upper or whole). A clip with no
linked neighbours is judged against its own frames: a frame that leaves the path
through its neighbours fails, while smooth acceleration passes.

**Silhouette change (advisory).** Each adjacent step's silhouette change
(1 − Tanimoto similarity of pivot-aligned, block-averaged coverage) is reported
as evidence, with a limit ramped between the neighbouring clips' largest change.
On real output it did not separate pops from normal motion reliably, so it never
fails a clip; look for pops in the exported preview.

**Motion first; image cleanup is advisory.** Pass/fail is about the animation:
jumps, joins and clipping. Key-colour fringe, residue and small holes
(`alpha_contamination`, `alpha_holes`) are still measured and listed under
`advisory_checks` in validation, but never block `validated` delivery; fix them
in an image editor afterwards.

**Holes.** Enclosed transparent area (not reachable from the frame border) per
frame, compared with the exact endpoints, or the clip median when there are none;
more than 1.6× the reference and 0.1% of the body more fails `alpha_holes`.

**Loop-guided transitions.** MiniMax H3 renders new animations, guided work,
in-betweens and transitions.
For a change between two cyclic clips (walk to run, flap to glide), set
`guide: "loops"` on a transition: SpriteTake Studio builds a motion guide from the
linked clips themselves (the outgoing clip from its hand-over frame, cut to the
incoming clip at the best-matching pose near the middle, ending on the incoming
hand-over frame). It renders through the reference node: both endpoint
artworks as identity references and the guide (as long as the render) as the
motion reference; H3 cannot also pin the first and last frames, so all rendered
frames become candidates between the exact endpoints; choose the ones to keep
in the timeline (MCP `select_sprite_frames`).

**Automatic keying.** When generated frames keep their raw RGB, re-keying a job
(`POST /api/game/jobs/{id}/rekey`, MCP `rekey_sprite_job`) scores chroma
thresholds (28 to 185) on a sample of raw frames for holes, background residue
and fringe after despill, and re-keys every generated frame with the best one,
recorded in `generation.json`.

**Key-colour fringe.** Generated frames keyed against a recorded
`background_hex` get an automatic despill in a 3-pixel edge band (the key
colour's chroma component is removed). Validation measures the share of
2-pixel edge-band pixels leaning to the key colour; above 5% on any frame,
`alpha_contamination` fails. It stays unchecked when no key colour is recorded.

**Profiles and contacts.** A transition between named hubs validates against
that hub profile revision (latest unless pinned), not an endpoint job's older
snapshot. Contact tracks break when a step departs from the track's own trend
(for example feet-together contact splitting into two feet), and a single-step
track never confirms itself.

`POST /api/game/jobs/{id}/auto-contacts` (MCP `auto_mark_sprite_contacts`)
runs the contact tracking on any job, keeping hand-placed marks.

## Controller templates

A controller template (`config/controller-templates/*.json`, schema
`sprite-studio-controller-template/1`) lists what a game character controller
needs: states (loops, one-shots, holds), gait changes per entry side,
parameters, events and acceptance rules. `platformer_2d` is the first.
`POST /api/game/profiles/{id}/apply-template` (MCP `apply_controller_template`)
adds its missing hubs and required edges to a profile without touching existing
artwork; `GET /api/game/profiles/{id}/graph?template=...` reports per-state
coverage.

## Delivery and Unity consumer contract

H3 distinct first/last conditioning is available in Setup & Render and calibrated
cross-clip transitions, including named hubs. Both calibrated endpoints are
prepared at the same measured scale; transparent bounds are padded into the fixed
768×768 H3 pathway. Oversized endpoints fail before inference and need an explicit
recorded scale reduction. Generation uses 124 or 192 native frames at 24 FPS.
Cross-clip output duration explicitly retimes the selected frames independently
of that native source duration. Native transition videos and selected source
indices/timestamps are retained under `generated_videos` and generated-frame
sidecars; these are separate from the original job's source clock.
Exact-anchor transitions preserve supplied endpoint artwork; model-generated
endpoints and adjacent motion still require visual inspection.

Game exports live in immutable `data/jobs/<id>/game_exports/<export-id>/` folders.
Each contains `animation.json` schema version 1, `validation.json`, atlas pages or
a uniform sheet, an actual timed WebP preview, optional individual logical PNGs
and standalone phase packages. `game_export.json` atomically identifies the latest
completed export. Earlier packages remain reproducible.

Atlas packing uses deterministic unrotated MaxRects, two-pixel gutters and a
2048-pixel page limit by default. Each frame describes its page, atlas rectangle,
logical trim rectangle, logical size and fractional pivot. Empty frames have no
page/rectangle and consume no texture allocation. Reports separate visible alpha
pixels, stored bounding rectangles, gutters, packing waste and cropped padding.
Uniform sheets default to eight columns and never fit calibrated frames into
smaller cells. Optional delivery roots receive immutable clip packages and a uniform-sheet
copy at the profile's `uniform_sheet_path` (default
`art-source/{character_id}/{character_id}_{clip_name}.png`; placeholders
`{character_id}`, `{profile_id}`, `{clip_name}`). Drafts write `<name>.draft.png`.
Profile `delivery_roots` and per-export `additional_delivery_roots` configure
additional destinations. Each receives the same immutable package and uniform
sheet; the editor's delivery folder adds one destination for that export.

An importer must preserve these independent values:

1. Copy the atlas rectangle without blending; paste it at `trim_rect.x/y` into
   a transparent `logical_size` frame to reconstruct the normalized RGBA master.
2. Place the trimmed sprite at `logical trim offset - logical pivot`. Do not
   anchor it using its changing alpha bounds or round fractional pivots.
3. Respect each output duration, phase playback and mapped event index/time.
4. Apply root offsets once for authored-root playback. Supply gameplay root
   positions for physics-controlled playback. Never apply travel again for
   preserved placement.
5. Phase root/camera trajectories are relative to their first output frame.
   Processing transforms still describe the actual source-to-pixel mapping.

`tools/reconstruct_game_export.py <package> <output>` is a standalone consumer
example with no SpriteTake Studio imports. A Unity 6 importer for whole
characters is in `engines/unity/com.spritestudio.character` (see the README). Gameplay speed,
collision handling and animation-state selection remain the game's responsibility.
