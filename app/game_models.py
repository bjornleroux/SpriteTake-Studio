"""Versioned game workflow contracts, shared by HTTP, MCP and disk storage.

Character-agnostic: no character is built in. Profiles are user data, and
reusable starting points live in config/profile-templates.
"""
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Point(Contract):
    x: float
    y: float


class ReferenceTransform(Contract):
    scale: float = Field(default=1, gt=0)
    translation: Point = Field(default_factory=lambda: Point(x=0, y=0))
    source_width: int | None = Field(default=None, gt=0)
    source_height: int | None = Field(default=None, gt=0)
    method: str = "manual"
    asset: str | None = None


class HubPose(Contract):
    """Pose description relative to the pivot, in export pixels."""
    upper_body: Point | None = None
    left_foot: Point | None = None
    right_foot: Point | None = None
    facing: str | None = None


class Hub(Contract):
    name: str = Field(min_length=1, max_length=80)
    job_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{12}$")  # exact artwork; None until authored
    source_id: str | None = Field(default=None, min_length=1, max_length=80)
    facing: str | None = None
    anchor: Point | None = None
    group: str | None = Field(default=None, max_length=80)  # e.g. Walk for both walk contacts
    side: Literal["left", "right"] | None = None
    pose: HubPose | None = None

    @model_validator(mode="after")
    def artwork_reference(self):
        if bool(self.job_id) != bool(self.source_id):
            raise ValueError("Hub artwork needs both job_id and source_id, or neither.")
        return self


class LoraAsset(Contract):
    """A per-character LoRA chained after a model's base LoRAs. Saved with a profile, not applied yet."""
    model: Literal["minimax_h3", "qwen_image_edit"]
    name: str = Field(min_length=1, max_length=200)  # file name under the ComfyUI loras folder
    strength: float = Field(default=1, ge=-4, le=4)
    provenance: str = ""


class GenerationAssets(Contract):
    loras: list[LoraAsset] = Field(default_factory=list)


class CharacterProfile(Contract):
    schema_version: Literal[1] = 1
    character_id: str = Field(min_length=1, max_length=80)
    profile_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    revision: int = Field(default=1, ge=1)
    visual_style: str = "pixel art"
    reference_assets: list[str] = Field(default_factory=list)
    hubs: list[Hub] = Field(default_factory=list)
    standing_height: float = Field(gt=0)
    physical_height_metres: float | None = Field(default=None, gt=0)
    standing_measurement: dict | None = None
    reference_transform: ReferenceTransform | None = None
    render_to_export_scale: float | None = Field(default=None, gt=0)
    anchor_definition: str = "root"
    expected_facing: str = "right"
    scale_tolerance: float = Field(default=.02, ge=0, le=1)
    contact_tolerance: float = Field(default=2, ge=0)
    pose_tolerance: float = Field(default=4, ge=0)
    targets: dict = Field(default_factory=dict)
    provisional_reference: dict = Field(default_factory=dict)
    delivery_roots: list[str] = Field(default_factory=list)
    continuity_factor: float = Field(default=1.5, gt=0)
    speed_tolerance: float = Field(default=.05, ge=0, le=1)
    # "shippable": speed comparisons allow at least 20%. "strict": speed_tolerance as set.
    # Save a revision to switch.
    quality_standard: Literal["shippable", "strict"] = "shippable"
    required_edges: list[list[str]] = Field(default_factory=list)  # [from, to] hub or group names
    external_package_roots: list[str] = Field(default_factory=list)
    # Project copy of the uniform sheet, relative to each delivery root.
    # Placeholders: {character_id}, {profile_id}, {clip_name}.
    uniform_sheet_path: str = "art-source/{character_id}/{character_id}_{clip_name}.png"
    generation_assets: GenerationAssets | None = None
    # Props attached to the character that "character_only" background removal keeps
    # (SAM3.1 tracks "character" and each of these), e.g. ["sword", "backpack"].
    matte_props: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def props(self):
        if any(not prop.strip() or len(prop) > 60 or "," in prop for prop in self.matte_props):
            raise ValueError("Each matte prop is a short name without commas, e.g. \"sword\".")
        return self

    @model_validator(mode="after")
    def sheet_path(self):
        path = self.uniform_sheet_path.replace("\\", "/")
        unknown = set(re.findall(r"{([^}]*)}", path))-{"character_id", "profile_id", "clip_name"}
        if unknown:
            raise ValueError(f"uniform_sheet_path has unknown placeholders: {sorted(unknown)}.")
        if path.startswith("/") or re.match(r"^[a-zA-Z]:", path) or ".." in path.split("/") or not path.lower().endswith(".png"):
            raise ValueError("uniform_sheet_path must be a relative .png path inside the delivery root.")
        return self

    @model_validator(mode="after")
    def edges(self):
        if any(len(edge) != 2 for edge in self.required_edges):
            raise ValueError("Each required edge is [from, to].")
        if len({h.name for h in self.hubs}) != len(self.hubs):
            raise ValueError("Hub names must be unique.")
        return self


class StandingMeasurement(Contract):
    source_id: str
    height_source_pixels: float = Field(gt=0)
    method: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0, le=1)


class Calibration(Contract):
    scale: float = Field(default=1, gt=0)
    corrective_scale: float = Field(default=1, gt=0)
    standing_source_id: str | None = None
    standing_height_source_pixels: float | None = Field(default=None, gt=0)
    measurement_method: str | None = None
    provenance: str = "unmeasured; source pixels preserved"
    anchor: Point | None = None  # None: exports fall back to a flagged alpha-bounds anchor
    reference_transform: ReferenceTransform | None = None
    standing_measurements: list[StandingMeasurement] = Field(default_factory=list)
    # Per-clip target standing height in export pixels. None: use the profile's.
    # SpriteTake Studio is character-agnostic; a clip authored at another scale
    # declares it here, with its reason, instead of editing the shared profile.
    target_standing_height: float | None = Field(default=None, gt=0)
    target_standing_height_provenance: str | None = None

    @model_validator(mode="after")
    def measured(self):
        if self.standing_height_source_pixels is not None and not (self.standing_source_id and self.measurement_method):
            raise ValueError("A standing measurement requires a specific source frame and measurement method.")
        if self.target_standing_height is not None and not (self.target_standing_height_provenance or "").strip():
            raise ValueError("A target standing height override needs its reason (target_standing_height_provenance).")
        return self


class Timing(Contract):
    policy: Literal["preserve_source", "retime", "uniform"] = "preserve_source"
    duration_seconds: float | None = Field(default=None, gt=0)
    fps: float = Field(default=24, gt=0, le=120)
    frame_count: int | None = Field(default=None, ge=1, le=4096)
    interpolation: Literal["none", "hold"] = "none"
    trim_start: float = Field(default=0, ge=0)
    trim_end: float | None = Field(default=None, gt=0)
    playback: Literal["once", "loop", "hold"] = "once"
    durations: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent(self):
        if self.trim_end is not None and self.trim_end <= self.trim_start:
            raise ValueError("Trim end must follow trim start.")
        if any(v <= 0 for v in self.durations.values()):
            raise ValueError("Frame durations must be positive.")
        if self.policy == "uniform" and self.duration_seconds and self.frame_count:
            if abs(self.duration_seconds - self.frame_count / self.fps) > 1e-6:
                raise ValueError("Frame count, duration and rate conflict. Choose explicit retiming or hold resampling.")
        return self


class Landmark(Contract):
    item_id: str
    name: str
    position: Point
    coordinate_space: Literal["render", "logical"] = "render"
    provenance: str = "manual"
    confidence: float | None = Field(default=None, ge=0, le=1)
    confirmed: bool = True


class Event(Contract):
    event_id: str
    item_id: str
    name: str
    anatomy: Literal["left_hand", "right_hand", "left_foot", "right_foot"] | None = None
    data: dict = Field(default_factory=dict)


class Support(Contract):
    name: str
    anatomy: Literal["left_hand", "right_hand", "left_foot", "right_foot"]
    start_item_id: str
    end_item_id: str
    surface: str = "ground"


class Phase(Contract):
    name: str
    start_item_id: str
    end_item_id: str
    playback: Literal["once", "loop", "hold"] = "once"
    entry_hub: str | None = None
    exit_hub: str | None = None


class GenerationControls(Contract):
    motion_mode: Literal["idle", "in_place_gait", "foot_pivot_turn", "jump", "travelling_interaction", "fall"] = "idle"
    camera_mode: Literal["fixed", "tracking"] = "fixed"
    facing: str = "right"
    end_facing: str | None = None
    entry_hub: str | None = None
    exit_hub: str | None = None
    observed_entry_hub: str | None = None
    observed_exit_hub: str | None = None
    observed_facing: str | None = None
    raw_prompt: bool = False
    render_width: int | None = Field(default=None, gt=0)
    render_height: int | None = Field(default=None, gt=0)


class Motion(Contract):
    policy: Literal["preserve", "authored_root", "physics_controlled"] = "preserve"
    camera_offsets: dict[str, Point] = Field(default_factory=dict)
    camera_provenance: Literal["authored", "manual", "estimated", "unavailable"] = "unavailable"
    static_features: dict[str, dict[str, Point]] = Field(default_factory=dict)
    tracking_tolerance: float = Field(default=2, ge=0)
    unsupported_transform: str | None = None
    reference_travel: dict[str, Point] = Field(default_factory=dict)


class Continuity(Contract):
    linked_job_ids: list[str] = Field(default_factory=list)  # neighbouring clips, usually the linked loop
    reference_max_step_px: float | None = Field(default=None, gt=0)
    reference_provenance: str | None = None
    factor: float | None = Field(default=None, gt=0)  # None: profile continuity_factor
    axis: Literal["both", "horizontal"] = "both"  # horizontal ignores crouch/stand posture drops
    # Tracked centre: "upper" (a biped's head and torso), "whole" (any subject),
    # "auto" (upper when the locomotion module is on, otherwise whole).
    region: Literal["auto", "upper", "whole"] = "auto"
    entry_speed_job_id: str | None = None  # gait whose drawn speed the entry must match
    exit_speed_job_id: str | None = None

    @model_validator(mode="after")
    def provenance(self):
        if self.reference_max_step_px is not None and not self.reference_provenance:
            raise ValueError("A manual reference step needs its provenance.")
        return self


class ExitWindow(Contract):
    item_id: str
    hub: str
    next_clips: list[str] = Field(default_factory=list)


class InterruptRange(Contract):
    start_item_id: str
    end_item_id: str
    policy: Literal["committed", "wait_for_window", "cancel_anywhere"]


class GraphSettings(Contract):
    clip_name: str | None = Field(default=None, max_length=80)
    windows: list[ExitWindow] = Field(default_factory=list)
    interrupts: list[InterruptRange] = Field(default_factory=list)
    distance_hubs: list[str] = Field(default_factory=list)  # export every frame's distance from these hubs
    side: Literal["left", "right", "both"] | None = None  # which contact this gait transition starts from


class Review(Contract):
    status: Literal["passed", "failed", "unchecked", "overridden"] = "unchecked"
    reason: str = ""
    evidence: str = ""


class Guide(Contract):
    ground_y: float | None = None
    ledge: Point | None = None
    height_metres: float | None = Field(default=None, gt=0)
    height_tiers_metres: list[float] = Field(default_factory=list)
    poses: dict[str, dict[str, Point]] = Field(default_factory=dict)
    trajectories: dict[str, Point] = Field(default_factory=dict)
    masks: dict[str, list[list[Point]]] = Field(default_factory=dict)


class Workflow(Contract):
    schema_version: Literal[1] = 1
    profile_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")  # no default character
    profile_revision: int | None = Field(default=None, ge=1)
    calibration: Calibration = Field(default_factory=Calibration)
    logical_width: int | None = Field(default=None, ge=1, le=16383)
    logical_height: int | None = Field(default=None, ge=1, le=16383)
    master_width: int | None = Field(default=None, ge=1, le=16383)
    master_height: int | None = Field(default=None, ge=1, le=16383)
    timing: Timing = Field(default_factory=Timing)
    controls: GenerationControls = Field(default_factory=GenerationControls)
    landmarks: list[Landmark] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    supports: list[Support] = Field(default_factory=list)
    phases: list[Phase] = Field(default_factory=list)
    motion: Motion = Field(default_factory=Motion)
    guide: Guide = Field(default_factory=Guide)
    reviews: dict[str, Review] = Field(default_factory=dict)
    deviations: list[str] = Field(default_factory=list)
    continuity: Continuity = Field(default_factory=Continuity)
    graph: GraphSettings = Field(default_factory=GraphSettings)
    # Optional check modules. None infers them from the clip: "locomotion" when it
    # has foot supports, a gait/travel motion mode or linked gait speeds;
    # "pose_graph" when it declares entry/exit hubs or exit windows.
    modules: list[Literal["locomotion", "pose_graph"]] | None = None

    @model_validator(mode="after")
    def unique_annotations(self):
        for values, label in [([(p.item_id, p.name) for p in self.landmarks], "landmark occurrence/name"),
                              ([e.event_id for e in self.events], "event ID"), ([p.name for p in self.phases], "phase name")]:
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate {label}; edit the existing annotation instead.")
        return self


class GameExport(Contract):
    mode: Literal["atlas", "uniform"] = "atlas"
    columns: int = Field(default=8, ge=1, le=256)
    gutter: int = Field(default=2, ge=0, le=64)
    page_size: int = Field(default=2048, ge=16, le=16383)
    frame_width: int | None = Field(default=None, ge=1, le=16383)
    frame_height: int | None = Field(default=None, ge=1, le=16383)
    strict: bool = False
    individual_frames: bool = True
    export_phases: bool = True
    delivery_root: str | None = None
    additional_delivery_roots: list[str] = Field(default_factory=list)
    clip_name: str = Field(default="Animation", pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    deliver: bool = True  # False: export inside SpriteTake Studio only, skipping delivery roots
