"""Controller templates: what a game character controller needs from SpriteTake Studio.

A template lists states (loops, one-shots, holds), the transitions between them,
controller parameters, events and acceptance rules. It is character-free and is
applied on top of a profile: template hubs and required edges extend the
profile's, and coverage is read from the existing pose graph. Templates live in
config/controller-templates.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .game_models import CharacterProfile, Contract, Hub

TEMPLATE_SCHEMA = "sprite-studio-controller-template/1"
CONTROLLER_TEMPLATES = Path(__file__).resolve().parents[1] / "config" / "controller-templates"


class Parameter(Contract):
    name: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")
    type: Literal["float", "int", "bool", "trigger"]
    unit: str | None = None
    description: str = ""


class Condition(Contract):
    parameter: str
    op: Literal[">", "<", ">=", "<=", "==", "!="] | None = None  # None: a trigger
    value: float | bool | None = None


class FacingPolicy(Contract):
    authored: Literal["right", "left"] = "right"
    mirror: Literal["flip_x", "none"] = "flip_x"
    swap_anatomy: bool = True  # mirrored events name the other hand/foot


class TemplateHub(Contract):
    name: str = Field(min_length=1, max_length=80)
    group: str | None = Field(default=None, max_length=80)
    side: Literal["left", "right"] | None = None


class Generation(Contract):
    action: str = ""  # character-free action wording; the profile supplies the subject
    loop_seconds: list[float] | None = None


class Tier(Contract):
    clip: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    target: float
    max: float


class Variants(Contract):
    parameter: str
    tiers: list[Tier] = Field(min_length=1)


class State(Contract):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    kind: Literal["loop", "one_shot", "hold"]
    hub_group: str | None = None  # loops and holds: the hub group they idle in
    entry_hub: str | None = None  # one-shots: hub or group names
    exit_hub: str | None = None
    motion_mode: str = "idle"
    action: bool = False  # rendered freely between endpoints (jump, mantle) rather than as an in-place gait
    motion_policy: Literal["preserve", "authored_root", "physics_controlled"] = "preserve"
    interrupt: Literal["committed", "wait_for_window", "cancel_anywhere"] | None = None
    speed_range: list[float] | None = None
    clip: str | None = None  # clip name; default: the state name
    variants: Variants | None = None
    generation: Generation = Field(default_factory=Generation)
    expectations: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    keyposes: list[dict] = Field(default_factory=list)

    @model_validator(mode="after")
    def endpoints(self):
        if self.kind == "one_shot" and not (self.entry_hub and self.exit_hub):
            raise ValueError(f"One-shot state {self.name} needs entry_hub and exit_hub.")
        if self.kind != "one_shot" and not self.hub_group:
            raise ValueError(f"State {self.name} needs hub_group.")
        return self

    @property
    def entry(self) -> str:
        return self.entry_hub or self.hub_group

    @property
    def exit(self) -> str:
        return self.exit_hub or self.hub_group

    def clips(self) -> list[str]:
        return [t.clip for t in self.variants.tiers] if self.variants else [self.clip or self.name]


class Transition(Contract):
    name: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,80}$")  # clip name for gait changes
    from_: str = Field(alias="from")
    to: str
    # gait_change: a rendered clip between two loops, one per entry side.
    # trigger / auto / exit_time: controller wiring only.
    kind: Literal["gait_change", "trigger", "auto", "exit_time"]
    sides: list[Literal["left", "right"]] = Field(default_factory=list)
    conditions: list[Condition] = Field(default_factory=list)
    interrupt: Literal["committed", "wait_for_window", "cancel_anywhere"] | None = None

    model_config = Contract.model_config | {"populate_by_name": True}


class EventSpec(Contract):
    detector: Literal["contacts", "airborne", "support", "judge", "authored"]
    anatomy: str | None = None
    fallback: Literal["judge", "authored"] | None = None
    description: str = ""


class Acceptance(Contract):
    required_checks: list[str] = Field(default_factory=list)
    advisory_checks: list[str] = Field(default_factory=list)


class ControllerTemplate(Contract):
    schema_: Literal["sprite-studio-controller-template/1"] = Field(default=TEMPLATE_SCHEMA, alias="schema")
    template_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    description: str = ""
    profile_template: str | None = None
    fps: float = Field(default=24, gt=0, le=120)
    default_state: str
    facing: FacingPolicy = Field(default_factory=FacingPolicy)
    parameters: list[Parameter] = Field(default_factory=list)
    hubs: list[TemplateHub] = Field(default_factory=list)
    states: list[State] = Field(min_length=1)
    transitions: list[Transition] = Field(default_factory=list)
    events: dict[str, EventSpec] = Field(default_factory=dict)
    acceptance: Acceptance = Field(default_factory=Acceptance)

    model_config = Contract.model_config | {"populate_by_name": True}

    @model_validator(mode="after")
    def references(self):
        states = {s.name for s in self.states}
        if len(states) != len(self.states):
            raise ValueError("State names must be unique.")
        if self.default_state not in states:
            raise ValueError(f"Default state {self.default_state} is not a state.")
        known = {h.name for h in self.hubs} | {h.group for h in self.hubs if h.group}
        params = {p.name: p for p in self.parameters}
        for state in self.states:
            for hub in (state.hub_group, state.entry_hub, state.exit_hub):
                if hub and hub not in known:
                    raise ValueError(f"State {state.name} names hub {hub}, which the template does not declare.")
            for event in state.events:
                if event not in self.events:
                    raise ValueError(f"State {state.name} needs event {event}, which the template does not declare.")
            if state.variants and state.variants.parameter not in params:
                raise ValueError(f"State {state.name} varies by unknown parameter {state.variants.parameter}.")
        clips = [c for s in self.states for c in s.clips()] + [t.name for t in self.transitions if t.name]
        if len(clips) != len(set(clips)):
            raise ValueError("Clip names (states, variant tiers, gait changes) must be unique.")
        by_name = {s.name: s for s in self.states}
        for t in self.transitions:
            if t.from_ not in states or t.to not in states:
                raise ValueError(f"Transition {t.from_} -> {t.to} names an unknown state.")
            if t.kind == "gait_change":
                if not t.name:
                    raise ValueError(f"Gait change {t.from_} -> {t.to} needs a clip name.")
                if by_name[t.from_].kind != "loop" or by_name[t.to].kind != "loop":
                    raise ValueError(f"Gait change {t.name} must join two loops.")
            for c in t.conditions:
                if c.parameter not in params:
                    raise ValueError(f"Transition {t.from_} -> {t.to} uses unknown parameter {c.parameter}.")
                trigger = params[c.parameter].type == "trigger"
                if (c.op is None) != trigger:
                    raise ValueError(f"Condition on {c.parameter} must {'not ' if trigger else ''}compare a value.")
        return self

    def state(self, name: str) -> State:
        return next(s for s in self.states if s.name == name)

    def group(self, hub: str) -> str:
        """Hub group of a template hub or group name."""
        match = next((h for h in self.hubs if h.name == hub), None)
        return (match.group or match.name) if match else hub

    def side(self, hub: str) -> str | None:
        match = next((h for h in self.hubs if h.name == hub), None)
        return match.side if match else None


def load_template(template_id: str) -> ControllerTemplate:
    path = CONTROLLER_TEMPLATES / f"{template_id}.json"
    if not path.is_file() or path.parent != CONTROLLER_TEMPLATES:
        raise ValueError(f"Controller template {template_id} does not exist.")
    return ControllerTemplate.model_validate({"template_id": path.stem} | json.loads(path.read_text(encoding="utf-8")))


def load_templates() -> list[ControllerTemplate]:
    return [load_template(path.stem) for path in sorted(CONTROLLER_TEMPLATES.glob("*.json"))]


def template_hash(template: ControllerTemplate) -> str:
    text = json.dumps(template.model_dump(by_alias=True), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def required_edges(template: ControllerTemplate) -> list[list[str]]:
    """Group-level edges every build must cover: gait changes and group-changing one-shots."""
    edges = []
    for t in template.transitions:
        if t.kind == "gait_change":
            edges.append([template.state(t.from_).hub_group, template.state(t.to).hub_group])
    for s in template.states:
        if s.kind == "one_shot" and template.group(s.entry_hub) != template.group(s.exit_hub):
            edges.append([template.group(s.entry_hub), template.group(s.exit_hub)])
    return [list(e) for e in dict.fromkeys(tuple(e) for e in edges)]


def apply_to_profile(profile: CharacterProfile, template: ControllerTemplate) -> tuple[CharacterProfile, dict]:
    """Proposed profile extended by the template, plus what changed.

    Existing hubs and their artwork are never touched. A template hub is added
    only when the profile has neither that name nor a hub of the same group and
    side. Required edges are added at group level, without duplicates."""
    names = {h.name for h in profile.hubs}
    slots = {(h.group or h.name, h.side) for h in profile.hubs}
    added = [Hub(name=h.name, group=h.group, side=h.side) for h in template.hubs
             if h.name not in names and ((h.group or h.name), h.side) not in slots]
    edges = [list(e) for e in profile.required_edges]
    new_edges = [e for e in required_edges(template) if e not in edges]
    proposed = profile.model_copy(update={"hubs": [*profile.hubs, *added], "required_edges": edges + new_edges}, deep=True)
    proposed = CharacterProfile.model_validate(proposed.model_dump())
    return proposed, {"template_id": template.template_id, "template_hash": template_hash(template),
                      "added_hubs": [h.name for h in added], "added_required_edges": new_edges,
                      "unchanged": not added and not new_edges}


# --- build plan ------------------------------------------------------------------

STEP_ORDER = {"loop": 0, "gait_change": 1, "one_shot": 2, "hold": 3}


def build_plan(template: ControllerTemplate, profile: CharacterProfile | None = None) -> list[dict]:
    """Dependency-ordered steps that render every clip the template needs.

    A step can run once the hub groups it starts from have artwork. The default
    state's loop starts from the concept art and provides its group. Loops
    provide their own group; one-shots provide their exit group (for example a
    jump's apex frame becomes the Air hub). Groups whose profile hubs already
    have artwork are available from the start."""
    available = {h.group or h.name for h in (profile.hubs if profile else []) if h.job_id}
    home = template.group(template.state(template.default_state).entry)
    steps = []
    for s in template.states:
        entry, exit_ = template.group(s.entry), template.group(s.exit)
        if s.kind == "loop" or s.kind == "hold":
            # Other loops start from the default state's artwork (a gait from standing).
            requires = set() if s.name == template.default_state else {home}
            provides = {entry}
        else:
            requires = {entry}
            provides = {exit_}
        for clip in s.clips():
            steps.append({"step_id": clip, "kind": s.kind, "state": s.name, "clip": clip, "side": template.side(s.entry),
                          "entry_hub": s.entry, "exit_hub": s.exit, "requires": requires, "provides": provides})
    for t in template.transitions:
        if t.kind != "gait_change":
            continue
        a, b = template.state(t.from_), template.state(t.to)
        for side in t.sides or [None]:
            clip = f"{t.name}{side.capitalize() if side else ''}"
            steps.append({"step_id": clip, "kind": "gait_change", "transition": t.name, "clip": clip, "side": side,
                          "entry_hub": a.hub_group, "exit_hub": b.hub_group,
                          "requires": {a.hub_group, b.hub_group}, "provides": set()})
    # A hold idles in a group some one-shot provides; prefer that one-shot over the hold itself.
    produced_elsewhere = {g for s in steps if s["kind"] == "one_shot" for g in s["provides"]}
    for step in steps:
        if step["kind"] == "hold" and step["entry_hub"] and template.group(step["entry_hub"]) in produced_elsewhere:
            step["requires"] = {template.group(step["entry_hub"])}
            step["provides"] = set()

    ordered, done, pending = [], set(available), list(steps)
    providers = {}
    while pending:
        ready = [s for s in pending if s["requires"] <= done]
        if not ready:
            missing = sorted({g for s in pending for g in s["requires"] - done})
            raise ValueError(f"Template cannot be built: nothing provides hub groups {missing}.")
        ready.sort(key=lambda s: STEP_ORDER[s["kind"]])
        step = ready[0]
        pending.remove(step)
        step["depends_on"] = sorted({providers[g] for g in step["requires"] if g in providers})
        for group in step["provides"] - available:  # existing artwork needs no provider
            providers.setdefault(group, step["step_id"])
        done |= step["provides"]
        ordered.append(step | {"requires": sorted(step["requires"]), "provides": sorted(step["provides"])})
    return ordered


# --- coverage --------------------------------------------------------------------

def template_coverage(template: ControllerTemplate, graph: dict) -> dict:
    """What the character graph already delivers for each state and gait change.

    Clips are matched by name for states (and variant tiers) and by entry/exit
    hub group plus entry side for gait changes, so clips named otherwise still count."""
    by_name = {}
    for clip in graph.get("clips", []):
        by_name.setdefault(clip["clip"], []).append(clip)

    def best(candidates):
        rank = {"validated": 0, "passed": 0}
        return sorted(candidates, key=lambda c: rank.get(c.get("validation_status"), 1))[0] if candidates else None

    def summary(clip):
        return None if clip is None else {"clip": clip["clip"], "source": clip.get("source"), "job_id": clip.get("job_id"),
                                          "validation_status": clip.get("validation_status")}

    states = []
    for s in template.states:
        for name in s.clips():
            clip = best(by_name.get(name, []))
            states.append({"state": s.name, "clip": name, "kind": s.kind, "present": clip is not None,
                           "delivered": summary(clip), "required_events": s.events})
    transitions = []
    for t in template.transitions:
        if t.kind != "gait_change":
            continue
        a, b = template.state(t.from_).hub_group, template.state(t.to).hub_group
        for side in t.sides or [None]:
            name = f"{t.name}{side.capitalize() if side else ''}"
            matches = by_name.get(name) or [c for c in graph.get("clips", [])
                                            if c.get("entry_group") == a and c.get("exit_group") == b
                                            and (side is None or c.get("entry_side") == side)]
            clip = best(matches)
            transitions.append({"transition": t.name, "clip": name, "from": a, "to": b, "side": side,
                                "present": clip is not None, "delivered": summary(clip)})
    missing = [i["clip"] for i in states + transitions if not i["present"]]
    unvalidated = [i["clip"] for i in states + transitions
                   if i["present"] and i["delivered"]["validation_status"] not in ("validated", "passed")]
    return {"template_id": template.template_id, "template_hash": template_hash(template),
            "states": states, "gait_changes": transitions, "missing_clips": missing, "unvalidated_clips": unvalidated,
            "complete": not missing and not unvalidated}
