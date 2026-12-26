"""Validated, discoverable options shared by the automation API and MCP tools."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .pipeline import export_layout
from .game_models import Workflow
from .subjects import Ending, Kind, Room


class SheetOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    columns: int = Field(default=4, ge=1, le=256)
    fps: float = Field(default=12, gt=0, le=60)
    frame_width: int | None = Field(default=None, ge=1, le=16383, description="Exact cell width in pixels; preserves aspect ratio.")
    frame_height: int | None = Field(default=None, ge=1, le=16383, description="Exact cell height in pixels.")
    sheet_width: int | None = Field(default=None, ge=1, le=64_000_000, description="Exact PNG canvas width; unused pixels are transparent.")
    sheet_height: int | None = Field(default=None, ge=1, le=64_000_000, description="Exact PNG canvas height.")
    downscale_mode: Literal["crisp", "smooth", "nearest"] = "crisp"

    def check_layout(self, count: int) -> None:
        export_layout(count, self.columns, 256, self.frame_width, self.frame_height,
                      self.sheet_width, self.sheet_height)


class Subject(BaseModel):
    """What the picture or clip shows, for any sprite."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    subject: Kind = Field(default="character", description=(
        "What is animated. character: a person or person-like figure; creature: an animal or monster; vehicle: a ship, car or machine; object: a "
        "coin, chest or other thing; effect: an explosion, fire, smoke or magic, starting from a picture of the effect or of what it happens to "
        "(a grenade). Sets the prompt wording, the room around it, the backdrop and how frames are cut out (only a character or creature is "
        "treated as one connected body)."))
    subject_name: str = Field(default="", max_length=60, description='What to call it in the prompt: one thing, in the singular, e.g. "space ship" or "flame"; "" uses a general word.')


class AnimationOptions(Subject):
    ending_behavior: Ending = Field(default="loop", description="loop; return to the start; hold the end; or vanish: only the backdrop is left at the end (an explosion).")
    seed: str = Field(default="-1", description="-1 for random; otherwise an unsigned 64-bit integer as a string.")
    video_frames: Literal[124, 192] = Field(default=124, description="MiniMax H3 source frames at 24 fps: 124 (5.2 s) or 192 (8 s).")
    frame_count: int = Field(default=16, ge=2, le=362)
    background_mode: Literal["chroma", "rembg", "none", "video_matte", "character_only"] = "chroma"
    threshold: float = Field(default=28, ge=0, le=255)
    feather: float = Field(default=20, ge=1, le=128)
    position_lock: bool | None = Field(default=None, description="Keep it from drifting sideways. Unset: on for a character or creature, off otherwise.")
    enhance_prompt: bool = True
    first_frame_prep: Literal["normalize", "qwen"] = "normalize"
    preset_id: str = Field(default="", max_length=80, description="The id of the list_sprite_presets entry the action came from, also after small changes to its text. Room auto and where the picture is placed follow it.")
    room: Room = Field(default="auto", description="Empty space around the picture when rendering starts. An explosion or a break needs lots; auto decides by preset_id, subject and ending. "
                       "Not used with a last image or a calibrated workflow: there the pictures' own margins or the measured transform decide.")
    prepared_orientation: Literal["auto", "preserve", "front", "left", "right"] = "preserve"
    conditioning_mode: Literal["reference", "first_frame", "first_last"] = "reference"
    workflow: Workflow | None = None
    background_hex: str = Field(default="", pattern=r"^(?:#[a-fA-F0-9]{6})?$",
                                description='Backdrop H3 renders on, e.g. "#00ff00" for a green screen; "" = neutral grey #808080, or for an effect or a vanish ending a colour the picture does not have (smoke is grey).')

    @model_validator(mode="after")
    def validate_generation(self):
        if self.conditioning_mode == "first_last":
            if self.first_frame_prep != "normalize":
                raise ValueError("first_last requires normalize preparation.")
            if "ending_behavior" not in self.model_fields_set:
                self.ending_behavior = "hold"
            elif self.ending_behavior != "hold":
                raise ValueError("Distinct first/last frames require ending_behavior=hold.")
        if self.workflow is not None and "frame_count" not in self.model_fields_set:
            self.frame_count = self.video_frames  # game clips keep every rendered frame (24 fps); sheets keep 16
        try:
            seed = int(self.seed)
        except ValueError as exc:
            raise ValueError("Seed must be -1 or an unsigned 64-bit integer.") from exc
        if not -1 <= seed <= 2**64 - 1:
            raise ValueError("Seed must be -1 or an unsigned 64-bit integer.")
        return self


class ImportOptions(Subject):
    frame_count: int = Field(default=16, ge=2, le=362)
    background_mode: Literal["chroma", "rembg", "none", "video_matte", "character_only"] = "chroma"
    background_hex: str = Field(default="", pattern=r"^(?:#?(?:[a-fA-F0-9]{3}|[a-fA-F0-9]{6}))?$")
    threshold: float = Field(default=24, ge=0, le=255)
    feather: float = Field(default=18, ge=1, le=128)
    preserve_source: bool = True
    workflow: Workflow | None = None
