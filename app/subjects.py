"""What is being animated: a person, an animal, a vehicle, an object or an effect.

The kind decides how a prompt speaks of the picture, how much room the render leaves around it and
how its frames are cut out. Bodies (a character, a creature) are one connected figure standing on
the ground; anything else can fly, spin, break into pieces, turn dark or disappear.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import BinaryIO, Literal, get_args

Kind = Literal["character", "creature", "vehicle", "object", "effect"]
Room = Literal["auto", "little", "some", "lots"]
Ending = Literal["loop", "return", "hold", "vanish"]
KINDS: tuple[str, ...] = get_args(Kind)
BODIES = ("character", "creature")
# How a prompt calls the picture when it was given no name. An effect starts from a picture of
# either the thing it happens to (a grenade) or the effect itself (a flame).
NOUNS = {"character": "character", "creature": "creature", "vehicle": "vehicle", "object": "object", "effect": "subject"}
# What SAM3.1 is asked to find; its own word for a creature is "animal".
TRACKED = NOUNS | {"creature": "animal", "effect": "object"}

ROOM_SHARE = {"little": .84, "some": .6, "lots": .34}  # of the frame's height and width the picture may fill
KIND_ROOM = {"vehicle": "some", "object": "some", "effect": "lots"}
GREY = "#808080"
# In this order. Rendered side by side: grey smoke stays grey on magenta, turns teal and gets a yellow-green rim on green, and turns purple on blue.
SCREENS = ("#ff00ff", "#00ff00", "#0000ff")
OWN_COLOUR = .03  # a picture with more of a colour than this is cut apart on a screen of it


def is_body(kind: str) -> bool:
    return kind in BODIES


def clean_name(text: str | None) -> str:
    """The user's own word for it, fit to stand after "the" in a prompt."""
    text = " ".join(re.sub(r"[<>\[\]{}\"\r\n]", " ", text or "").split()).strip(" .,;:!?")
    return re.sub(r"^(?:the|an?)\s+", "", text, flags=re.I)[:60].strip()


def noun(kind: str, name: str | None = "") -> str:
    return clean_name(name) or NOUNS[kind]


def tracked(kind: str, name: str | None = "") -> str:
    return clean_name(name) or TRACKED[kind]


def framing(kind: str, room: str = "auto", preset: dict | None = None, ending: str = "") -> dict:
    """quality.normalize_reference's arguments for the room this render needs; {} keeps its own for a body."""
    preset = preset or {}
    chosen = next((asked for asked in (room, preset.get("room"), KIND_ROOM.get(kind)) if asked and asked != "auto"), "auto")
    if ending == "vanish" and room == "auto" and chosen != "lots":
        chosen = "some"  # its prompt promises plain backdrop on every side
    if chosen == "auto":
        return {}
    share = {"foreground_height_fraction": ROOM_SHARE[chosen], "foreground_width_fraction": ROOM_SHARE[chosen]}
    on_the_ground = is_body(kind) and ending != "vanish" and not preset.get("centred")
    return share if on_the_ground else share | {"centred": True}


def backdrop(kind: str, requested: str | None, picture: Path | BinaryIO | None = None, ending: str = "",
             last: Path | BinaryIO | None = None) -> str | None:
    """The colour to render on; None is the neutral grey. Smoke is grey and see-through, so whatever
    burns or vanishes gets a coloured screen: magenta, unless its picture, or the one it ends on, has that colour itself."""
    if requested:
        return None if requested.lower() == GREY else requested
    return _screen_for(picture, last) if kind == "effect" or ending == "vanish" else None


def _screen_for(*pictures: Path | BinaryIO | None) -> str:
    share = [max(column) for column in zip(*(_share_of(picture, SCREENS) for picture in pictures))]
    return next((screen for screen, own in zip(SCREENS, share) if own < OWN_COLOUR), SCREENS[share.index(min(share))])


def _share_of(picture: Path | BinaryIO | None, colours: tuple[str, ...]) -> list[float]:
    """How much of what is shown in a picture has each of these colours."""
    import numpy as np
    from PIL import Image

    from .pipeline import _hex_to_rgb, key_hue_excess

    nothing = [0.0] * len(colours)
    if picture is None:
        return nothing
    try:
        with Image.open(picture) as opened:
            small = opened.convert("RGBA")
            small.thumbnail((128, 128))
            pixels = np.asarray(small)
    except (OSError, ValueError):
        return nothing  # the render says what is wrong with it
    solid = pixels[pixels[..., 3] > 127][:, :3]
    if not solid.size:
        return nothing
    leaning = (key_hue_excess(solid, _hex_to_rgb(colour)) for colour in colours)
    return [0.0 if lean is None else float((lean > 30).mean()) for lean in leaning]


def cut(kind: str, vanishes: bool = False) -> tuple[bool, bool]:
    """How frames are cut out: (every piece is kept, not only the largest; parts of it may be see-through)."""
    return vanishes or not is_body(kind), vanishes or kind == "effect"


def words(kind: str, name: str | None = "") -> dict[str, str]:
    """What a prompt in plain sentences says about the picture; a model pack's workflow may use them as {subject} and so on."""
    it = noun(kind, name)
    return {"subject": it, "tracked": tracked(kind, name), "whole": "the whole body" if is_body(kind) else "all of it",
            "looks": {"character": "design, outfit, colours", "creature": "design, markings, colours"}.get(kind, "design, colours")}


def check_background(mode: str, kind: str, vanishes: bool = False) -> None:
    """The two clip modes follow one solid outline from the first frame on: smoke would come out solid, and new pieces be missed."""
    if mode in ("video_matte", "character_only") and cut(kind, vanishes)[1]:
        raise ValueError("Video matte and Subject only follow one solid outline, so anything see-through or fading would come out solid. Choose Auto (chroma) as the background.")


def _made(job_dir: Path) -> dict:
    try:
        return json.loads((job_dir / "source.json").read_text(encoding="utf-8")).get("processing_settings") or {}
    except (OSError, ValueError, AttributeError):
        return {}


def of(job_dir: Path) -> tuple[str, str]:
    """The kind and name a finished job was made with. Jobs from before there was a choice are characters."""
    made = _made(job_dir)
    kind = made.get("subject")
    return (kind if kind in KINDS else "character"), clean_name(made.get("subject_name"))


def cut_of(job_dir: Path) -> tuple[bool, bool]:
    """cut() for a finished job."""
    return cut(of(job_dir)[0], bool(_made(job_dir).get("vanishes")))


def key_of(job_dir: Path) -> str | None:
    """The colour to cut a finished job's own frames from. None reads it off each frame's corners, which is
    wrong for a flash that fills the frame, so what may be see-through uses the colour it was rendered on."""
    return _made(job_dir).get("background_hex") if cut_of(job_dir)[1] else None


def screen_of(job_dir: Path, picture: Path, last: Path | None = None) -> str | None:
    """The colour to render new frames of a finished job on: its own, so that all of them can be cut again alike,
    unless they end on another clip's picture that has this colour in it."""
    if not cut_of(job_dir)[1]:
        return None
    own = key_of(job_dir) or ""
    if re.fullmatch(r"#[0-9a-fA-F]{6}", own) and _share_of(last, (own,))[0] < OWN_COLOUR:
        return own
    return _screen_for(picture, last)
