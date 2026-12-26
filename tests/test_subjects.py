"""Animating anything: what is said to the model, how the picture is placed and how frames are cut out for each kind of sprite."""
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app import game_workflow as game
from app import main, pipeline, presets, quality, subjects
from app.game_models import Workflow
from app.video_models import compile_prompt
from setup_fakes import RenderCase

THINGS = [kind for kind in subjects.KINDS if not subjects.is_body(kind)]
BODY_WORDS = re.compile(r"\b(character|person|human|body|bodies|full-body|poses?|foot|feet|legs?|arms?|hands?|head|face|facial|limbs?|torso|knees?|hips?|"
                        r"hair|clothes|clothing|outfit|costume|helmet|performer|stance|she|he|her|his|who)\b", re.I)
NEGATIVE = re.compile(r"\b(no|not|without|never|don't|avoid)\b", re.I)
SIZE, FRAMES = 256, 48


def png(colour, size=(200, 200), hole=True) -> bytes:
    image = Image.new("RGBA", size)
    ImageDraw.Draw(image).ellipse((40, 40, 160, 160) if hole else (0, 0, *size), fill=colour)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def clip(path: Path, draw, backdrop) -> Path:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (SIZE, SIZE))
    for n in range(FRAMES):
        frame = np.full((SIZE, SIZE, 3), backdrop, np.uint8)
        draw(frame, n / (FRAMES - 1))
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    out.release()
    return path


def explosion(frame, t):
    middle = (SIZE // 2, SIZE // 2)
    if t < .2:
        cv2.circle(frame, middle, 24, (40, 60, 25), -1)
    elif t < .35:
        cv2.circle(frame, middle, int(40 + 330 * (t - .2)), (255, 250, 225), -1)
    elif t < .6:
        cv2.circle(frame, middle, 78, (255, 140, 20), -1)
    elif t < .9:
        cv2.circle(frame, middle, int(72 * (.95 - t) / .35) + 6, (52, 48, 46), -1)
    if .3 < t < .75:
        for n in range(10):
            angle, far = n * .628, 88 + 28 * (t - .3) / .45
            cv2.circle(frame, (int(middle[0] + far * np.cos(angle)), int(middle[1] + far * np.sin(angle))), 6, (90, 40, 20), -1)


def ship(frame, t):
    x, y = 30 + int(150 * t), 128 + int(14 * np.sin(t * 9))
    cv2.fillPoly(frame, [np.array([[x, y - 14], [x + 56, y], [x, y + 14]])], (200, 60, 50))
    cv2.circle(frame, (x - 14, y), 5, (255, 190, 40), -1)


def pieces(image: Path) -> int:
    alpha = np.asarray(Image.open(image))[..., 3]
    return cv2.connectedComponents((alpha > 40).astype(np.uint8))[0] - 1


class Wording(unittest.TestCase):
    def test_a_character_gets_the_measured_texts_word_for_word(self):
        saved = json.loads((Path(__file__).parent / "fixtures" / "character_prompts.json").read_text(encoding="utf-8"))
        for case in saved["plain"]:
            self.assertEqual(compile_prompt(*case["arguments"]), case["text"], case["arguments"])
        for case in saved["game"]:
            settings = Workflow.model_validate({"profile_id": "p", "controls": case["controls"]})
            made = getattr(game, case["function"])(case["action"], settings, *case["arguments"])
            self.assertEqual(made, case["text"], case["controls"])

    def prompts(self, kind, name=""):
        for ending in ("loop", "return", "hold", "vanish"):
            for mode in ("reference", "first_frame", "first_last"):
                for style in ("h3", "plain"):
                    if mode == "first_last" and ending != "hold":
                        continue
                    for guided in (False, True):
                        yield (ending, mode, style, guided), compile_prompt(
                            "It moves.", ending, True, mode, 124, guided, None, None, style, kind=kind, name=name)

    def test_things_are_never_spoken_of_as_bodies(self):
        for kind in THINGS:
            for case, text in self.prompts(kind):
                self.assertEqual(BODY_WORDS.findall(text), [], (kind, case))
        for case, text in self.prompts("creature"):
            self.assertNotRegex(text, r"(?i)\b(character|person|outfit|helmet|hair|clothing|she|he)\b", case)

    def test_the_wording_stays_positive(self):
        for kind in subjects.KINDS[1:]:
            for case, text in self.prompts(kind):
                if case[2] == "h3":
                    self.assertEqual(NEGATIVE.findall(text), [], (kind, case))

    def test_the_name_is_used_and_cleaned(self):
        for (_, _, _, _), text in self.prompts("vehicle", " the <space>\nship. "):
            self.assertIn("space ship", text)
            self.assertNotIn("vehicle", text)
        self.assertEqual(subjects.clean_name("A dog"), "dog")
        self.assertEqual(subjects.clean_name("Anvil"), "Anvil")
        self.assertEqual(len(subjects.clean_name("x" * 200)), 60)

    def test_vanishing_ends_on_the_backdrop(self):
        text = compile_prompt("It bursts.", "vanish", True, "first_frame", 124, False, "#ff00ff", None, "h3", kind="effect", name="bomb")
        self.assertIn("magenta (#ff00ff) backdrop", text)
        self.assertRegex(text, r"(?i)empty|only the plain|plain backdrop")

    def test_only_what_the_action_names_is_named(self):
        for kind, name in (("effect", "water drop"), ("object", "coin"), ("character", "")):
            for case, text in self.prompts(kind, name):
                self.assertNotRegex(text, r"(?i)\b(smoke|sparks?|fire|flames?)\b", (kind, case))

    def test_what_breaks_or_vanishes_is_not_told_to_keep_its_shape(self):
        settings = Workflow.model_validate({"profile_id": "p", "controls": {}})
        for kind, ending in (("object", "hold"), ("effect", "vanish"), ("vehicle", "vanish"), ("creature", "vanish"), ("character", "vanish")):
            for text in (compile_prompt("It bursts.", ending, True, "reference", 124, style="plain", kind=kind),
                         game.structured_prompt("It bursts.", settings, "pixel art", ending, None, kind)):
                self.assertNotRegex(text, r"(?i)constant scale|constant size|throughout|shape|anatomy|Exit pose|\bwhole\b(?! frame)", (kind, ending))
        broken = compile_prompt("It bursts.", "hold", True, "reference", 124, kind="object", name="crate")
        self.assertIn("fully_preserved - palette, material, outlines and art style.", broken)
        self.assertNotIn("stays as it ended up", compile_prompt("It opens.", "hold", True, "first_last", 124, kind="object", name="chest"))
        kept = compile_prompt("It hovers.", "loop", True, "reference", 124, style="plain", kind="vehicle", name="ship")
        self.assertIn("the same ship design, colours and art style throughout", kept)

    def test_a_thing_is_not_said_to_be_seen_from_the_side(self):
        settings = Workflow.model_validate({"profile_id": "p", "controls": {"facing": "right"}})
        for kind, wanted in (("vehicle", False), ("creature", True)):
            made = [game.h3_transition_prompt("It turns.", settings, "pixel art", None, 124, mode, 22, 39, False, kind, "")
                    for mode in ("first_last", "anchored_i2v", "anchored_reference", "loops_reference")]
            made += [main.transition_suffix(anchored, kind) for anchored in (True, False)]
            for text in made:
                self.assertEqual("side" in text.replace("inside", ""), wanted, text)
                self.assertNotRegex(text, r", ,|,\.|  ")
            self.assertEqual("facing right" in made[0], wanted)

    def test_game_prompts_follow_the_kind(self):
        settings = Workflow.model_validate({"profile_id": "p", "controls": {"motion_mode": "foot_pivot_turn", "facing": "right"}})
        made = [game.structured_prompt("It turns.", settings, "pixel art", "hold", None, "vehicle", "tank"),
                game.h3_transition_prompt("It turns.", settings, "pixel art", None, 124, "first_last", 22, 39, True, "vehicle", "tank")]
        for text in made:
            self.assertIn("tank", text)
            self.assertNotRegex(text, r"(?i)\b(character|feet|limbs?|she|full-body)\b")


class Presets(unittest.TestCase):
    def test_each_kind_has_its_own(self):
        for kind in subjects.KINDS:
            own = [item for item in presets.BUILT_IN_PRESETS if item["subject"] == kind]
            self.assertGreaterEqual(len(own), 7, kind)
            for item in own:
                filled = item["prompt"].replace("{subject}", subjects.noun(kind))
                self.assertNotIn("{", filled)
                self.assertIn(subjects.noun(kind), filled, item["id"])
                if kind in THINGS:
                    self.assertEqual(BODY_WORDS.findall(filled), [], item["id"])
                if kind != "character":
                    self.assertEqual(NEGATIVE.findall(filled), [], item["id"])
        self.assertEqual(len({item["id"] for item in presets.BUILT_IN_PRESETS}), len(presets.BUILT_IN_PRESETS))

    def test_the_list_is_ready_to_read_and_to_fill(self):
        shown = {item["id"]: item for item in presets.list_presets()}
        self.assertTrue(shown["effect_explosion"]["prompt"].startswith("The subject explodes"))
        self.assertIn("{subject}", shown["effect_explosion"]["template"])
        self.assertNotIn("template", shown["idle"])


class Picture(unittest.TestCase):
    def test_the_backdrop_is_a_colour_the_picture_does_not_have(self):
        def chosen(colour, kind="effect", ending="hold", asked=None):
            return subjects.backdrop(kind, asked, io.BytesIO(png(colour)), ending)
        self.assertEqual(chosen((220, 90, 20, 255)), "#ff00ff")
        self.assertEqual(chosen((60, 160, 50, 255)), "#ff00ff")
        self.assertEqual(chosen((200, 60, 200, 255)), "#00ff00")
        self.assertEqual(chosen((60, 160, 50, 255), "object", "vanish"), "#ff00ff")
        self.assertIsNone(chosen((60, 160, 50, 255), "object"))  # grey
        self.assertIsNone(chosen((60, 160, 50, 255), asked="#808080"))
        self.assertEqual(chosen((60, 160, 50, 255), asked="#0000ff"), "#0000ff")
        self.assertEqual(subjects.backdrop("effect", "", io.BytesIO(b"no picture")), "#ff00ff")

    def test_the_room_around_it(self):
        def share(**framing):
            with tempfile.TemporaryDirectory() as root:
                source, target = Path(root) / "a.png", Path(root) / "b.png"
                Image.open(io.BytesIO(png((200, 60, 50, 255), hole=False))).save(source)
                quality.normalize_reference(source, target, **framing)
                made = np.asarray(Image.open(target).convert("RGB")).astype(int)
            rows, columns = np.nonzero(made[..., 0] - made[..., 1] > 60)
            size = made.shape[0]
            return (rows.max() - rows.min()) / size, (rows.max() + rows.min()) / 2 / size, (columns.max() + columns.min()) / 2 / size
        small, y, x = share(**subjects.framing("effect"))
        self.assertAlmostEqual(small, .34, delta=.03)
        self.assertAlmostEqual(y, .5, delta=.02)
        self.assertAlmostEqual(x, .5, delta=.02)
        self.assertGreater(share(**subjects.framing("effect", "little"))[0], .8)
        self.assertGreater(share(**subjects.framing("object", "auto", {"room": "little"}))[0], .8)
        self.assertEqual(subjects.framing("character"), {})

    def test_the_room_follows_the_preset_the_kind_and_the_ending(self):
        own = {item["id"]: item for item in presets.BUILT_IN_PRESETS}
        for item in own.values():
            made = subjects.framing(item["subject"], "auto", item)
            if item["subject"] == "character":
                self.assertEqual(made, {}, item["id"])
            elif item["subject"] in THINGS:  # "auto" in a preset means its kind's own room
                self.assertEqual(made["foreground_width_fraction"], subjects.ROOM_SHARE[item["room"] if item["room"] != "auto" else subjects.KIND_ROOM[item["subject"]]], item["id"])
        lunge = subjects.framing("creature", "auto", own["creature_attack_left"])
        self.assertEqual(lunge, {"foreground_height_fraction": .6, "foreground_width_fraction": .6})  # a wolf is wider than high
        self.assertTrue(subjects.framing("creature", "auto", own["creature_fly_left"])["centred"])
        for kind in subjects.KINDS:
            gone = subjects.framing(kind, "auto", {"room": "little"}, "vanish")
            self.assertEqual((gone["foreground_height_fraction"], gone["centred"]), (.6, True), kind)
        self.assertEqual(subjects.framing("vehicle", "auto", own["vehicle_destroyed"], "vanish")["foreground_height_fraction"], .34)
        self.assertEqual(subjects.framing("creature", "little", None, "vanish")["foreground_height_fraction"], .84)  # asked for


class CuttingOut(unittest.TestCase):
    def frames(self, draw, backdrop, **settings):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        info, _ = pipeline.process_video(clip(root / "source.mp4", draw, backdrop), root, frame_count=16, cell_size=128, master_size=SIZE,
                                         position_lock=False, **settings)
        return info, sorted((root / "master_frames").glob("*.png")), root

    def test_an_explosion_keeps_every_piece_to_the_empty_end(self):
        for backdrop in ((128, 128, 128), (0, 255, 0), (255, 0, 255)):
            info, masters, root = self.frames(explosion, backdrop, subject="effect", vanishes=True)
            self.assertEqual((len(masters), len(info.rejected_indices)), (16, 0), backdrop)
            self.assertGreaterEqual(max(map(pieces, masters)), 9, backdrop)
            self.assertEqual(pieces(masters[-1]), 0, backdrop)
            self.assertEqual(subjects.cut_of(root), (True, True))

    def test_a_ship_that_crosses_the_picture_keeps_its_flame(self):
        info, masters, root = self.frames(ship, (128, 128, 128), subject="vehicle", subject_name="ship")
        self.assertEqual((len(masters), len(info.rejected_indices)), (16, 0))
        self.assertEqual({pieces(master) for master in masters}, {2})
        self.assertEqual(subjects.of(root), ("vehicle", "ship"))

    def test_a_character_is_still_one_body(self):
        _, masters, root = self.frames(ship, (128, 128, 128))
        self.assertEqual({pieces(master) for master in masters}, {1})
        self.assertEqual((subjects.of(root), subjects.cut_of(root)), (("character", ""), (False, False)))

    def test_only_the_backdrop_is_no_animation(self):
        for backdrop in ((128, 128, 128), (0, 255, 0)):
            for kind in ("character", "effect"):
                with self.assertRaisesRegex(ValueError, "no visible image detail"):
                    self.frames(lambda frame, t: None, backdrop, subject=kind)

    def test_a_slow_fade_ends_on_nothing(self):
        def fades(frame, t):
            left = max(0., 1 - t / .85)
            frame[80:176, 80:176] = (np.array([120, 120, 120]) * left + frame[0, 0] * (1 - left)).astype(np.uint8)
        _, masters, _ = self.frames(fades, (255, 0, 255), subject="effect", vanishes=True, background_hex="#ff00ff")
        self.assertEqual(int(np.asarray(Image.open(masters[-1]))[..., 3].max()), 0)

    def test_a_faint_leftover_is_nothing(self):
        picture = np.full((768, 768, 3), (255, 0, 255), np.uint8)
        picture[300:360, 300:400] = (237, 9, 237)  # a puddle that has almost faded, as in a real splash
        picture[320:325, 340:345] = (225, 15, 225)  # with a few pixels that stand out a little more
        self.assertEqual(int(pipeline.see_through_rgba(picture, "#ff00ff")[..., 3].max()), 0)

    def test_a_small_spark_is_not_taken_for_a_leftover(self):
        for size, key in ((768, (255, 0, 255)), (1080, (0, 255, 0))):
            picture = np.full((size, size, 3), key, np.uint8)
            picture[300:310, 300:310] = (255, 240, 200)
            alpha = pipeline.see_through_rgba(picture, "#%02x%02x%02x" % key)[..., 3]
            self.assertEqual(int((alpha > 200).sum()), 100, size)

    def test_smoke_is_see_through_on_a_coloured_backdrop(self):
        smoke, solid = np.array([70, 70, 70]), np.array([250, 140, 30])
        for backdrop in ((0, 255, 0), (255, 0, 255), (0, 0, 255), (0, 0, 0)):  # over black, light counts instead
            picture = np.full((96, 96, 3), backdrop, np.uint8)
            picture[20:44, 20:76] = (smoke * .5 + np.array(backdrop) * .5).astype(np.uint8)
            picture[52:76, 20:76] = solid
            made = pipeline.see_through_rgba(picture, "#%02x%02x%02x" % backdrop)
            alpha = np.asarray(made)[..., 3]
            self.assertLess(alpha[5, 5], 8, backdrop)
            self.assertGreater(alpha[64, 48], 225, backdrop)
            self.assertTrue((40 if any(backdrop) else 10) < alpha[32, 48] < 200, (backdrop, alpha[32, 48]))
        self.assertIsNone(pipeline.see_through_rgba(np.full((8, 8, 3), 128, np.uint8), "#808080"))


class Rendering(RenderCase):
    """Through the app, with a pretend renderer."""
    def send(self, picture=(60, 160, 50, 255), cut=True, **fields):
        """cut=False stops before the frames are made: enough to see what was asked for."""
        sent = {}
        real = main.process_video

        def process(video, job, **settings):
            sent.update(settings)
            if not cut:
                raise RuntimeError("stopped by the test")
            return real(video, job, **settings)
        with patch.object(main, "process_video", process):
            answer = TestClient(main.app).post("/api/generate", files={"reference": ("a.png", png(picture), "image/png")},
                                               data={"action": "It moves.", "background_mode": "chroma", "conditioning_mode": "first_frame", "frame_count": "4", "cell_size": "64"} | fields)
        return answer, sent

    def test_the_kind_reaches_the_frames_and_the_record(self):
        answer, sent = self.send(subject="effect", subject_name="the bomb", ending_behavior="vanish")
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual((sent["subject"], sent["subject_name"], sent["vanishes"], sent["position_lock"]), ("effect", "bomb", True, False))
        job = main.JOBS_DIR / answer.json()["job_id"]
        self.assertEqual(subjects.of(job), ("effect", "bomb"))
        self.assertIn("bomb", answer.json()["generation"]["effective_prompt"])

    def test_position_lock_follows_the_kind_until_it_is_chosen(self):
        for kind, asked, wanted in (("character", {}, True), ("creature", {}, True), ("vehicle", {}, False), ("vehicle", {"position_lock": "true"}, True),
                                    ("character", {"position_lock": "false"}, False)):
            self.assertEqual(self.send(cut=False, subject=kind, **asked)[1].get("position_lock"), wanted, (kind, asked))

    def test_what_cannot_be_cut_out_is_refused_before_the_render(self):
        for fields in ({"subject": "effect"}, {"subject": "object", "ending_behavior": "vanish"}):
            answer, sent = self.send(**fields | {"background_mode": "video_matte"})
            self.assertEqual((answer.status_code, sent), (422, {}), fields)
            self.assertIn("solid outline", answer.json()["detail"])
        self.assertEqual(self.send(subject="ghost")[0].status_code, 422)

    def test_the_page_can_ask_for_the_backdrop(self):
        client = TestClient(main.app)
        answer = client.post("/api/backdrop", files={"picture": ("a.png", png((60, 160, 50, 255)), "image/png")})
        self.assertEqual(answer.json(), {"background_hex": "#ff00ff"})
        shown = client.post("/api/prompt-preview", json={"action": "It bursts.", "ending_behavior": "vanish", "conditioning_mode": "first_frame",
                                                         "subject": "effect", "subject_name": "bomb", "background_hex": "#ff00ff"}).json()
        self.assertIn("#ff00ff", json.dumps(shown))
        self.assertIn("bomb", json.dumps(shown))


if __name__ == "__main__":
    unittest.main()
