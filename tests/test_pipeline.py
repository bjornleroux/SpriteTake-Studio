import tempfile
import unittest
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.pipeline import (
    add_generated_frame,
    add_generated_frames,
    load_curation,
    process_video,
    read_video_frames,
    rebuild_exports,
    reset_curation,
    resize_export_frame,
    save_curation,
    stabilize_frames,
)


class PipelineTest(unittest.TestCase):
    @staticmethod
    def _foot_x(image: Image.Image) -> float:
        rgba = np.asarray(image.convert("RGBA"))
        alpha = rgba[:, :, 3]
        ys, _ = np.where(alpha > 12)
        lower = int(ys.min() + (ys.max() - ys.min()) * 0.82)
        return float(np.median(np.where((alpha > 12) & (np.indices(alpha.shape)[0] >= lower))[1]))

    def test_shared_crop_does_not_shift_feet_when_an_arm_changes_the_silhouette(self):
        first = np.zeros((96, 96, 4), dtype=np.uint8)
        first[20:86, 38:58] = (230, 120, 60, 255)
        second = first.copy()
        second[30:38, 58:82] = (230, 120, 60, 255)

        frames = stabilize_frames([first, second], 96, position_lock=False)

        self.assertAlmostEqual(self._foot_x(frames[0]), self._foot_x(frames[1]), delta=1.0)

    def test_position_lock_removes_horizontal_root_drift_and_can_be_disabled(self):
        first = np.zeros((96, 96, 4), dtype=np.uint8)
        first[20:86, 30:50] = (230, 120, 60, 255)
        second = np.zeros_like(first)
        second[20:86, 40:60] = (230, 120, 60, 255)

        locked = stabilize_frames([first, second], 96, position_lock=True)
        unlocked = stabilize_frames([first, second], 96, position_lock=False)

        self.assertAlmostEqual(self._foot_x(locked[0]), self._foot_x(locked[1]), delta=1.0)
        self.assertGreater(abs(self._foot_x(unlocked[1]) - self._foot_x(unlocked[0])), 5.0)

    def test_shared_crop_preserves_vertical_motion(self):
        grounded = np.zeros((96, 96, 4), dtype=np.uint8)
        grounded[30:86, 38:58] = (230, 120, 60, 255)
        airborne = np.zeros_like(grounded)
        airborne[15:71, 38:58] = (230, 120, 60, 255)

        frames = stabilize_frames([grounded, airborne], 96, position_lock=True)
        bottoms = []
        for frame in frames:
            alpha = np.asarray(frame)[:, :, 3]
            bottoms.append(int(np.where(alpha > 12)[0].max()))

        self.assertGreater(bottoms[0] - bottoms[1], 8)

    def test_frame_selection_skips_temporal_blackout_collapses(self):
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "blackout.avi"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (160, 120))
            self.assertTrue(writer.isOpened())
            blacked_out = {18, 19, 20, 23}
            for index in range(24):
                frame = np.full((120, 160, 3), 128, dtype=np.uint8)
                colour = (3, 3, 3) if index in blacked_out else (20, 90, 235)
                cv2.rectangle(frame, (50, 20), (110, 110), colour, -1)
                writer.write(frame)
            writer.release()

            _, info = read_video_frames(video_path, 6)

            self.assertTrue(blacked_out.issubset(set(info.rejected_indices)))
            self.assertTrue(set(info.selected_indices).isdisjoint(blacked_out))
            self.assertEqual(len(info.selected_indices), 6)

    def test_all_black_video_is_rejected_instead_of_creating_empty_sprite_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "invalid_decode.avi"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (96, 96))
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(np.zeros((96, 96, 3), dtype=np.uint8))
            writer.release()

            with self.assertRaisesRegex(ValueError, "all black or invalid"):
                read_video_frames(video_path, 6)

    def test_loop_sampling_excludes_terminal_anchor(self):
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "loop.avi"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (96, 96))
            for index in range(9):
                frame = np.full((96, 96, 3), 128, dtype=np.uint8)
                cv2.rectangle(frame, (30 + index, 20), (55 + index, 85), (30, 90, 230), -1)
                writer.write(frame)
            writer.release()

            _, info = read_video_frames(video_path, 4, exclude_terminal=True)

            self.assertTrue(info.loop_terminal_excluded)
            self.assertNotIn(8, info.selected_indices)

    def test_processes_and_stabilizes_synthetic_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            video_path = tmp_path / "motion.avi"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (160, 120))
            self.assertTrue(writer.isOpened())
            for index in range(24):
                frame = np.full((120, 160, 3), 128, dtype=np.uint8)
                x = 35 + index * 2
                cv2.rectangle(frame, (x, 30), (x + 34, 105), (20, 80, 220), -1)
                writer.write(frame)
            writer.release()

            job_dir = tmp_path / "job"
            job_dir.mkdir()
            source, export = process_video(video_path, job_dir, frame_count=16, columns=4, cell_size=128)

            self.assertEqual(source.source_frames, 24)
            self.assertEqual(export.frame_count, 16)
            self.assertEqual(export.rows, 4)
            self.assertTrue((job_dir / "sprite_sheet.png").is_file())
            self.assertTrue((job_dir / "animation.webp").is_file())
            with Image.open(job_dir / "sprite_sheet.png") as sheet:
                self.assertEqual(sheet.size, (512, 512))
            frames = sorted((job_dir / "frames").glob("*.png"))
            self.assertEqual(len(frames), 16)
            frame_bottoms = []
            for frame_path in frames:
                with Image.open(frame_path) as opened:
                    alpha = np.asarray(opened.convert("RGBA"))[:, :, 3]
                ys, xs = np.where(alpha > 12)
                self.assertLess(abs(float(xs.mean()) - 63.5), 2.0)
                frame_bottoms.append(int(ys.max()))
            self.assertGreaterEqual(min(frame_bottoms), 113)
            self.assertLessEqual(max(frame_bottoms) - min(frame_bottoms), 4)

            masters = sorted((job_dir / "master_frames").glob("*.png"))
            self.assertEqual(len(masters), 16)
            before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in masters}
            curation = load_curation(job_dir)
            reordered = list(reversed(curation))
            reordered[1]["enabled"] = False
            saved = save_curation(job_dir, reordered)
            rebuilt = rebuild_exports(job_dir, saved, columns=3, fps=10)

            self.assertEqual(rebuilt.frame_count, 15)
            self.assertEqual(load_curation(job_dir), saved)
            after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in masters}
            self.assertEqual(before, after)
            sheet_before_failure = hashlib.sha256((job_dir / "sprite_sheet.png").read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                rebuild_exports(
                    job_dir,
                    [item | {"enabled": False} for item in saved],
                    columns=4,
                    fps=12,
                )
            self.assertEqual(sheet_before_failure, hashlib.sha256((job_dir / "sprite_sheet.png").read_bytes()).hexdigest())
            reset = reset_curation(job_dir)
            self.assertEqual([item["item_id"] for item in reset], [f"frame_{index:03d}" for index in range(16)])
            self.assertTrue(all(item["enabled"] for item in reset))

    def test_high_resolution_masters_are_independent_from_export_size(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            video_path = tmp_path / "motion.avi"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (192, 192))
            for index in range(12):
                frame = np.full((192, 192, 3), 128, dtype=np.uint8)
                cv2.rectangle(frame, (70, 30), (120, 170), (20, 80, 220), -1)
                writer.write(frame)
            writer.release()
            job_dir = tmp_path / "job"
            job_dir.mkdir()

            _, export = process_video(
                video_path, job_dir, frame_count=6, cell_size=64, master_size=256, downscale_mode="crisp"
            )

            master = job_dir / "master_frames" / "frame_000.png"
            before = hashlib.sha256(master.read_bytes()).hexdigest()
            with Image.open(master) as opened:
                self.assertEqual(opened.size, (256, 256))
            with Image.open(job_dir / "frames" / "frame_000.png") as opened:
                self.assertEqual(opened.size, (64, 64))
            rebuilt = rebuild_exports(
                job_dir, load_curation(job_dir), columns=3, fps=12, cell_size=128, downscale_mode="smooth"
            )
            self.assertEqual(rebuilt.cell_size, 128)
            self.assertEqual(before, hashlib.sha256(master.read_bytes()).hexdigest())

    def test_alpha_safe_downscale_does_not_create_dark_transparent_edges(self):
        source = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        source.paste((255, 40, 20, 255), (16, 16, 48, 48))
        resized = resize_export_frame(source, 32, "crisp")
        pixels = np.asarray(resized)
        transparent = pixels[:, :, 3] == 0
        self.assertTrue(np.all(pixels[:, :, :3][transparent] == 0))

    def test_curation_allows_duplicate_sources_but_rejects_missing_originals_or_duplicate_items(self):
        with tempfile.TemporaryDirectory() as directory:
            job_dir = Path(directory)
            master_dir = job_dir / "master_frames"
            master_dir.mkdir()
            for index in range(2):
                Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(master_dir / f"frame_{index:03d}.png")
            with self.assertRaises(ValueError):
                save_curation(job_dir, [{"frame_id": "frame_000", "enabled": True}])
            with self.assertRaises(ValueError):
                save_curation(job_dir, [
                    {"item_id": "same", "source_id": "frame_000", "enabled": True},
                    {"item_id": "same", "source_id": "frame_001", "enabled": False},
                ])
            duplicated = save_curation(job_dir, [
                {"item_id": "frame_000", "source_id": "frame_000", "enabled": True},
                {"item_id": "item_copy", "source_id": "frame_000", "enabled": True},
                {"item_id": "frame_001", "source_id": "frame_001", "enabled": True},
            ])
            self.assertEqual([item["source_id"] for item in duplicated], ["frame_000", "frame_000", "frame_001"])

    def test_generated_frame_is_inserted_and_reset_removes_sequence_insert(self):
        with tempfile.TemporaryDirectory() as directory:
            job_dir = Path(directory)
            master_dir = job_dir / "master_frames"
            master_dir.mkdir()
            for index in range(2):
                Image.new("RGBA", (16, 16), (index * 100, 20, 30, 255)).save(master_dir / f"frame_{index:03d}.png")
            midpoint = job_dir / "midpoint.png"
            Image.new("RGB", (32, 32), (50, 60, 70)).save(midpoint)
            curation, source = add_generated_frame(job_dir, midpoint, "frame_000", background_mode="none")
            self.assertEqual(len(curation), 3)
            self.assertEqual(curation[1]["source_id"], source["source_id"])
            duplicated = list(curation)
            duplicated.insert(2, {"item_id": "item_copy", "source_id": source["source_id"], "enabled": True})
            rebuilt = rebuild_exports(job_dir, duplicated, columns=4, fps=12)
            self.assertEqual(rebuilt.frame_count, 4)
            reset = reset_curation(job_dir)
            self.assertEqual([item["source_id"] for item in reset], ["frame_000", "frame_001"])
            self.assertTrue((job_dir / source["url"]).is_file())

    def test_multiple_generated_frames_are_inserted_in_order(self):
        with tempfile.TemporaryDirectory() as directory:
            job_dir = Path(directory)
            master_dir = job_dir / "master_frames"
            master_dir.mkdir()
            for index in range(2):
                Image.new("RGBA", (16, 16), (index * 100, 20, 30, 255)).save(master_dir / f"frame_{index:03d}.png")
            generated = []
            for index in range(3):
                path = job_dir / f"midpoint_{index}.png"
                Image.new("RGB", (32, 32), (20 + index * 30, 60, 70)).save(path)
                generated.append(path)
            curation, sources = add_generated_frames(job_dir, generated, "frame_000", background_mode="none")
            self.assertEqual(len(sources), 3)
            self.assertEqual([item["source_id"] for item in curation[1:4]], [source["source_id"] for source in sources])
            self.assertEqual(curation[4]["source_id"], "frame_001")

    def test_legacy_export_frames_are_migrated_to_master_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            job_dir = Path(directory)
            legacy = job_dir / "frames"
            legacy.mkdir()
            for index in range(3):
                Image.new("RGBA", (8, 8), (index * 20, 0, 0, 255)).save(legacy / f"frame_{index:03d}.png")
            curation = load_curation(job_dir)
            self.assertEqual(len(curation), 3)
            self.assertEqual(len(list((job_dir / "master_frames").glob("*.png"))), 3)

    def test_parallel_curation_reads_do_not_share_a_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            job_dir = Path(directory)
            master_dir = job_dir / "master_frames"
            master_dir.mkdir()
            for index in range(3):
                Image.new("RGBA", (8, 8), (index * 40, 0, 0, 255)).save(master_dir / f"frame_{index:03d}.png")

            with ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(lambda _: load_curation(job_dir), range(32)))

            self.assertTrue(all(len(result) == 3 for result in results))
            self.assertFalse(list(job_dir.glob(".*.tmp")))


if __name__ == "__main__":
    unittest.main()
