import json
from pathlib import Path
import unittest

from layout import safe_distance
from plan import plan

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def historical(name):
    return json.loads((EVIDENCE / f"{name}.json").read_text())


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chase = plan(3, False)
        cls.high = plan(20, True)

    def test_all_trajectories_and_cameras_against_logged_scene(self):
        for name, actual in [("chase", self.chase), ("high", self.high)]:
            with self.subTest(scene=name):
                source = historical(f"{name}-scene")
                self.assertEqual(len(actual["frames"]), 144)
                for frame, old in zip(actual["frames"], source["frames"], strict=True):
                    self.assertEqual(frame["frame"], old["frame"])
                    self.assertAlmostEqual(frame["sec"], old["sec"])
                    for key in ("eye", "target", "lens"):
                        self.assertEqual(frame["rig"][key], tuple(old["rig"][key]) if key != "lens" else old["rig"][key])
                    for car, old_car in zip(frame["cars"], old["cars"], strict=True):
                        for key in ("id", "s", "d", "yaw"):
                            self.assertAlmostEqual(car[key], old_car[key])
                        for value, expected in zip(car["xyz"], old_car["xyz"], strict=True):
                            self.assertAlmostEqual(value, expected)
                        self.assertTrue(all(abs(contact[2]) < 0.001 for contact in old_car["contact"]))
                    self.assertAlmostEqual(frame["separation_m"], old["separation_m"])
                    self.assertGreater(frame["separation_m"], 0.0)

    def test_camera_change_preserves_lead_cars(self):
        for low, high in zip(self.chase["frames"], self.high["frames"], strict=True):
            self.assertEqual(low["cars"], high["cars"][:3])
            self.assertNotEqual(low["rig"]["eye"], high["rig"]["eye"])

    def test_advance_is_monotonic_and_passes_once(self):
        gaps = [frame["gap_m"] for frame in self.chase["frames"]]
        self.assertEqual([i for i, gap in enumerate(gaps) if abs(gap) < 1e-8], [72])
        self.assertEqual([gaps[i] for i in (0, 72, 120, 143)], [-4, 0, 4, 4])
        self.assertTrue(all(right >= left for left, right in zip(gaps, gaps[1:])))

    def test_same_location_cannot_be_marked_separate(self):
        pose = {"xyz": [0, 0, 0], "yaw": 0}
        self.assertLess(safe_distance(pose, pose), 0)

    def test_historical_image_pass_repeat_and_visible_counts(self):
        original, repeat = [historical(name) for name in ("chase-check", "repeat-check")]
        self.assertEqual(original["passes"], repeat["passes"])
        self.assertEqual(original["video_sha256"], repeat["video_sha256"])
        for count in (3, 5, 10, 20):
            check = historical(f"high-{count}-check")
            self.assertEqual(check["frames"], 144)
            self.assertEqual(len(check["min_per_actor"]), count)
            self.assertGreater(min(check["min_per_actor"]), 0)
            self.assertGreater(check["min_edge_margin"], 0)

    def test_invalid_fleet_sizes(self):
        for count, wide in [(2, False), (4, False), (21, True)]:
            with self.assertRaises(ValueError):
                plan(count, wide)
