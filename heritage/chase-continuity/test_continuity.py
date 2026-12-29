import json
import unittest
from copy import deepcopy
from xml.etree import ElementTree

from continuity import DATA, apply_blocking, check, read_script, shooting_sheet


class HistoricalContinuityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shots = apply_blocking(read_script(DATA / "script.txt"), DATA / "blocking.txt")

    def test_matches_all_frozen_shot_records(self):
        frozen = json.loads((DATA / "shots.json").read_text(encoding="utf-8"))
        self.assertEqual(self.shots, frozen)

    def test_matches_frozen_statistics(self):
        summary = check(self.shots)
        frozen = json.loads((DATA / "checks.json").read_text(encoding="utf-8"))
        self.assertEqual({key: frozen[key] for key in summary if key in frozen},
                         {key: value for key, value in summary.items() if key != "method_seconds"})
        self.assertEqual(summary["method_seconds"], {"补拍": 236, "改剪＋合成": 43, "改剪": 21})

    def test_rejects_four_historical_faults(self):
        faults = [
            (19, lambda row: row["before"].update(A="回到红后"), "车辆状态断裂"),
            (30, lambda row: row.update(visible="BD"), "离场车辆 D"),
            (62, lambda row: row.update(start=244), "上一镜出点"),
            (38, lambda row: row.update(prop="原卡又出现在港外"), "红车读卡器"),
        ]
        for shot, change, reason in faults:
            with self.subTest(shot=shot):
                rows = deepcopy(self.shots)
                change(rows[shot - 1])
                with self.assertRaisesRegex(ValueError, reason):
                    check(rows)

    def test_rejects_semantically_wrong_but_contiguous_records(self):
        rows = deepcopy(self.shots)
        rows[17]["after"]["A"] = "红后第3"
        rows[18]["before"]["A"] = "红后第3"
        with self.assertRaisesRegex(ValueError, "净超红"):
            check(rows)

    def test_shooting_sheet_and_historical_route_diagrams(self):
        sheet = shooting_sheet(self.shots)
        self.assertEqual(sum(line.startswith("### ") for line in sheet.splitlines()), 75)
        self.assertIn("evidence/19.jpg", sheet)
        self.assertIn("记者持封袋越过舷梯黄线", sheet)
        for slug in ("pass", "rail", "impact", "bridge"):
            diagram = ElementTree.parse(DATA.parent / "maps" / f"{slug}.svg")
            self.assertEqual(diagram.getroot().tag, "{http://www.w3.org/2000/svg}svg")


if __name__ == "__main__":
    unittest.main()
