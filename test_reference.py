import csv
import unittest
from fractions import Fraction

import numpy as np

from reference import DATA, audit_summary, build_timeline, cut_proposals, reconcile, replay, timecode


class ProposalTests(unittest.TestCase):
    def test_aligns_peak_and_preserves_separate_image_proposal(self):
        metrics = np.zeros((32, 3))
        probability = np.zeros(32)
        probability[8] = 0.8
        metrics[10] = (0.3, 0.4, 0.6)
        metrics[23] = (0.5, 0.6, 0.9)
        network, supplemental = cut_proposals(metrics, probability)
        self.assertEqual(network, {10: 0.8})
        self.assertEqual(set(supplemental), {23})
        self.assertEqual(reconcile(network, [10], [23], 32), [0, 23, 32])

    def test_rejects_bad_signal_or_curation(self):
        with self.assertRaises(ValueError):
            cut_proposals(np.zeros((20, 3)), np.zeros(19))
        with self.assertRaises(ValueError):
            cut_proposals(np.full((20, 3), np.nan), np.zeros(20))
        with self.assertRaises(ValueError):
            reconcile({8: 0.3}, [7], [], 20)
        with self.assertRaises(ValueError):
            reconcile({8: 0.3}, [], [20], 20)

    def test_checks_half_open_intervals_and_timecode(self):
        rows = build_timeline([0, 8, 31], [1, 2], Fraction(30), np.zeros(31), {8: 0.9})
        self.assertEqual((rows[0]["out_frame"], rows[1]["in_frame"]), (8, 8))
        self.assertFalse(rows[0]["review"])
        self.assertTrue(rows[1]["review"])
        self.assertEqual(timecode(1799, Fraction(30)), "00:59.967")
        self.assertEqual(timecode(1800, Fraction(30)), "01:00.000")
        with self.assertRaises(ValueError):
            build_timeline([0, 8, 8, 31], [1], Fraction(30), np.zeros(31), {})
        with self.assertRaises(ValueError):
            build_timeline([0, 8, 31], [1, 3], Fraction(30), np.zeros(31), {})


class HistoricalReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.network, cls.extra, cls.rows, cls.metadata = replay()

    def test_replays_frozen_cut_counts_and_rhythm(self):
        counts = audit_summary(self.network, self.extra, self.rows, self.metadata)
        self.assertEqual((counts["network_proposals"], counts["supplemental_proposals"]), (513, 12))
        self.assertEqual((counts["removed"], counts["inserted"], counts["internal_cuts"]), (22, 4, 495))
        self.assertEqual((counts["shots"], counts["scenes"], counts["review_shots"]), (496, 28, 64))
        self.assertEqual((counts["internal_cuts_with_hypit"], counts["end"]), (495, "11:10.333"))
        self.assertEqual(counts["rhythm"]["301–396"],
                         dict(shots=96, seconds=75.667, median_seconds=0.667, under_one_second=68))
        with np.load(DATA / "vault-signals.npz", allow_pickle=False) as signals:
            self.assertEqual(np.count_nonzero(signals["metrics"][:, 0]), 9415)

    def test_audio_visual_notes_match_shot_bounds(self):
        with (DATA / "vault-cues.csv").open(encoding="utf-8", newline="") as handle:
            notes = list(csv.DictReader(handle))
        self.assertEqual(len(notes), 3)
        for row in notes:
            first, last = int(row["first_shot"]), int(row["last_shot"])
            self.assertLessEqual(first, last)
            self.assertEqual(int(row["in_frame"]), self.rows[first - 1]["in_frame"])
            self.assertEqual(int(row["out_frame"]), self.rows[last - 1]["out_frame"])


if __name__ == "__main__":
    unittest.main()
