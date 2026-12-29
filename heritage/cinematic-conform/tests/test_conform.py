from fractions import Fraction
import io
import json
from pathlib import Path
import unittest

from conform import Timeline, camera_markers, clip_start_sample, sync_cues
from replay import read_frames, replay_frames

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def historical(name):
    return json.loads((EVIDENCE / f"{name}.json").read_text())


class ConformTests(unittest.TestCase):
    def setUp(self):
        self.timeline = Timeline(historical("harbor-cuts"), 24)

    def test_piecewise_clock_round_trips_every_picture_frame(self):
        clock = self.timeline
        self.assertEqual(clock.frame_count, 480)
        self.assertEqual(clock.source_time(0), Fraction("-4.35"))
        self.assertEqual(clock.source_time(393), Fraction("6.476"))
        self.assertEqual(clock.shot(393), "rush")
        for frame in range(clock.frame_count):
            self.assertEqual(clock.picture_frame(clock.source_time(frame)), frame)
        with self.assertRaises(ValueError):
            clock.source_time(480)
        with self.assertRaises(ValueError):
            clock.picture_frame("9.13")

    def test_rejects_discontinuous_source_clock(self):
        cuts = historical("harbor-cuts")
        cuts[1]["physics_in"] = -3.0
        with self.assertRaises(ValueError):
            Timeline(cuts, 24)

    def test_camera_markers_match_reopened_blender_manifest(self):
        rows = historical("harbor-camera-receipts")
        markers = camera_markers(self.timeline, rows)
        old = historical("harbor-camera-audit")
        self.assertEqual(markers, old["cuts"])
        self.assertEqual(len(markers), 23)
        observed = [markers[0]["at"]]
        for left, right in zip(rows, rows[1:]):
            if left["camera"] != right["camera"]:
                observed.append(right["frame"])
        self.assertEqual(observed[1:], historical("harbor-decoder")["cut_frames"])

    def test_rejects_incomplete_camera_receipts(self):
        rows = historical("harbor-camera-receipts")
        del rows[100]
        with self.assertRaises(ValueError):
            camera_markers(self.timeline, rows)

    def test_all_contact_cues_match_capture_after_rounding(self):
        sheet = historical("harbor-cues")
        mapped = sync_cues(self.timeline, sheet["events"], 48000)
        self.assertEqual(len(mapped), 62)
        physics = [event for event in mapped if "physics_s" in event]
        self.assertEqual(len(physics), 24)
        for event in physics:
            self.assertLessEqual(abs(event["picture_seconds"] - event["time"]), 0.000005001)
            self.assertLessEqual(abs(event["audio_sample"] - event["picture_seconds"] * 48000), 0.500001)

    def test_clip_starts_preserve_transient_time_to_half_a_sample(self):
        audio = historical("harbor-audio-alignment")
        self.assertEqual(audio["rate"] * 20, audio["samples"])
        self.assertGreater(len(audio["stems"]), 9)
        for cue in audio["stems"]:
            start = clip_start_sample(cue, audio["rate"])
            anchor = start + cue["ref"] / cue["speed"] * audio["rate"]
            self.assertAlmostEqual(anchor, cue["transient"] * audio["rate"], delta=0.500001)


class ReplayTests(unittest.TestCase):
    def test_exact_hold_preserves_last_exposure(self):
        frames = list(replay_frames(range(96), hold=4))
        self.assertEqual(len(frames), 384)
        self.assertEqual(frames[:5], [0, 0, 0, 0, 1])
        self.assertEqual(frames[-4:], [95] * 4)

    def test_native_master_and_decimated_picture_match_historical_counts(self):
        audit = historical("parallax-media")
        source = range(audit["distinct_exposures"])
        self.assertEqual(len(list(replay_frames(source))), audit["slow_decoded_equal"])
        decimated = list(replay_frames(source, stride=5))
        self.assertEqual(len(decimated), audit["matched_frames"])
        self.assertEqual(decimated[-1], 685)

    def test_account_for_intentional_final_hold_in_half_speed_comparison(self):
        review = historical("harbor-half-speed")
        exposures = review["source_frames"]
        replay = exposures[:-1] + exposures[-1:] * review["last_hold_frames"]
        self.assertEqual(len(replay) / review["playback_fps"], review["seconds"])
        self.assertEqual(replay[-19:], [460] * 19)

    def test_partial_raw_frame_is_an_error(self):
        self.assertEqual(list(read_frames(io.BytesIO(b"abcdef"), 3)), [b"abc", b"def"])
        with self.assertRaises(ValueError):
            list(read_frames(io.BytesIO(b"abcde"), 3))


if __name__ == "__main__":
    unittest.main()
