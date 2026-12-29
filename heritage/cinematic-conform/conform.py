"""Conform camera receipts and sound cues to a monotonic picture clock."""

import argparse
from bisect import bisect_right
from fractions import Fraction
import json
from pathlib import Path


class Timeline:
    """Piecewise linear mapping from zero-based output frames to source seconds."""

    def __init__(self, cuts, fps):
        self.fps = Fraction(fps)
        if not cuts or self.fps <= 0:
            raise ValueError("a nonempty timeline and a positive fps are required")
        self.cuts = cuts
        self.frame_edges = [0]
        self.physics_edges = [Fraction(str(cuts[0]["physics_in"]))]
        for row in cuts:
            end = row["end_exclusive"]
            physics_out = Fraction(str(row["physics_out"]))
            if (
                type(row["start"]) is not int
                or type(end) is not int
                or row["start"] != self.frame_edges[-1]
                or end <= self.frame_edges[-1]
                or Fraction(str(row["physics_in"])) != self.physics_edges[-1]
                or physics_out <= self.physics_edges[-1]
                or not isinstance(row["name"], str)
                or not row["name"]
            ):
                raise ValueError(f"invalid or discontinuous cut {row}")
            self.frame_edges.append(end)
            self.physics_edges.append(physics_out)

    @property
    def frame_count(self):
        return self.frame_edges[-1]

    @staticmethod
    def _interpolate(value, inputs, outputs):
        if not inputs[0] <= value < inputs[-1]:
            raise ValueError(f"{value} outside timeline [{inputs[0]}, {inputs[-1]})")
        index = bisect_right(inputs, value) - 1
        ratio = (value - inputs[index]) / Fraction(inputs[index + 1] - inputs[index])
        return outputs[index] + ratio * (outputs[index + 1] - outputs[index])

    def source_time(self, frame):
        return self._interpolate(Fraction(str(frame)), self.frame_edges, self.physics_edges)

    def picture_frame(self, source_seconds):
        return self._interpolate(
            Fraction(str(source_seconds)), self.physics_edges, self.frame_edges
        )

    def shot(self, frame):
        if type(frame) is not int or not 0 <= frame < self.frame_count:
            raise ValueError(f"invalid picture frame {frame}")
        return self.cuts[bisect_right(self.frame_edges, frame) - 1]["name"]


def camera_markers(timeline, receipts):
    """Retain source camera boundaries even when two shots have the same display label."""
    if len(receipts) != timeline.frame_count:
        raise ValueError("camera receipts must cover the timeline")
    markers = []
    previous = None
    for frame, row in enumerate(receipts):
        if row["frame"] != frame:
            raise ValueError(f"camera receipt out of order at frame {frame}")
        if row["folder"] not in ("master", "additional"):
            raise ValueError(f"unknown camera source {row['folder']}")
        shutter = Fraction(str(row["shutter"]))
        if shutter <= 0:
            raise ValueError(f"invalid shutter at frame {frame}")
        shot = timeline.shot(frame)
        key = (row["folder"], shot, row["camera"], shutter)
        if key != previous:
            layer = {"master": "Cascade", "additional": "Additional"}[row["folder"]]
            markers.append({
                "at": frame,
                "label": row["camera"],
                "camera": f"CAM / {layer} / {shot}",
                "shutter": float(shutter),
            })
        previous = key
    return markers


def sync_cues(timeline, events, sample_rate):
    """Project a cue onto the picture and round its onset to the nearest audio sample."""
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample rate must be a positive integer")
    rows = []
    for event in events:
        if "physics_s" in event:
            frame = timeline.picture_frame(event["physics_s"])
            seconds = frame / timeline.fps
        else:
            seconds = Fraction(str(event["time"]))
            frame = seconds * timeline.fps
            if not 0 <= frame < timeline.frame_count:
                raise ValueError(f"cue outside picture timeline: {event}")
        rows.append({
            **event,
            "picture_frame": float(frame),
            "picture_seconds": float(seconds),
            "audio_sample": round(seconds * sample_rate),
        })
    return sorted(rows, key=lambda row: row["picture_seconds"])


def clip_start_sample(cue, sample_rate):
    """Align a source transient with the picture. ref is relative to source_offset."""
    speed = Fraction(str(cue["speed"]))
    if speed <= 0 or type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("clip speed and sample rate must be positive")
    start = Fraction(str(cue["transient"])) - Fraction(str(cue["ref"])) / speed
    return round(start * sample_rate)


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cuts", type=Path)
    parser.add_argument("--fps", default="24")
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--cues", type=Path)
    parser.add_argument("--clip-cues", type=Path)
    parser.add_argument("--sample-rate", type=int, default=48000)
    args = parser.parse_args()
    try:
        timeline = Timeline(read(args.cuts), args.fps)
        result = {
            "fps": str(timeline.fps),
            "frames": [
                {"frame": frame, "shot": timeline.shot(frame),
                 "source_seconds": float(timeline.source_time(frame))}
                for frame in range(timeline.frame_count)
            ],
        }
        if args.receipts:
            result["markers"] = camera_markers(timeline, read(args.receipts))
        if args.cues:
            result["cues"] = sync_cues(timeline, read(args.cues)["events"], args.sample_rate)
        if args.clip_cues:
            result["clips"] = [
                {**cue, "clip_start_sample": clip_start_sample(cue, args.sample_rate)}
                for cue in read(args.clip_cues)["stems"]
            ]
        if args.cues or args.clip_cues:
            result["sample_rate"] = args.sample_rate
    except (ValueError, ZeroDivisionError, KeyError, TypeError, OSError) as err:
        parser.error(str(err))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
