"""Conform camera receipts and sound cues to a monotonic picture clock."""

from bisect import bisect_right
from fractions import Fraction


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
        return self._interpolate(
            Fraction(str(frame)), self.frame_edges, self.physics_edges
        )

    def picture_frame(self, source_seconds):
        return self._interpolate(
            Fraction(str(source_seconds)), self.physics_edges, self.frame_edges
        )

    def shot(self, frame):
        if type(frame) is not int or not 0 <= frame < self.frame_count:
            raise ValueError(f"invalid picture frame {frame}")
        return self.cuts[bisect_right(self.frame_edges, frame) - 1]["name"]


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
        rows.append(
            {
                **event,
                "picture_frame": float(frame),
                "picture_seconds": float(seconds),
                "audio_sample": round(seconds * sample_rate),
            }
        )
    return sorted(rows, key=lambda row: row["picture_seconds"])
