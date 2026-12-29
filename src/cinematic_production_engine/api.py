"""Map a bounded prompt and solver samples to a scheduled camera."""

from fractions import Fraction

import numpy as np

from .timeline import Timeline, sync_cues


def _doc(kind, **fields):
    return {"kind": kind, "version": "1.0.0", **fields}


def plan(prompt, framing="normal"):
    """Select the released sandbox scene from a bilingual cue and preserve the text."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonempty")
    if not any(cue in prompt.lower() for cue in ("翻滚", "翻覆", "rollover")):
        raise ValueError("supported template requires a rollover cue")
    if framing not in {"normal", "wide", "tight"}:
        raise ValueError("framing must be normal, wide or tight")
    shot = _doc(
        "ShotSpec",
        id="shot-01",
        start_frame=0,
        end_frame_exclusive=96,
        instance_ids=["car-a", "car-b"],
        framing=framing,
        shutter_s=1 / 96,
    )
    return {
        "project": _doc(
            "ProjectSpec",
            id="cpu-rollover",
            prompt=prompt,
            clocks={
                "physics_hz": 1200,
                "condition_hz": 120,
                "generation_fps": 24,
                "output_fps": 24,
            },
            duration_s=4,
        ),
        "story": _doc(
            "StorySpec",
            id="story-01",
            project_id="cpu-rollover",
            beats=["parallel motion", "contact", "separation and rollover"],
            shot_ids=[shot["id"]],
            planner="template-v1",
        ),
        "shot": shot,
    }


def camera_states(project, shot, states, width=640, height=360):
    """Track the first vehicle. Use world-to-CV extrinsics and positive view depth."""
    if width < 2 or height < 2 or width % 2 or height % 2:
        raise ValueError("image dimensions must be positive even integers")
    fps = project["clocks"]["output_fps"]
    if shot["start_frame"] != 0:
        raise ValueError("this camera SDK expects a shot-local start_frame of zero")
    timeline = Timeline(
        [
            {
                "name": shot["id"],
                "start": shot["start_frame"],
                "end_exclusive": shot["end_frame_exclusive"],
                "physics_in": 0,
                "physics_out": project["duration_s"],
            }
        ],
        fps,
    )
    rate = project["clocks"]["condition_hz"]
    positions = np.array([row["instances"][0]["position_m"] for row in states])
    if len(positions) != rate * project["duration_s"] or positions.shape[1:] != (3,):
        raise ValueError("expected complete, condition-clock scene samples")
    offset = np.array([-6.5, -9, 4.5])
    focal_scale = {"tight": 4.9, "normal": 0.77, "wide": 0.55}[shot["framing"]]
    result = []
    for frame in range(timeline.frame_count):
        time = timeline.source_time(frame)
        index = time * rate
        if index.denominator != 1:
            raise ValueError(
                "camera timeline must align with the condition sample clock"
            )
        center = positions[int(index)].copy()
        center[2] = 0.65
        eye = center + offset
        forward = -offset / np.linalg.norm(offset)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rotation = np.array([right, down, forward])
        focal = width * focal_scale
        result.append(
            _doc(
                "CameraState",
                shot_id=shot["id"],
                frame=frame,
                t_s=float(time),
                width=width,
                height=height,
                intrinsics_px=[
                    [focal, 0, (width - 1) / 2],
                    [0, focal, (height - 1) / 2],
                    [0, 0, 1],
                ],
                world_to_camera=np.column_stack((rotation, -rotation @ eye)).tolist(),
                shutter_s=shot["shutter_s"],
            )
        )
    return result


def conform_audio_events(project, shot, events, sample_rate=48000):
    """Return picture and audio sample offsets for timestamped event markers."""
    fps = project["clocks"]["output_fps"]
    timeline = Timeline(
        [
            {
                "name": shot["id"],
                "start": shot["start_frame"],
                "end_exclusive": shot["end_frame_exclusive"],
                "physics_in": 0,
                "physics_out": project["duration_s"],
            }
        ],
        Fraction(fps),
    )
    return sync_cues(
        timeline, [{**row, "physics_s": row["t_s"]} for row in events], sample_rate
    )


def run(data, out):
    result = plan(data["prompt"], data.get("framing", "normal"))
    if "states" in data:
        result["cameras"] = camera_states(
            result["project"],
            result["shot"],
            data["states"],
            data.get("width", 640),
            data.get("height", 360),
        )
    return result
