"""Emit the coastal convoy's actor and camera schedule without opening a renderer."""

import argparse
import json
from itertools import combinations

from layout import FPS, H, LANE, N, PALETTE, W, metadata, rig, route, safe_distance, schedule, yaw


def plan(count, wide):
    if not 3 <= count <= (len(PALETTE) if wide else 3):
        raise ValueError("choose 3 cars for chase or 3–20 for the high camera")
    fleet = [metadata(index) for index in range(count)]
    frames = []
    for index in range(N):
        actors = []
        for offset, actor in enumerate(fleet):
            position = schedule(index, offset)
            lane_offset = actor["lane"] * LANE
            actors.append({
                "id": actor["id"],
                "s": position,
                "d": lane_offset,
                "xyz": route(position, lane_offset),
                "yaw": yaw(position),
            })
        separation = min(safe_distance(a, b) for a, b in combinations(actors, 2))
        frames.append({
            "frame": index,
            "sec": index / FPS,
            "rig": rig(index, wide),
            "cars": actors,
            "gap_m": actors[0]["s"] - actors[1]["s"],
            "separation_m": separation,
        })
    return {"fps": FPS, "size_px": [W, H], "fleet": fleet, "frames": frames}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    try:
        result = plan(args.count, args.wide)
    except ValueError as err:
        parser.error(str(err))
    print(json.dumps(result, ensure_ascii=False))
