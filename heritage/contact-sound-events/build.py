from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
RATE = 48_000
DURATION = 64.0
PHYSICS_RATE = 120.0
CRASH_FIRST_120HZ = 6_098
CRASH_END_120HZ = 6_655
CRASH_PLAYBACK_FPS = 24
def sample_curve(values: np.ndarray, times: np.ndarray) -> list[float]:
    source_times = np.arange(len(values), dtype=np.float64) / PHYSICS_RATE
    return np.interp(times, source_times, values).round(6).tolist()


def runs(mask: np.ndarray, *, minimum: float, merge: float = 0.25) -> list[tuple[float, float]]:
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []
    result: list[tuple[float, float]] = []
    start = previous = int(indices[0])
    merge_frames = round(merge * PHYSICS_RATE)
    for index in indices[1:]:
        current = int(index)
        if current - previous > merge_frames:
            if (previous - start + 1) / PHYSICS_RATE >= minimum:
                result.append((start / PHYSICS_RATE, (previous + 1) / PHYSICS_RATE))
            start = current
        previous = current
    if (previous - start + 1) / PHYSICS_RATE >= minimum:
        result.append((start / PHYSICS_RATE, (previous + 1) / PHYSICS_RATE))
    return result


def spaced_peaks(values: np.ndarray, count: int, gap_seconds: float, threshold: float) -> list[int]:
    gap = round(gap_seconds * PHYSICS_RATE)
    candidates = np.flatnonzero(
        (values >= np.roll(values, 1))
        & (values > np.roll(values, -1))
        & (values >= threshold)
    )
    selected: list[int] = []
    for index in sorted(candidates.tolist(), key=lambda item: float(values[item]), reverse=True):
        if all(abs(index - previous) >= gap for previous in selected):
            selected.append(index)
            if len(selected) == count:
                break
    return sorted(selected)


def participant_index(value: object) -> int | None:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str):
        lowered = value.lower()
        names = {"gold": 0, "yellow": 0, "blue": 1, "vault": 2, "safe": 2}
        if lowered in names:
            return names[lowered]
        digits = "".join(character for character in lowered if character.isdigit())
        if digits and any(token in lowered for token in ("police", "cop", "car")):
            return 3 + int(digits)
    return None


def collision_receipt(raw: object, state: np.ndarray) -> list[dict]:
    source = raw if isinstance(raw, list) else raw.get("events", []) if isinstance(raw, dict) else []
    result = []
    for item in source:
        if not isinstance(item, dict):
            continue
        time_value = item.get("t", item.get("time", item.get("seconds")))
        if time_value is None:
            continue
        time_value = float(time_value)
        if not 0.15 <= time_value < DURATION - 0.05:
            continue
        pair = item.get("bodies", item.get("pair", []))
        if not isinstance(pair, (list, tuple)):
            pair = []
        first = participant_index(item.get("a", pair[0] if len(pair) > 0 else None))
        second = participant_index(item.get("b", pair[1] if len(pair) > 1 else None))
        impulse_value = item.get("impulse", item.get("impulse_ns", item.get("magnitude", 0.0)))
        if isinstance(impulse_value, (list, tuple)):
            impulse = float(np.linalg.norm(np.asarray(impulse_value, dtype=np.float64)))
        else:
            impulse = float(impulse_value or 0.0)
        point = item.get("point", item.get("position", item.get("world_point", [0.0, 0.0, 0.0])))
        result.append({"t": time_value, "a": first, "b": second, "impulse": impulse, "point": point})
    if not result:
        damage = state[:, :, 8]
        increases = np.maximum(0.0, np.diff(damage, axis=0, prepend=damage[:1]))
        strength = increases.max(axis=1)
        for index in spaced_peaks(strength, 8, 0.8, max(0.015, float(np.percentile(strength, 99.2)))):
            body = int(np.argmax(increases[index]))
            result.append({"t": index / PHYSICS_RATE, "a": body, "b": None, "impulse": float(strength[index] * 80_000), "point": state[index, body, :3].tolist()})
    result.sort(key=lambda item: (item["t"], -item["impulse"]))
    deduplicated = []
    for item in result:
        same_pair = None
        item_pair = {item.get("a"), item.get("b")}
        for index in range(len(deduplicated) - 1, -1, -1):
            previous = deduplicated[index]
            if item["t"] - previous["t"] >= 0.16:
                break
            if {previous.get("a"), previous.get("b")} == item_pair:
                same_pair = index
                break
        if same_pair is None:
            deduplicated.append(item)
        elif item["impulse"] > deduplicated[same_pair]["impulse"]:
            deduplicated[same_pair] = item
    deduplicated.sort(key=lambda item: (item["t"], -item["impulse"]))
    return deduplicated


def load_impact_events(path: Path) -> list[dict]:
    """Normalize optional breakaway-prop events from the impact pass."""
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        source = raw.get("events", raw.get("impacts", raw.get("items", [])))
    else:
        source = raw
    if not isinstance(source, list):
        raise ValueError(f"impact event list missing: {path}")
    normalized = []
    for index, item in enumerate(source):
        if not isinstance(item, dict):
            continue
        when = item.get("t", item.get("time", item.get("seconds")))
        if when is None and "frame" in item:
            when = float(item["frame"]) / float(item.get("frame_rate", PHYSICS_RATE))
        if when is None:
            continue
        when = float(when)
        if not 0.0 <= when < DURATION:
            raise ValueError(f"impact outside soundtrack: {index} at {when}")
        raw_kind = str(item.get(
            "kind", item.get("type", item.get("name", item.get("material", "roadside")))
        )).lower()
        raw_material = str(item.get("material", raw_kind)).lower()
        # Ignore configured median props that never received a measured release.
        if raw_kind == "median" and not (item.get("point") and item.get("count", 0) > 0):
            continue
        if "market" in raw_kind:
            kind = "market"
        elif raw_kind == "verge":
            kind = "shelter"
        elif raw_kind == "gate":
            kind = "gate"
        elif any(token in raw_kind for token in (
            "barrier", "barricade", "bollard", "cone", "roadblock", "divider",
            "works", "bypass", "median",
        )):
            kind = "barrier"
        elif any(token in raw_kind for token in ("roll", "roof_ground", "side_ground", "flip")):
            kind = "rollover"
        elif any(token in raw_kind for token in ("window", "glass", "windshield")) or raw_material == "glass":
            kind = "window"
        elif any(token in raw_kind for token in ("door", "panel", "bodywork", "sheet")):
            kind = "door"
        else:
            kind = "barrier" if raw_material == "concrete" else "roadside"
        point = item.get("point", item.get("position", [0.0, 0.0, 0.0]))
        point_x = float(point[0]) if isinstance(point, (list, tuple)) and point else 0.0
        impulse = item.get("impulse", item.get("magnitude", item.get("severity")))
        if impulse is None:
            impulse = max(1.0, float(item.get("count", item.get("pieces", 1))) * 1_100.0)
        if isinstance(impulse, (list, tuple)):
            impulse = float(np.linalg.norm(np.asarray(impulse, dtype=np.float64)))
        normalized.append({
            "id": str(item.get("id", f"impact-{index:03d}")),
            "t": when,
            "end": min(DURATION, float(item.get("end", when + item.get("duration", 1.0)))),
            "kind": kind,
            "impulse": float(impulse or 0.0),
            "pan": float(np.clip(item.get("pan", point_x / 13.0), -0.9, 0.9)),
            "count": max(1, int(item.get("count", item.get("pieces", 1)))),
            "material": raw_material,
            "point": point if isinstance(point, (list, tuple)) else [0.0, 0.0, 0.0],
            "source": item,
        })
    normalized.sort(key=lambda item: (item["t"], item["id"]))
    grouped: list[dict] = []
    for item in normalized:
        if (
            grouped
            and item["material"] == grouped[-1]["material"]
            and item["t"] - grouped[-1]["last_trigger"] <= 0.35
        ):
            target = grouped[-1]
            old_count = target["count"]
            new_count = old_count + item["count"]
            target["pan"] = float(np.clip(
                (target["pan"] * old_count + item["pan"] * item["count"]) / new_count,
                -0.9, 0.9,
            ))
            target["count"] = new_count
            target["impulse"] += item["impulse"]
            target["end"] = max(target["end"], item["end"])
            target["last_trigger"] = item["t"]
            target["source_count"] += 1
            target["source"] = {"first": target["source"]["first"], "last": item["source"]}
        else:
            grouped.append({
                **item,
                "id": f"{item['material']}-{len(grouped):02d}",
                "last_trigger": item["t"],
                "source_count": 1,
                "source": {"first": item["source"], "last": item["source"]},
            })
    return grouped


def analyze_physics(physics_path: Path, events_path: Path) -> tuple[dict, dict]:
    data = np.load(physics_path)
    state = np.asarray(data["state"], dtype=np.float64)
    tension = np.asarray(data["tension"], dtype=np.float64)
    if state.shape[0] != 7_681 or state.ndim != 3 or state.shape[2] < 11:
        raise ValueError(f"state must be [7681,n,>=11], got {state.shape}")
    if state.shape[1] < 4:
        raise ValueError("state must include two tow vehicles, the vault, and police")
    if tension.shape != (7_681, 2):
        raise ValueError(f"tension must be [7681,2], got {tension.shape}")
    if not np.all(np.isfinite(state)) or not np.all(np.isfinite(tension)):
        raise ValueError("physics arrays contain non-finite values")

    raw_events = json.loads(events_path.read_text(encoding="utf-8")) if events_path.is_file() else []
    collisions = collision_receipt(raw_events, state)
    if not collisions:
        raise ValueError("physics contains no collision event or damage increase")
    speed = np.maximum(0.0, state[:, :, 10])
    if np.percentile(speed[:, :2], 90) < 3.0:
        raise ValueError("tow vehicles do not reach chase speed")
    times = np.unique(np.concatenate((
        np.linspace(0.0, DURATION, 129),
        np.asarray([item["t"] for item in collisions], dtype=np.float64),
    )))
    times = np.sort(times[(times >= 0.0) & (times <= DURATION)])
    vault_yaw_rate = np.gradient(np.unwrap(state[:, 2, 3])) * PHYSICS_RATE
    hero_yaw_rate = np.maximum(
        np.abs(np.gradient(np.unwrap(state[:, 0, 3])) * PHYSICS_RATE),
        np.abs(np.gradient(np.unwrap(state[:, 1, 3])) * PHYSICS_RATE),
    )
    # The heavy tow vehicles steer progressively rather than snapping.  A
    # 0.025 rad/s threshold captures the sustained loaded turns while rejecting
    # normal lane keeping.
    drift_ranges = runs(hero_yaw_rate > 0.025, minimum=0.35, merge=0.40)
    swing_ranges = runs(np.abs(vault_yaw_rate) > 0.095, minimum=0.35, merge=0.45)
    tension_signal = np.maximum(tension[:, 0], tension[:, 1])
    tension_threshold = max(float(np.percentile(tension_signal, 82)), 1.0)
    tension_peaks = spaced_peaks(tension_signal, 9, 2.1, tension_threshold)
    if not tension_peaks and float(np.max(tension_signal)) > 1.0:
        tension_peaks = [int(np.argmax(tension_signal))]

    hero_center = state[:, :2, :2].mean(axis=1)
    pass_candidates = []
    for body in range(3, state.shape[1]):
        distance = np.linalg.norm(state[:, body, :2] - hero_center, axis=1)
        for index in spaced_peaks(-distance, 2, 5.0, -18.0):
            if distance[index] <= 18.0:
                pass_candidates.append((index, body, float(distance[index])))
    pass_candidates.sort(key=lambda row: row[0])
    rollover_ranges = []
    for body in range(3, state.shape[1]):
        attitude = np.maximum(np.abs(state[:, body, 4]), np.abs(state[:, body, 5]))
        for start, end in runs(attitude > 0.30, minimum=0.18, merge=0.50):
            first = round(start * PHYSICS_RATE)
            last = min(len(state), round(end * PHYSICS_RATE))
            rollover_ranges.append({
                "body": body,
                "start": round(start, 4),
                "end": round(end, 4),
                "max_attitude_rad": round(float(np.max(attitude[first:last])), 6),
            })

    junction_candidates = []
    for start, end in drift_ranges:
        first = max(0, round(start * PHYSICS_RATE))
        last = min(len(hero_yaw_rate), round(end * PHYSICS_RATE))
        if last <= first:
            continue
        strength = float(np.trapezoid(hero_yaw_rate[first:last], dx=1.0 / PHYSICS_RATE))
        peak_frame = first + int(np.argmax(hero_yaw_rate[first:last]))
        peak_time = peak_frame / PHYSICS_RATE
        # Steering can remain non-zero for an entire city block. The audible
        # loaded corner belongs around the peak slip, with a short approach and
        # a longer exit, rather than a ten-second continuous tyre squeal.
        cue_start = max(start, peak_time - 1.35)
        cue_end = min(end, peak_time + 2.35)
        if cue_end - cue_start < 1.2:
            cue_start = max(start, peak_time - 0.55)
            cue_end = min(end, cue_start + 1.2)
        junction_candidates.append((strength, cue_start, cue_end))
    # The new route has three authored right-angle junctions. Select the three
    # strongest sustained steering episodes, then restore chronological order.
    junction_ranges = sorted(
        [[round(start, 4), round(end, 4), round(strength, 6)]
         for strength, start, end in sorted(junction_candidates, reverse=True)[:3]],
        key=lambda item: item[0],
    )
    analysis = {
        "physics_rate_hz": PHYSICS_RATE,
        "frame_count": int(state.shape[0]),
        "duration_seconds": round((state.shape[0] - 1) / PHYSICS_RATE, 9),
        "body_count": int(state.shape[1]),
        "speed_p90_mps": [round(float(np.percentile(speed[:, body], 90)), 3) for body in range(state.shape[1])],
        "tension_peak_n": [round(float(tension_signal[index]), 3) for index in tension_peaks],
        "tension_peak_seconds": [round(index / PHYSICS_RATE, 4) for index in tension_peaks],
        "drift_ranges": [[round(a, 4), round(b, 4)] for a, b in drift_ranges],
        "junction_ranges": junction_ranges,
        "vault_swing_ranges": [[round(a, 4), round(b, 4)] for a, b in swing_ranges],
        "collision_events": collisions,
        "passbys": [{"t": round(index / PHYSICS_RATE, 4), "body": body, "distance_m": round(distance, 3)} for index, body, distance in pass_candidates],
        "rollover_ranges": rollover_ranges,
    }
    arrays = {"state": state, "tension": tension, "speed": speed, "times": times}
    return analysis, arrays


def local_pan(state: np.ndarray, frame: int, point: object, fallback_body: int | None = None) -> float:
    """Project a world point into the tow pair's instantaneous lateral frame."""
    frame = int(np.clip(frame, 0, len(state) - 1))
    heroes = state[frame, :2, :2]
    centre = heroes.mean(axis=0)
    lateral = heroes[1] - heroes[0]
    norm = float(np.linalg.norm(lateral))
    if norm < 0.25:
        yaw = float(np.mean(state[frame, :2, 3]))
        lateral = np.array((math.cos(yaw), -math.sin(yaw)), dtype=np.float64)
    else:
        lateral = lateral / norm
    if isinstance(point, (list, tuple, np.ndarray)) and len(point) >= 2:
        position = np.asarray(point[:2], dtype=np.float64)
        if not np.all(np.isfinite(position)) or np.linalg.norm(position) < 1.0e-5:
            position = None
    else:
        position = None
    if position is None and fallback_body is not None and 0 <= fallback_body < state.shape[1]:
        position = state[frame, fallback_body, :2]
    if position is None:
        return 0.0
    return float(np.clip(np.dot(position - centre, lateral) / 11.0, -0.86, 0.86))


def build_timeline(analysis: dict, arrays: dict) -> dict:
    state, tension, speed, times = arrays["state"], arrays["tension"], arrays["speed"], arrays["times"]
    events: list[dict] = [
        {"id": "continuous-city", "kind": "city_ambience", "start": 0.0, "end": DURATION, "gain_db": -14.5},
    ]
    turn_starts = [float(item[0]) for item in analysis["vault_swing_ranges"]]
    for body, name, character, gain in ((0, "gold", "yellow", -6.7), (1, "blue", "blue", -7.1)):
        speed_curve = np.asarray(sample_curve(speed[:, body], times))
        base = np.clip(48.0 + speed_curve * (2.25 if body == 0 else 2.08), 52.0, 129.0)
        presence = np.clip(0.24 + speed_curve / 34.0, 0.24, 1.0)
        separation = np.linalg.norm(state[:, 1, :2] - state[:, 0, :2], axis=1)
        signed_separation = separation * (-1.0 if body == 0 else 1.0)
        pan = np.clip(np.asarray(sample_curve(signed_separation / 7.2, times)), -0.62, 0.62)
        shifts = [
            {"time": value + body * 0.11, "kind": "down", "amount": 0.15 + (index % 3) * 0.025}
            for index, value in enumerate(turn_starts)
            if 2.0 < value < 62.0
        ]
        shifts.extend([
            {"time": 8.15 + body * 0.09, "kind": "up", "amount": 0.12},
            {"time": 13.10 + body * 0.12, "kind": "up", "amount": 0.10},
            {"time": 47.20 + body * 0.10, "kind": "up", "amount": 0.13},
        ])
        events.append({
            "id": f"{name}-engine", "kind": "engine", "start": 0.0, "end": DURATION,
            "gain_db": gain, "character": character, "key_times": times.tolist(),
            "base_hz": base.round(5).tolist(), "presence": presence.round(5).tolist(),
            "pan": pan.round(5).tolist(), "shift_times": sorted(shifts, key=lambda item: item["time"]),
        })
    vault_speed = speed[:, 2]
    relative_vault_x = state[:, 2, 0] - state[:, :2, 0].mean(axis=1)
    events.append({
        "id": "physical-vault-and-cables", "kind": "tow_system", "start": 0.0, "end": DURATION,
        "gain_db": -12.1, "key_times": times.tolist(),
        "speed": np.clip(np.asarray(sample_curve(vault_speed / 30.0, times)), 0.18, 1.15).round(5).tolist(),
        "pan": np.clip(np.asarray(sample_curve(relative_vault_x / 7.0, times)), -0.80, 0.80).round(5).tolist(),
    })
    events.append({"id": "wet-road-speed", "kind": "wet_spray", "start": 0.20, "end": 63.1, "gain_db": -15.0, "pan": [-0.35, 0.34]})

    for number, when in enumerate(analysis["tension_peak_seconds"]):
        if when < 0.1 or when > 63.0:
            continue
        index = min(len(tension) - 1, round(when * PHYSICS_RATE))
        ratio = float(np.max(tension[index]) / max(np.percentile(tension, 98), 1.0))
        events.append({
            "id": f"cable-load-{number:02d}", "kind": "cable_strain", "start": when,
            "gain_db": -5.0 + min(ratio, 1.3) * 2.0, "pan": float(np.clip(relative_vault_x[index] / 8.0, -0.75, 0.75)),
            "size": float(np.clip(0.45 + ratio * 0.45, 0.45, 1.0)),
        })

    junction_windows = [(float(item[0]), float(item[1])) for item in analysis["junction_ranges"]]
    for number, (start, end, integrated_yaw) in enumerate(analysis["junction_ranges"]):
        events.append({
            "id": f"physical-junction-{number:02d}", "kind": "junction_turn",
            "start": max(0.0, float(start) - 0.12), "end": min(float(end) + 0.32, DURATION),
            "gain_db": -5.6, "pan": [-0.68, 0.62],
            "strength": float(np.clip(float(integrated_yaw) / 1.5, 0.45, 1.0)),
        })
    remaining_drifts = [
        pair for pair in analysis["drift_ranges"]
        if not any(min(float(pair[1]), end) - max(float(pair[0]), start) > 0.20
                   for start, end in junction_windows)
    ]
    for number, (start, end) in enumerate(remaining_drifts[:4]):
        events.append({
            "id": f"physical-drift-{number:02d}", "kind": "tire_drift", "start": start,
            "end": min(end + 0.18, DURATION), "gain_db": -8.0, "pan": [-0.62, 0.56],
        })
    collision_times_for_swings = [float(item["t"]) for item in analysis["collision_events"]]
    selected_swings = [
        (number, pair)
        for number, pair in enumerate(analysis["vault_swing_ranges"])
        if number in (0, 1, 4, 5, 6)
        or any(pair[0] - 0.2 <= when <= pair[1] + 0.9 for when in collision_times_for_swings)
    ]
    for number, (start, end) in selected_swings:
        if end - start < 0.40:
            continue
        events.append({
            "id": f"physical-vault-swing-{number:02d}", "kind": "mass_swing", "start": start,
            "end": min(end + 0.18, DURATION), "gain_db": -4.5, "pan": [-0.82, 0.84],
            "texture": number % 3,
        })

    police_speed = speed[:, 3:].max(axis=1)
    moving = np.flatnonzero(police_speed > 4.0)
    siren_start = max(0.5, moving[0] / PHYSICS_RATE) if moving.size else 5.0
    siren_end = min(61.5, moving[-1] / PHYSICS_RATE) if moving.size else 59.0
    activity = []
    cursor = siren_start
    while cursor + 0.8 < siren_end:
        activity.append([round(cursor, 3), round(min(cursor + 1.15, siren_end), 3)])
        cursor += 3.9
    events.append({
        "id": "physical-police-sirens", "kind": "siren", "start": siren_start, "end": siren_end,
        "gain_db": -20.5, "tone": 1, "pan_times": [siren_start, (siren_start + siren_end) / 2, siren_end],
        "pan": [-0.68, 0.38, -0.50], "presence_times": [siren_start, (siren_start + siren_end) / 2, siren_end],
        "presence": [0.08, 0.42, 0.04], "activity_windows": activity,
    })
    distant_activity = [
        [round(max(siren_start, first + 1.85), 3), round(min(siren_end, last + 2.15), 3)]
        for first, last in activity
        if max(siren_start, first + 1.85) < min(siren_end, last + 2.15)
    ]
    events.append({
        "id": "physical-police-sirens-distant", "kind": "siren", "start": siren_start, "end": siren_end,
        "gain_db": -26.0, "tone": 0, "pan_times": [siren_start, (siren_start + siren_end) / 2, siren_end],
        "pan": [0.58, -0.30, 0.46], "presence_times": [siren_start, (siren_start + siren_end) / 2, siren_end],
        "presence": [0.10, 0.30, 0.06], "activity_windows": distant_activity,
    })
    passby_groups: list[list[dict]] = []
    for item in analysis["passbys"]:
        if passby_groups and float(item["t"]) - float(passby_groups[-1][-1]["t"]) <= 0.62:
            passby_groups[-1].append(item)
        else:
            passby_groups.append([item])
    for number, group in enumerate(passby_groups[:6]):
        when = float(np.mean([float(item["t"]) for item in group]))
        start, end = max(0.0, when - 0.75), min(DURATION, when + 0.75)
        events.append({
            "id": f"physical-passby-{number:02d}", "kind": "vehicle_passby", "start": start,
            "end": end, "closest": when, "gain_db": -6.0, "count": len(group), "character": number % 3,
            "pan": [-0.92, 0.92] if number % 2 == 0 else [0.92, -0.92],
        })

    collision_events = analysis["collision_events"]
    tow_contacts = []
    external_contacts = []
    for item in collision_events:
        participants = {item.get("a"), item.get("b")}
        if 2 in participants and participants.issubset({0, 1, 2, None}):
            tow_contacts.append(item)
        else:
            external_contacts.append(item)
    tow_groups: list[list[dict]] = []
    for item in tow_contacts:
        if tow_groups and float(item["t"]) - float(tow_groups[-1][-1]["t"]) <= 2.0:
            tow_groups[-1].append(item)
        else:
            tow_groups.append([item])
    # A sustained truck-to-vault rub can emit many MuJoCo contact records. One
    # strongest cue per turn is enough. External vehicle contacts stay distinct.
    representative_tow = [
        max(group, key=lambda item: float(item.get("impulse", 0.0)))
        for group in tow_groups
    ]
    candidate_collisions = external_contacts + representative_tow
    ranked_collisions = sorted(
        candidate_collisions,
        key=lambda item: (
            2 in {item.get("a"), item.get("b")},
            float(item.get("impulse", 0.0)),
        ),
        reverse=True,
    )[:18]
    audible_collisions = sorted(ranked_collisions, key=lambda item: float(item["t"]))
    analysis["sounded_collision_events"] = audible_collisions
    max_impulse = max([float(item["impulse"]) for item in audible_collisions] + [1.0])
    crash_times = []
    previous_collision = -10.0
    previous_participants: set[int | None] = set()
    for number, item in enumerate(audible_collisions):
        when = float(item["t"])
        mass = float(np.clip(0.45 + 0.55 * math.sqrt(max(0.0, item["impulse"]) / max_impulse), 0.45, 1.0))
        participants = (item.get("a"), item.get("b"))
        frame = min(len(state) - 1, round(when * PHYSICS_RATE))
        fallback = next((int(value) for value in participants if value is not None), 2)
        pan = local_pan(state, frame, item.get("point"), fallback)
        glass = any(value is not None and int(value) >= 3 for value in participants)
        current_participants = set(participants)
        tow_internal = 2 in current_participants and current_participants.issubset({0, 1, 2, None})
        vault_police = 2 in current_participants and any(
            value is not None and int(value) >= 3 for value in current_participants
        )
        if tow_internal:
            crash_style = "grind"
        elif vault_police:
            crash_style = "vault"
        elif when - previous_collision < 0.35 and current_participants == previous_participants:
            crash_style = "grind"
        elif when - previous_collision < 0.75:
            crash_style = "chain"
        elif 2 in participants:
            crash_style = "vault"
        else:
            crash_style = "crush"
        events.append(
            {"id": f"physical-crash-{number:02d}", "kind": "crash", "start": when, "gain_db": -2.8 + mass,
             "pan": pan, "mass": mass, "glass": glass, "style": crash_style}
        )
        if crash_style == "chain":
            events.extend((
                {"id": f"physical-glass-land-{number:02d}", "kind": "glass_land",
                 "start": min(63.6, when + 0.28), "end": min(64.0, when + 1.02),
                 "gain_db": -9.0, "pan": [max(-1.0, pan - 0.25), min(1.0, pan + 0.25)]},
                {"id": f"physical-debris-{number:02d}", "kind": "debris_field",
                 "start": min(63.5, when + 0.12), "end": min(64.0, when + 1.15),
                 "gain_db": -14.0, "pan": [max(-1.0, pan - 0.3), min(1.0, pan + 0.3)]},
            ))
        elif crash_style in ("vault", "crush"):
            events.extend((
                {"id": f"physical-fold-{number:02d}", "kind": "body_fold", "start": min(63.8, when + 0.09),
                 "gain_db": -6.0, "pan": pan, "size": mass},
                {"id": f"physical-debris-{number:02d}", "kind": "debris_field", "start": min(63.5, when + 0.12),
                 "end": min(64.0, when + 1.65), "gain_db": -10.0,
                 "pan": [max(-1.0, pan - 0.3), min(1.0, pan + 0.3)]},
            ))
        crash_times.append(when)
        previous_collision = when
        previous_participants = current_participants

    sections = [
        (0.0, 8.0, (0.38, 0.60), (82, 98), 0),
        (8.0, 20.0, (0.58, 0.82), (102, 126), 2),
        (20.0, 34.0, (0.78, 1.00), (126, 154), 0),
        (34.0, 47.0, (0.72, 0.94), (118, 150), -2),
        (47.0, 58.0, (0.90, 1.00), (142, 164), 5),
        (58.0, 64.0, (0.74, 0.18), (128, 66), 0),
    ]
    duck_windows = []
    for when in crash_times:
        duck_windows.append({
            "start": max(0.0, when - 0.20), "end": when, "gain_db": -12.0,
            "fade_in": 0.15, "fade_out": 0.008, "stems": ["ambience", "vehicles", "tow", "effects", "score", "h3"],
        })
    return {
        "schema": "switchyard-base-sound-timeline-v1", "title": "双索·十字封锁", "duration_seconds": DURATION,
        "frame_rate": 24, "total_frames": 1536, "sample_rate": RATE, "seed": 271217,
        "mix": {"target_lufs": -16.0, "target_true_peak_dbtp": -1.5, "target_lra_lu": 11.0,
                "cabin_windows": [], "duck_windows": duck_windows},
        "score": {
            "root_midi": 38, "motif_intervals": [0, 3, 7, 5, 10, 7, 3, 5],
            "sections": [{"start": a, "end": b, "energy": list(e), "bpm": list(bpm), "transpose": tr}
                         for a, b, e, bpm, tr in sections],
            "accent_times": sorted(set(round(value, 4) for value in analysis["tension_peak_seconds"] + crash_times)),
        },
        "events": sorted(events, key=lambda event: (float(event["start"]), event["id"])),
    }


def add_switchyard_events(timeline: dict, analysis: dict, arrays: dict, impacts: list[dict]) -> dict:
    """Layer breakaway props and physically observed rollovers over the base chase."""
    events = list(timeline["events"])
    duck_windows = list(timeline["mix"]["duck_windows"])
    impact_max = max([item["impulse"] for item in impacts] + [1.0])
    for number, item in enumerate(impacts):
        when = float(item["t"])
        frame = min(len(arrays["state"]) - 1, round(when * PHYSICS_RATE))
        physical_pan = local_pan(arrays["state"], frame, item.get("point"), 2)
        strength = float(np.clip(
            0.42 + 0.58 * math.sqrt(max(0.0, item["impulse"]) / impact_max),
            0.42, 1.0,
        ))
        common = {
            "id": f"breakaway-{number:03d}-{item['id']}",
            "start": when,
            "pan": physical_pan,
            "strength": strength,
            "count": item["count"],
            "material": item["material"],
            "gain_db": -5.0 + strength * 2.5,
        }
        if item["kind"] == "barrier":
            common["kind"] = "barrier_break"
            if item["material"] == "median": common["gain_db"] -= 6.
        elif item["kind"] == "market":
            common["kind"] = "market_break"
        elif item["kind"] in ("shelter", "gate"):
            common["kind"] = "roadside_break"
        elif item["kind"] == "rollover":
            common.update({"kind": "rollover_ground", "end": min(DURATION, max(when + 0.5, item["end"]))})
        elif item["kind"] == "window":
            common["kind"] = "window_break"
        elif item["kind"] == "door":
            common["kind"] = "door_tear"
        else:
            common["kind"] = "roadside_break"
        events.append(common)
        if item["kind"] in ("shelter", "gate") or "toll" in item["material"]:
            events.append({
                "id": f"breakaway-{number:03d}-{item['id']}-glass",
                "kind": "window_break", "start": min(63.8, when + 0.10),
                "pan": np.clip(physical_pan + 0.12, -1.0, 1.0),
                "strength": strength, "count": max(6, item["count"]),
                "gain_db": -4.5,
            })
        if item["kind"] == "rollover":
            events.extend((
                {
                    "id": f"breakaway-{number:03d}-{item['id']}-window",
                    "kind": "window_break", "start": min(63.8, when + 0.19),
                    "pan": np.clip(physical_pan + 0.15, -1.0, 1.0),
                    "strength": strength, "count": 6, "gain_db": -5.5,
                },
                {
                    "id": f"breakaway-{number:03d}-{item['id']}-door",
                    "kind": "door_tear", "start": min(63.8, when + 0.43),
                    "pan": np.clip(physical_pan - 0.10, -1.0, 1.0),
                    "strength": strength, "count": 1, "gain_db": -5.0,
                },
            ))
        if strength >= 0.70:
            duck_windows.append({
                "start": max(0.0, when - 0.16), "end": when,
                "gain_db": -8.0 - strength * 4.0, "fade_in": 0.11, "fade_out": 0.008,
                "stems": ["ambience", "vehicles", "tow", "effects", "score", "h3"],
            })

    state = arrays["state"]
    explicit_rolls = [item["t"] for item in impacts if item["kind"] == "rollover"]
    for number, rollover in enumerate(analysis["rollover_ranges"]):
        start = float(rollover["start"])
        if any(abs(start - value) < 0.8 for value in explicit_rolls):
            continue
        body = int(rollover["body"])
        frame = min(len(state) - 1, round(start * PHYSICS_RATE))
        pan = float(np.clip(state[frame, body, 0] / 13.0, -0.85, 0.85))
        end = min(DURATION, max(start + 1.0, float(rollover["end"]) + 0.7))
        strength = float(np.clip(rollover["max_attitude_rad"] / math.pi, 0.55, 1.0))
        events.extend((
            {
                "id": f"physical-rollover-{number:02d}", "kind": "rollover_ground",
                "start": start, "end": end, "gain_db": -3.0, "pan": pan, "strength": strength,
            },
            {
                "id": f"physical-roll-window-{number:02d}", "kind": "window_break",
                "start": min(63.8, start + 0.22), "gain_db": -6.0,
                "pan": np.clip(pan + 0.16, -1.0, 1.0), "count": 5, "strength": strength,
            },
            {
                "id": f"physical-roll-door-{number:02d}", "kind": "door_tear",
                "start": min(63.8, start + 0.46), "gain_db": -5.0,
                "pan": np.clip(pan - 0.10, -1.0, 1.0), "strength": strength,
            },
        ))
        duck_windows.append({
            "start": max(0.0, start - 0.18), "end": start,
            "gain_db": -12.0, "fade_in": 0.13, "fade_out": 0.008,
            "stems": ["ambience", "vehicles", "tow", "effects", "score", "h3"],
        })

    # These windows follow the approved 24 fps editorial table. Only the two
    # genuinely high cameras attenuate nearby engines and impacts. Roadside,
    # wheel and fly-by inserts keep the close physical perspective.
    for begin, end, db in [(26.792, 28.708, -5.8), (41.667, 43.500, -10.5),
                           (44.000, 45.750, -5.0)]:
        duck_windows.append({
            "start": begin, "end": end, "gain_db": db,
            "fade_in": .19, "fade_out": .19,
            "stems": ["tow", "vehicles", "ambience", "effects", "h3"],
        })
    timeline["schema"] = "switchyard-sound-timeline-v1"
    timeline["title"] = "双索·十字封锁"
    timeline["events"] = sorted(events, key=lambda event: (float(event["start"]), event["id"]))
    timeline["mix"]["duck_windows"] = sorted(
        duck_windows, key=lambda event: (float(event["start"]), float(event["end"]))
    )
    return timeline


