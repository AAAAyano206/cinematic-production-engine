"""Compile and check the five-minute second draft of 潮汐线."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
ROLES = {"R": "红车", "B": "蓝车", "Y": "黄车", "G": "灰车", "A": "白条", "D": "双灯"}
FPS = 24
V1_EVIDENCE = (
    "https://github.com/AAAAyano206/epic-scene-replication/tree/main/"
    "research/2026-12-15-continuity/evidence"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_script(path):
    shots = []
    start = 0
    act = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith("# "):
            act = line[2:]
            continue
        fields = line.split("|")
        require(act and len(fields) == 9, f"{path.name}:{number} 场次或字段不完整")
        duration, title, visible, old, method, action, camera, sound, cut = fields
        end = start + int(duration)
        shots.append(dict(n=len(shots) + 1, start=start, end=end, act=act, title=title,
                          visible=visible.replace("—", ""), old=list(map(int, old.split(","))),
                          method=method, action=action, camera=camera, sound=sound, cut=cut))
        start = end
    return shots


def apply_blocking(shots, path):
    moves = {}
    allowed = set(ROLES) | {"C"}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        tag, *fields = line.split()
        shot = int(tag)
        pairs = [entry.split(":", 1) for entry in fields]
        require(all(len(pair) == 2 and pair[1] for pair in pairs),
                f"{path.name}:{number} 占位字段缺少状态")
        updates = dict(pairs)
        require(0 <= shot <= len(shots) and shot not in moves and updates
                and set(updates) <= allowed and len(updates) == len(pairs),
                f"{path.name}:{number} 占位键重复或无效")
        moves[shot] = updates

    require(set(moves.get(0, {})) == allowed, "第 0 行必须登记六车与证物初始状态")
    state = moves[0].copy()
    prop = state.pop("C")
    for row in shots:
        updates = moves.get(row["n"], {}).copy()
        row["before"] = state.copy()
        prop = updates.pop("C", prop)
        state.update(updates)
        row["after"] = state.copy()
        row["prop"] = prop
    return shots


def check(shots):
    require(len(shots) == 75 and shots[0]["start"] == 0 and shots[-1]["end"] == 300,
            "台本须含 75 镜并覆盖 00:00–05:00")
    acts = [row["act"] for i, row in enumerate(shots)
            if i == 0 or row["act"] != shots[i - 1]["act"]]
    require(len(acts) == len(set(acts)) == 7, "七场须各占连续区间")

    methods = Counter()
    seconds = Counter()
    exits = {}
    for n, row in enumerate(shots, 1):
        start, end = row["start"], row["end"]
        require(row["n"] == n and type(start) is int and type(end) is int and start < end,
                f"镜 {n} 编号或时长错误")
        visible = set(row["visible"])
        require(visible <= ROLES.keys() and len(visible) == len(row["visible"]),
                f"镜 {n} 有无效车辆或重复车辆")
        require(set(row["before"]) == set(row["after"]) == ROLES.keys(),
                f"镜 {n} 必须保留六个车辆状态")
        if n > 1:
            preceding = shots[n - 2]
            require(preceding["end"] == start, f"镜 {n} 的入点与上一镜出点不一致")
            require(preceding["after"] == row["before"], f"镜 {n} 切入车辆状态断裂")

        require(row["old"] and all(1 <= ref <= 74 for ref in row["old"]),
                f"镜 {n} 的第一版镜号超出范围")
        require(row["method"] in {"补拍", "改剪＋合成", "改剪"}, f"镜 {n} 的制作方式无效")
        methods[row["method"]] += 1
        seconds[row["method"]] += end - start

        for vehicle in ROLES:
            before, after = row["before"][vehicle], row["after"][vehicle]
            if before.startswith("退出"):
                require(vehicle not in visible and after == before, f"镜 {n} 出现离场车辆 {vehicle}")
            elif after.startswith("退出"):
                exits[vehicle] = n

        if 5 <= n < 68:
            require("红车读卡器" in row["prop"], f"镜 {n} 原卡须在红车读卡器")
        if n >= 70:
            require("记者" in row["prop"], f"镜 {n} 原卡应由记者持有")

    require(exits == {"D": 29, "A": 52, "G": 63}, f"车辆离场节点发生变化 {exits}")
    expected_visible = {
        8: "AD", 14: "YRBAD", 18: "RA", 19: "YRABD", 20: "YRA",
        27: "BD", 28: "BD", 29: "D", 43: "RG", 44: "RG", 45: "BYARG",
        47: "YBA", 49: "BA", 50: "A", 51: "A", 52: "YBA",
        56: "RBYG", 59: "RBYG", 60: "BYG", 61: "RBYG", 62: "RBYG", 67: "RBY",
    }
    for n, vehicles in expected_visible.items():
        require(set(shots[n - 1]["visible"]) == set(vehicles), f"镜 {n} 关键可见车辆发生变化")
    milestones = [
        (18, "A", "净超红"), (19, "A", "橙牌外环"), (22, "D", "跟蓝"),
        (24, "G", "并进红后"), (42, "R", "擦墙"), (43, "R", "反超"),
        (49, "B", "清过"), (61, "G", "尚未转向"), (62, "G", "净空后"),
    ]
    for n, vehicle, marker in milestones:
        require(marker in shots[n - 1]["after"][vehicle], f"镜 {n} 缺少 {vehicle} 的「{marker}」状态")

    dialogue = sum(len(re.findall(r"(红|蓝|黄|灰|父|记者)「([^」]+)」", row["sound"])) for row in shots)
    return dict(shots=len(shots), acts=len(acts), boundaries=len(shots) - 1,
                vehicle_state_pairs=len(ROLES) * (len(shots) - 1), seconds=300, frames=300 * FPS,
                method=dict(methods), method_seconds=dict(seconds), lines=dialogue, exit_shots=exits)


def timecode(seconds):
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


def shooting_sheet(shots):
    lines = [
        "# 《潮汐线》第二稿拍摄台本", "",
        "每秒 24 帧。表中时间为片内分秒，出点不含对应帧。镜号链接指向第一版的审片证据。", "",
    ]
    previous_act = None
    for row in shots:
        if row["act"] != previous_act:
            lines += [f"## {row['act']}", ""]
            previous_act = row["act"]
        references = "、".join(f"[{ref:02}]({V1_EVIDENCE}/{ref:02}.jpg)" for ref in row["old"])
        lines += [
            f"### {row['n']:02}　{timecode(row['start'])}–{timecode(row['end'])}　{row['title']}", "",
            f"**{row['method']}**　第一版对照 {references}", "", row["action"], "",
            f"**摄影与表演**　{row['camera']}", "", f"**声音提示**　{row['sound']}", "",
            f"**切口**　{row['cut']}", "", f"**证物**　{row['prop']}", "",
            "| 车辆 | 在画 | 切入 | 切出 |", "| --- | --- | --- | --- |",
        ]
        for role, name in ROLES.items():
            present = "是" if role in row["visible"] else "否"
            lines.append(f"| {name} | {present} | {row['before'][role]} | {row['after'][role]} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", choices=("check", "shots", "sheet"))
    parser.add_argument("--source", type=Path, default=DATA, help="包含 script.txt 和 blocking.txt 的目录")
    args = parser.parse_args()
    try:
        rows = apply_blocking(read_script(args.source / "script.txt"), args.source / "blocking.txt")
        summary = check(rows)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")

    if args.output == "sheet":
        print(shooting_sheet(rows), end="")
    else:
        print(json.dumps(rows if args.output == "shots" else summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
