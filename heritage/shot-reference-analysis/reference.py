"""Replay reference-cut proposals and review a reconciled frame timeline."""
import argparse
import csv
import json
import sys
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def load_object(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cut_proposals(metrics, probability):
    """Port the vault study's peak search and image-change alignment."""
    scores = np.asarray(metrics, dtype=np.float64)
    probability = np.asarray(probability)
    if scores.ndim != 2 or scores.shape[1] != 3 or probability.shape != (len(scores),):
        raise ValueError("需要 N×3 变化量与 N 项逐帧单帧切换概率")
    if not (np.isfinite(scores).all() and np.isfinite(probability).all()
            and (scores >= 0).all() and (scores <= 1).all()
            and (probability >= 0).all() and (probability <= 1).all()):
        raise ValueError("变化量和概率必须是 [0, 1] 内的有限数值")
    hypit, delta, histogram = scores.T
    strength = (0.6 * hypit + 0.4 * delta) * np.sqrt(0.18 + histogram)
    network = {}
    for index in range(5, len(scores) - 4):
        score = probability[index]
        if score >= 0.18 and score == max(probability[index - 4:index + 5]):
            aligned = max(range(index - 2, index + 4), key=strength.__getitem__)
            network[aligned] = float(score)

    extra = {}
    for index in range(4, len(scores) - 4):
        if hypit[index] < 0.045 or histogram[index] < 0.19 or index in network:
            continue
        if strength[index] < max(strength[index - 3:index + 4]):
            continue
        neighbors = [strength[other] for other in range(index - 4, index + 5) if other != index]
        amplification = strength[index] / (0.02 + median(neighbors))
        high_contrast = histogram[index] > 0.64 and delta[index] > 0.085 and amplification > 1.52
        if ((amplification > 2.5 and histogram[index] > 0.28) or high_contrast) and not any(
            neighbor in network for neighbor in range(index - 3, index + 4)
        ):
            extra[index] = float(amplification)
    return network, extra


def reconcile(proposals, removed, inserted, frame_count):
    removed, inserted = set(removed), set(inserted)
    if not removed <= proposals.keys() or inserted & proposals.keys():
        raise ValueError("撤销项必须存在于原候选，补入项必须为新切点")
    if any(type(frame) is not int or not 0 < frame < frame_count
           for frame in proposals.keys() | removed | inserted):
        raise ValueError("界点需落在片内且为整数帧号")
    return [0, *sorted(proposals.keys() - removed | inserted), frame_count]


def timecode(frame, fps):
    millis = round(1000 * frame / fps)
    sec, millis = divmod(millis, 1000)
    minutes, sec = divmod(sec, 60)
    return f"{minutes:02d}:{sec:02d}.{millis:03d}"


def build_timeline(cuts, scene_starts, fps, hypit, proposals, force_review=()):
    if fps <= 0 or len(cuts) < 2 or cuts[0] != 0 or cuts[-1] != len(hypit):
        raise ValueError("时间线必须覆盖全部帧，帧率须为正数")
    if any(type(frame) is not int for frame in cuts) or any(a >= b for a, b in zip(cuts, cuts[1:])):
        raise ValueError("界点必须严格递增且为整数帧")
    if (not scene_starts or scene_starts[0] != 1
            or any(type(n) is not int or not 1 <= n < len(cuts) for n in scene_starts)
            or list(scene_starts) != sorted(set(scene_starts))):
        raise ValueError("场次编号须按起始镜号递增，从镜 1 开始")
    overrides = set(force_review)
    starts = set(scene_starts)
    scene = 0
    rows = []
    for shot, (left, right) in enumerate(zip(cuts, cuts[1:]), 1):
        scene += shot in starts
        score = proposals.get(left)
        change = float(hypit[left])
        review = left > 0 and (
            score is None or score < 0.48 or change < 0.065 or right - left < 9 or shot in overrides
        )
        rows.append(dict(shot=shot, scene=scene, in_frame=left, out_frame=right,
                         in_time=timecode(left, fps), out_time=timecode(right, fps),
                         frames=right - left, review=review, hypit=change, network=score))
    return rows


def frame_window(rows, first, last, fps):
    if not 1 <= first <= last <= len(rows):
        raise ValueError("镜号窗口超出时间线")
    lengths = [row["frames"] for row in rows[first - 1:last]]
    return dict(shots=len(lengths), seconds=round(float(sum(lengths) / fps), 3),
                median_seconds=round(float(median(lengths) / fps), 3),
                under_one_second=sum(length < fps for length in lengths))


def replay():
    metadata = load_object(DATA / "vault-timeline.json")
    with np.load(DATA / "vault-signals.npz", allow_pickle=False) as signals:
        metrics, probability = signals["metrics"], signals["probability"]
    proposals, extra = cut_proposals(metrics, probability)
    edits = metadata["reconciliation"]
    cuts = reconcile(proposals, edits["drop"], edits["add"], metadata["frames"])
    fps = Fraction(metadata["fps"])
    rows = build_timeline(cuts, metadata["scene_starts"], fps, metrics[:, 0], proposals,
                          metadata["review_overrides"])
    expected_proposals = {int(key): value
                          for key, value in load_object(DATA / "vault-proposals.json").items()}
    if (proposals != expected_proposals or cuts != metadata["cuts"]
            or [row["shot"] for row in rows if row["review"]] != metadata["review_shots"]):
        raise ValueError("候选、定剪边界或复核标记与历史记录不符")
    return proposals, extra, rows, metadata


def audit_summary(proposals, extra, rows, metadata):
    fps = Fraction(metadata["fps"])
    windows = [(2, 240), (241, 250), (260, 266), (301, 396), (397, 426)]
    edits = metadata["reconciliation"]
    return dict(frames=metadata["frames"], end=rows[-1]["out_time"],
                hypit_changes=metadata["hypit_changes"], network_proposals=len(proposals),
                supplemental_proposals=len(extra), removed=len(edits["drop"]),
                inserted=len(edits["add"]), shots=len(rows), scenes=rows[-1]["scene"],
                internal_cuts=len(rows) - 1, review_shots=sum(row["review"] for row in rows),
                internal_cuts_with_hypit=sum(row["hypit"] > 0 for row in rows[1:]),
                rhythm={f"{first}–{last}": frame_window(rows, first, last, fps)
                        for first, last in windows})


def scan_video(source, crop, fps, hypit_candidates):
    """Extract the three historical change signals from a caller's local clip."""
    import cv2 as cv

    cv.setNumThreads(1)
    cap = cv.VideoCapture(str(source), cv.CAP_FFMPEG)
    left, top, right, bottom = crop
    changes = {round(candidate["at"] * float(fps)): candidate["score"] for candidate in hypit_candidates}
    rows = []
    previous = previous_histogram = None
    try:
        if not cap.isOpened():
            raise ValueError("无法打开本地视频")
        while True:
            ok, image = cap.read()
            if not ok:
                break
            height, width = image.shape[:2]
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError("裁幅超出源帧")
            frame = cv.resize(image[top:bottom, left:right], (128, 56), interpolation=cv.INTER_AREA)
            histogram = cv.calcHist([frame], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
            if previous is None:
                rows.append((0, 0, 0))
            else:
                delta = cv.absdiff(previous, frame).mean() / 255
                distance = cv.compareHist(histogram, previous_histogram, cv.HISTCMP_BHATTACHARYYA)
                rows.append((changes.get(len(rows), 0), delta, distance))
            previous, previous_histogram = frame, histogram
    finally:
        cap.release()
    if not rows:
        raise ValueError("未解码出视频帧")
    return np.asarray(rows, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit", help="离线重放历史候选并核对定剪")
    commands.add_parser("csv", help="输出已核对历史时间线")
    scan = commands.add_parser("scan", help="提取本地定帧率视频的变化量")
    scan.add_argument("source", type=Path)
    scan.add_argument("output", type=Path)
    scan.add_argument("--fps", type=Fraction, required=True)
    scan.add_argument("--crop", nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), type=int, required=True)
    scan.add_argument("--hypit", type=Path, help="本地 Hypit boundaries JSON，可选")
    proposal = commands.add_parser("propose", help="从扫描量和逐帧概率产生待复核候选")
    proposal.add_argument("metrics", type=Path, help="scan 输出的 N×3 NPY")
    proposal.add_argument("probability", type=Path, help="与源帧一一对应的 N 项概率 NPY")
    args = parser.parse_args()

    if args.command == "scan":
        if args.fps <= 0:
            parser.error("帧率须为正数")
        candidates = load_object(args.hypit)["candidates"] if args.hypit else []
        metrics = scan_video(args.source, args.crop, args.fps, candidates)
        np.save(args.output, metrics, allow_pickle=False)
        return
    if args.command == "propose":
        metrics = np.load(args.metrics, allow_pickle=False)
        probability = np.load(args.probability, allow_pickle=False)
        network, extra = cut_proposals(metrics, probability)
        print(json.dumps(dict(network=network, supplemental=extra), ensure_ascii=False, indent=2))
        return

    network, extra, rows, metadata = replay()
    if args.command == "audit":
        print(json.dumps(audit_summary(network, extra, rows, metadata), ensure_ascii=False, indent=2))
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
