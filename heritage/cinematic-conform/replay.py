"""Make frame-exact silent review clips or audit an existing native-rate replay."""

import argparse
from fractions import Fraction
from itertools import repeat
import json
import os
from pathlib import Path
import subprocess
import tempfile


def probe(path, *, timestamps=False):
    path = path.resolve(strict=True)
    keys = "stream=width,height,pix_fmt,time_base"
    options = []
    if timestamps:
        keys += ":frame=pts"
        options.append("-show_frames")
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_streams", *options, "-show_entries", keys, "-of", "json", str(path),
    ])
    result = json.loads(data)
    if not result.get("streams"):
        raise ValueError("input has no video stream")
    return result


def read_frames(stream, frame_size):
    while True:
        frame = stream.read(frame_size)
        if not frame:
            return
        if len(frame) != frame_size:
            raise ValueError("incomplete decoded frame")
        yield frame


def replay_frames(frames, hold=1, stride=1):
    """Keep samples at indices 0, stride, 2×stride and repeat each hold times."""
    if any(type(value) is not int or value < 1 for value in (hold, stride)):
        raise ValueError("hold and stride must be positive integers")
    for index, frame in enumerate(frames):
        if index % stride == 0:
            yield from repeat(frame, hold)


def export(source, output, fps, hold, stride):
    fps = Fraction(fps)
    if fps <= 0 or hold < 1 or stride < 1:
        raise ValueError("fps, hold and stride must be positive")
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.suffix.lower() != ".mp4" or output.exists():
        raise ValueError("output must be a new .mp4 file")
    stream = probe(source)["streams"][0]
    width, height = stream["width"], stream["height"]
    if stream["pix_fmt"] != "yuv420p" or width % 2 or height % 2:
        raise ValueError("export requires even-sized 8-bit yuv420p input")
    frame_size = width * height * 3 // 2
    decode = [
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-noautorotate", "-i", str(source),
        "-map", "0:v:0", "-an", "-fps_mode", "passthrough",
        "-pix_fmt", "yuv420p", "-threads:v", "1", "-f", "rawvideo", "pipe:1",
    ]
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        target = Path(work) / "finished.mp4"
        encode = [
            "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-f", "rawvideo",
            "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-framerate", str(fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "0", "-preset", "fast",
            "-movflags", "+faststart", str(target),
        ]
        count = 0
        with subprocess.Popen(decode, stdout=subprocess.PIPE) as decoded:
            with subprocess.Popen(encode, stdin=subprocess.PIPE) as encoded:
                try:
                    frames = read_frames(decoded.stdout, frame_size)
                    for count, frame in enumerate(replay_frames(frames, hold, stride), 1):
                        encoded.stdin.write(frame)
                    encoded.stdin.close()
                    if decoded.wait() != 0 or encoded.wait() != 0 or count == 0:
                        raise ValueError("frame export failed")
                except BaseException:
                    for process in (decoded, encoded):
                        if process.poll() is None:
                            process.kill()
                    raise
        os.link(target, output)
    return {"frames": count, "fps": str(fps), "seconds": float(count / fps)}


def stamps(path, fps):
    fps = Fraction(fps)
    if fps <= 0:
        raise ValueError("fps must be positive")
    info = probe(path, timestamps=True)
    time_base = Fraction(info["streams"][0]["time_base"])
    ticks = [int(frame["pts"]) for frame in info.get("frames", [])]
    if not ticks:
        raise ValueError(f"no timestamped video frames in {path.name}")
    actual = [(tick - ticks[0]) * time_base for tick in ticks]
    if any(abs(t - index / fps) > time_base / 2 for index, t in enumerate(actual)):
        raise ValueError(f"video frames do not match requested rate {fps}: {path.name}")
    return len(ticks)


def frame_hashes(path):
    """Read only the local file's video stream and hash each decoded frame."""
    output = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin",
        "-noautorotate", "-i", str(path.resolve(strict=True)), "-map", "0:v:0", "-an",
        "-fps_mode", "passthrough", "-threads:v", "1",
        "-f", "framehash", "-hash", "sha256", "pipe:1",
    ], text=True)
    return [line.rsplit(",", 1)[1].strip() for line in output.splitlines() if not line.startswith("#")]


def audit(source, replay, source_fps, replay_fps, hold, stride):
    source_count = stamps(source, source_fps)
    target_count = stamps(replay, replay_fps)
    source_hashes = frame_hashes(source)
    target_hashes = frame_hashes(replay)
    if len(source_hashes) != source_count or len(target_hashes) != target_count:
        raise ValueError("decoded hash counts differ from timestamp counts")
    expected = list(replay_frames(source_hashes, hold, stride))
    if target_hashes != expected:
        raise ValueError("replay differs from the expected decoded frames or length")
    return {
        "source_frames": source_count,
        "replay_frames": target_count,
        "distinct_source_frames": len(set(source_hashes)),
        "identical_frames": len(expected),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export_parser = commands.add_parser("export")
    export_parser.add_argument("source", type=Path)
    export_parser.add_argument("output", type=Path)
    export_parser.add_argument("--fps", required=True)
    audit_parser = commands.add_parser("audit")
    audit_parser.add_argument("source", type=Path)
    audit_parser.add_argument("replay", type=Path)
    audit_parser.add_argument("--source-fps", required=True)
    audit_parser.add_argument("--replay-fps", required=True)
    for command in (export_parser, audit_parser):
        command.add_argument("--hold", type=int, default=1)
        command.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    try:
        if args.command == "export":
            result = export(args.source, args.output, args.fps, args.hold, args.stride)
        else:
            result = audit(
                args.source, args.replay, args.source_fps, args.replay_fps,
                args.hold, args.stride,
            )
    except (ValueError, ZeroDivisionError, KeyError, OSError, subprocess.SubprocessError) as err:
        parser.error(str(err))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
