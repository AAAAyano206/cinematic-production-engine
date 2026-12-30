"""Export and verify the same 96 native frames at normal and five-times-slower speed."""

import argparse
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory


FPS = 24
FRAMES = 96
SLOW = 5
TIMESCALE = 15360
FFMPEG = ("ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-xerror")
FFPROBE = ("ffprobe", "-v", "error")


def ffmpeg(*args):
    subprocess.run([*FFMPEG, *args], check=True)


def probe(path, *args):
    return json.loads(subprocess.check_output([*FFPROBE, *args, "-of", "json", path]))


def presentation(path, *, prefix=False):
    interval = ("-read_intervals", "%+5") if prefix else ()
    data = probe(path, "-select_streams", "v:0", *interval, "-show_streams", "-show_frames",
                 "-show_entries", "stream=codec_name,width,height,pix_fmt,time_base,avg_frame_rate,"
                 "duration_ts,nb_frames:frame=pts,duration")
    if not data.get("streams"):
        raise ValueError(f"{path.name} has no video stream")
    return data["streams"][0], data.get("frames", [])


def timestamps(frames, stream, path, *, scale=1, source=False):
    if len(frames) != FRAMES or any("pts" not in frame for frame in frames):
        raise ValueError(f"{path.name} needs {FRAMES} frames with presentation timestamps; got {len(frames)}")
    time_base = Fraction(stream["time_base"])
    pts = [frame["pts"] for frame in frames]
    step = Fraction(scale, FPS) / time_base
    origin = pts[0] if source else 0
    tolerance = 1 if source else 0
    if (any(b <= a for a, b in zip(pts, pts[1:]))
            or any(abs(p - origin - i * step) > tolerance for i, p in enumerate(pts))):
        raise ValueError(f"{path.name} does not have the expected {Fraction(FPS, scale)} fps cadence")
    return pts, time_base, step


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decoded_hashes(path):
    frames = subprocess.check_output([
        *FFMPEG, "-threads", "1", "-i", path, "-map", "0:v:0", "-an",
        "-fps_mode", "passthrough", "-f", "framehash", "-hash", "sha256", "-",
    ], text=True)
    return [line.rsplit(",", 1)[-1].strip() for line in frames.splitlines()
            if line and not line.startswith("#")]


def packet_hashes(path):
    packets = probe(path, "-select_streams", "v:0", "-show_packets", "-show_data_hash", "sha256",
                    "-show_entries", "packet=data_hash")["packets"]
    return [packet["data_hash"] for packet in packets]


def ordered_hash(hashes):
    return hashlib.sha256("\n".join(hashes).encode("ascii")).hexdigest()


def verify(path, scale):
    stream, frames = presentation(path)
    pts, time_base, step = timestamps(frames, stream, path, scale=scale)
    expected = Fraction(FRAMES * scale, FPS)
    container = probe(path, "-show_streams", "-show_format", "-show_entries",
                      "stream=codec_type:format=duration")
    decoded, packets = decoded_hashes(path), packet_hashes(path)
    if (Fraction(stream["avg_frame_rate"]) != Fraction(FPS, scale)
            or int(stream["nb_frames"]) != FRAMES
            or frames[-1].get("duration") != step
            or int(stream["duration_ts"]) * time_base != expected
            or Fraction(container["format"]["duration"]) != expected
            or [item["codec_type"] for item in container["streams"]] != ["video"]
            or len(decoded) != FRAMES or len(packets) != FRAMES):
        raise ValueError(f"{path.name} failed frame count, video-only, or duration verification")
    return {
        "file": path.name, "sha256": file_hash(path), "codec": stream["codec_name"],
        "width": stream["width"], "height": stream["height"], "pixel_format": stream["pix_fmt"],
        "frames": len(decoded), "fps": str(Fraction(FPS, scale)), "seconds": float(expected),
        "time_base": str(time_base), "first_pts": pts[0], "last_pts": pts[-1], "pts_step": int(step),
        "unique_decoded_frames": len(set(decoded)), "ordered_decoded_sha256": ordered_hash(decoded),
        "ordered_video_packets_sha256": ordered_hash(packets),
    }, pts, time_base, decoded, packets


def export(source, outdir):
    names = ("normal.mp4", "slow.mp4", "media.json")
    if not source.is_file():
        raise ValueError(f"Input is not a video file: {source}")
    if any(source.resolve() == (outdir / name).resolve()
           or ((outdir / name).exists() and source.samefile(outdir / name)) for name in names):
        raise ValueError("Input and output must be different files")
    stream, source_frames = presentation(source, prefix=True)
    source_pts, source_base, _ = timestamps(source_frames[:FRAMES], stream, source, source=True)
    outdir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".media-", dir=outdir) as temporary:
        work = Path(temporary)
        normal, slow, receipt = (work / name for name in names)
        select = f"trim=end_frame={FRAMES},settb=1/{TIMESCALE},setpts=N*{TIMESCALE // FPS}"
        ffmpeg("-i", source, "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1",
               "-map_chapters", "-1", "-vf", select, "-enc_time_base", f"1:{FPS}",
               "-fps_mode", "passthrough", "-c:v", "libx264", "-crf", "13", "-pix_fmt", "yuv420p",
               "-threads", "3", "-video_track_timescale", str(TIMESCALE), "-movflags", "+faststart", normal)
        ffmpeg("-i", normal, "-map", "0:v:0", "-an", "-c:v", "copy", "-bsf:v",
               f"setts=pts=PTS*{SLOW}:dts=DTS*{SLOW}:duration=DURATION*{SLOW}",
               "-video_track_timescale", str(TIMESCALE), "-movflags", "+faststart", slow)
        a, normal_pts, normal_base, normal_frames, normal_packets = verify(normal, 1)
        b, slow_pts, slow_base, slow_frames, slow_packets = verify(slow, SLOW)
        if ([p * normal_base * SLOW for p in normal_pts] != [p * slow_base for p in slow_pts]
                or normal_frames != slow_frames or normal_packets != slow_packets):
            raise ValueError("Exports differ in source cadence, decoded frame order, or encoded packets")
        report = {
            "ok": True, "source": {"file": source.name, "sha256": file_hash(source),
                                    "frames_used": FRAMES, "first_frame": 0, "last_frame": FRAMES - 1,
                                    "fps": FPS, "first_pts": source_pts[0], "time_base": str(source_base)},
            "slow_factor": SLOW, "interpolated_frames": 0, "audio": False,
            "checks": {"source_cadence_matches_24_fps_within_one_source_tick": True,
                       "slow_presentation_cadence_scaled": True,
                       "same_ordered_decoded_frames": True, "same_ordered_encoded_packets": True},
            "normal": a, "slow": b,
        }
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in names:
            (work / name).replace(outdir / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="MP4 with at least 96 native frames at 24 fps")
    parser.add_argument("outdir", type=Path, help="folder for normal.mp4, slow.mp4, and media.json")
    args = parser.parse_args()
    try:
        export(args.input, args.outdir)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
