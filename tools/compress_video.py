#!/usr/bin/env python3
"""Shrink a video file with little visible quality loss.

    python tools/compress_video.py talk.mov                 # same size, recompressed
    python tools/compress_video.py talk.mov --height 720    # also resize to 720p
    python tools/compress_video.py *.mp4 --codec h265       # smaller files, slower

Writes <name>_compressed.mp4 next to each input; the original is never changed.
Needs ffmpeg on the PATH and nothing else.

The compression is lossy: use it for sharing or presenting videos, not on
recordings whose pixel intensities will be measured.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

# codec -> (encoder options, default CRF). The two CRF scales are not
# equivalent: 28 in H.265 looks roughly like 23 in H.264.
CODECS = {
    "h264": (["-c:v", "libx264"], 23),
    "h265": (["-c:v", "libx265", "-tag:v", "hvc1"], 28),  # hvc1: plays on Apple
}


def scale_filter(height):
    """Fit the short side to `height`, never enlarging. Sides must be even."""
    if height is None:
        return "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    return (
        f"scale=w='if(gte(iw,ih),-2,min({height},trunc(iw/2)*2))'"
        f":h='if(gte(iw,ih),min({height},trunc(ih/2)*2),-2)'"
    )


def compress(src, dst, args):
    encoder, default_crf = CODECS[args.codec]
    crf = default_crf if args.crf is None else args.crf
    audio = ["-an"] if args.no_audio else ["-map", "0:a?", "-c:a", "aac", "-b:a", "128k"]
    # Encode to a temporary name so an interrupted run never leaves a
    # broken file that looks finished.
    tmp = dst.with_name(dst.stem + ".part.mp4")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-nostdin", "-y",
        "-i", str(src.resolve()), "-map", "0:v:0", *audio,
        "-vf", scale_filter(args.height),
        *encoder, "-crf", str(crf), "-preset", args.preset,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp.resolve()),
    ]
    try:
        subprocess.run(cmd, check=True)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)

    before, after = src.stat().st_size, dst.stat().st_size
    print(f"{src.name}: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB "
          f"({100 * (after - before) / before:+.0f}%)  {dst}")
    if after >= before:
        print("  Not smaller: the original was already well compressed. "
              "Keep it, or try --height or a higher --crf.")


def even_height(text):
    value = int(text)
    if value < 2 or value % 2:
        raise argparse.ArgumentTypeError("must be a positive even number")
    return value


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, metavar="VIDEO")
    p.add_argument("--height", type=even_height, metavar="PX",
                   help="resize so the short side is PX (e.g. 1080, 720, 480); never enlarges")
    p.add_argument("--crf", type=int, choices=range(0, 52), metavar="0-51",
                   help="quality: lower is better and bigger (default 23 for h264, 28 for h265)")
    p.add_argument("--codec", choices=CODECS, default="h264",
                   help="h264 plays everywhere (default); h265 is smaller but less compatible")
    p.add_argument("--preset", default="slow",
                   choices=["veryfast", "fast", "medium", "slow", "veryslow"],
                   help="slower gives a smaller file (default: slow)")
    p.add_argument("--no-audio", action="store_true", help="drop the sound")
    p.add_argument("-o", "--output", type=Path, help="output .mp4 (single input only)")
    p.add_argument("-f", "--force", action="store_true", help="overwrite an existing output")
    args = p.parse_args()

    if args.output and len(args.inputs) > 1:
        p.error("--output works with a single input")
    if args.output and args.output.suffix.lower() != ".mp4":
        p.error("--output must end in .mp4")
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found. Install it with one of:\n"
                 "  conda install -c conda-forge ffmpeg\n"
                 "  brew install ffmpeg        (macOS)\n"
                 "  winget install ffmpeg      (Windows)\n"
                 "  sudo apt install ffmpeg    (Ubuntu/Debian)")

    failed = False
    for src in args.inputs:
        dst = args.output or src.with_name(src.stem + "_compressed.mp4")
        if not src.is_file():
            problem = "file not found"
        elif dst.resolve() == src.resolve():
            problem = "output would replace the original"
        elif dst.exists() and not args.force:
            problem = f"{dst} already exists (use --force to overwrite)"
        else:
            try:
                compress(src, dst, args)
                continue
            except subprocess.CalledProcessError:
                problem = "ffmpeg could not convert it (see the message above)"
        print(f"{src}: {problem}", file=sys.stderr)
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Cancelled.")
