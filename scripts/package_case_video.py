#!/usr/bin/env python3
"""Make the compressed website copy of one reviewed tracking overlay.

Drops audio and source metadata (which can hold location and device details)
and scales to 720p. Review the footage for privacy before publishing it.
Run export_case_studies.py afterwards so the page shows the player.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT_MB = 95  # GitHub rejects files over 100 MB.


def ffmpeg(*arguments: object) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *map(str, arguments)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("mccosh", "prospect"), required=True)
    parser.add_argument("--overlay", type=Path, required=True, help="tracking_overlay.mp4 from the case run")
    parser.add_argument("--crf", type=int, default=33, help="Higher is smaller and softer")
    parser.add_argument("--poster-seconds", type=float, default=60.0)
    args = parser.parse_args()
    folder = ROOT / "site" / "assets" / "cases" / args.case
    video = folder / "tracking.mp4"
    ffmpeg("-i", args.overlay, "-map", "0:v:0", "-map_metadata", "-1", "-an", "-vf", "scale=1280:-2:flags=lanczos",
           "-c:v", "libx264", "-preset", "slow", "-crf", args.crf, "-pix_fmt", "yuv420p", "-g", "50", "-movflags", "+faststart", video)
    ffmpeg("-ss", args.poster_seconds, "-i", video, "-frames:v", "1", "-q:v", "4", folder / "poster.jpg")
    size = video.stat().st_size / 1e6
    print(f"{video}: {size:.1f} MB")
    if size > LIMIT_MB:
        raise SystemExit(f"Over {LIMIT_MB} MB. Run again with a higher --crf.")


if __name__ == "__main__":
    main()
