#!/usr/bin/env python3
"""Save the registered reference frame of a case run as the website's scene image.

Every path and concentration figure is drawn in the coordinates of this one
frame, so the figures line up with it exactly. The frame is taken from the
same source video the run processed (checked by SHA-256), and the JPEG
carries no source metadata. Review it for privacy before publishing.
Run export_case_studies.py afterwards so the page uses it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"mccosh": "mccosh_full_run", "prospect": "prospect_full_run"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=sorted(RUNS), required=True)
    parser.add_argument("--video", type=Path, required=True, help="the source video the case run processed")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "outputs" / RUNS[args.case] / "run_manifest.json").read_text(encoding="utf-8"))
    if sha256(args.video) != manifest["input_video_sha256"]:
        raise SystemExit(f"{args.video} is not the video this run processed.")
    seconds = manifest["registration_reference_seconds"] - manifest["source_start_seconds"]
    output = ROOT / "site" / "assets" / "cases" / args.case / "scene.jpg"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{seconds:.3f}", "-i", str(args.video),
                    "-frames:v", "1", "-map_metadata", "-1", "-q:v", "3", str(output)], check=True)
    print(f"{output}: reference frame at {manifest['registration_reference_seconds']:.3f} s")


if __name__ == "__main__":
    main()
