#!/usr/bin/env python3
"""Build the explicit allowlisted GitHub Pages artifact for CampusFlow.

The published directory is a copy of `site/`: the case pages, their data and
media, and the Process a video page in `site/process/`. Nothing from datasets,
runs, raw videos, annotations, or notebooks is included.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).parents[1])
    parser.add_argument("--destination", type=Path, default=Path("_site"))
    args = parser.parse_args()
    source = args.source_root.resolve()
    destination = args.destination.resolve()
    if destination == source or source not in destination.parents:
        raise ValueError("Destination must be a build subdirectory of the repository.")
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source / "site", destination)
    print(f"Built allowlisted Pages artifact: {destination}")


if __name__ == "__main__":
    main()
