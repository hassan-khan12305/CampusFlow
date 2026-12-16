"""Extract an evenly sampled time window without modifying source video."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from campusflow.config import load_config


def extract_frames(
    config_path: str | Path,
    start_seconds: float,
    duration_seconds: float,
    sample_fps: float | None = None,
) -> Path:
    config, root = load_config(config_path)
    video_path = root / config["video"]["path"]
    scene_id = config["project"]["scene_id"]
    rate = sample_fps or float(config["processing"]["sample_fps"])
    if rate <= 0 or duration_seconds <= 0 or start_seconds < 0:
        raise ValueError("Start time, duration, and sample FPS must be positive (start may be zero).")

    clip_id = f"{start_seconds:g}s_{duration_seconds:g}s_{rate:g}fps"
    output_dir = root / "outputs" / "frames" / scene_id / clip_id
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_total = int(round(duration_seconds * rate))
    capture.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000)
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        raise RuntimeError("The source video did not report a usable frame rate.")

    manifest_rows: list[dict[str, object]] = []
    next_timestamp = start_seconds
    end_timestamp = start_seconds + duration_seconds
    source_frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
    # Decode forward once rather than performing an expensive seek per sample.
    # This is important for the long, H.264 DJI source recordings.
    while len(manifest_rows) < frame_total:
        ok, frame = capture.read()
        if not ok:
            break
        timestamp = source_frame_index / source_fps
        source_frame_index += 1
        if timestamp + (0.5 / source_fps) < next_timestamp:
            continue
        if timestamp > end_timestamp + (0.5 / source_fps):
            break

        index = len(manifest_rows)
        filename = f"frame_{index:05d}.jpg"
        cv2.imwrite(str(output_dir / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        manifest_rows.append(
            {
                "frame_index": index,
                "timestamp_seconds": round(timestamp, 6),
                "filename": filename,
            }
        )
        next_timestamp = start_seconds + len(manifest_rows) / rate
    capture.release()

    with (output_dir / "frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["frame_index", "timestamp_seconds", "filename"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--fps", type=float, default=None)
    args = parser.parse_args()
    output_dir = extract_frames(args.config, args.start, args.duration, args.fps)
    print(f"Wrote frames and manifest to {output_dir}")


if __name__ == "__main__":
    main()
