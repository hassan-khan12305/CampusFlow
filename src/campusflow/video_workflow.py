"""Reusable video-to-trajectory CampusFlow workflow.

This is the only processing entry point: 10 fps sampling, Lucas--Kanade/RANSAC
registration, tiled YOLO detection, per-class ByteTrack with crop rechecks,
continuity refinement, and observed-versus-estimated exports. Site choices
(time range, reference frame, scene geometry) are inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from campusflow.integrated_tracking import INTERPOLATION_MAX_GAP_SECONDS, RECHECK_SETTINGS, TRACKER_SETTINGS, prepare_cache, run as track_cached, tile_size_for
from campusflow.scene_schema import load_scene
from campusflow.spatial_events import (
    DEFAULT_LINE_COOLDOWN_SECONDS,
    DEFAULT_LINE_MARGIN_PIXELS,
    DEFAULT_LINE_MAX_GAP_SECONDS,
    DEFAULT_MAX_GAP_SECONDS,
    trajectory_paths,
    write_geometry_summary,
    write_line_events,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_figures(tracks: pd.DataFrame, frame_counts: Counter[int], output: Path, width: int, height: int) -> None:
    figures = output / "figures"; figures.mkdir(exist_ok=True)
    observed = tracks[tracks.observed.astype(bool)].copy()
    observed["second"] = observed.timestamp_seconds.astype(int)
    detections = observed.groupby(["second", "class_name"]).size().unstack(fill_value=0)
    if not frame_counts:
        raise RuntimeError("No processed frames were available for activity analysis.")
    # Include every elapsed source second so a processing gap (zero frames) is
    # distinct from a processed second with zero observed objects.
    seconds = range(min(frame_counts), max(frame_counts) + 1)
    activity = pd.DataFrame({"processed_frames": pd.Series(frame_counts)}).reindex(seconds, fill_value=0)
    for name in ("pedestrian", "vehicle"):
        activity[f"{name}_observations"] = detections[name].reindex(activity.index, fill_value=0) if name in detections else 0
        activity[f"{name}_per_processed_frame"] = activity[f"{name}_observations"] / activity["processed_frames"].where(activity["processed_frames"] > 0)
    activity.to_csv(output / "activity_by_second.csv")
    fig, axis = plt.subplots(figsize=(10, 4))
    for name, color in (("pedestrian", "#25835f"), ("vehicle", "#d9823b")):
        axis.plot(activity.index, activity[f"{name}_per_processed_frame"], label=name, color=color)
    axis.set(xlabel="Source-video seconds", ylabel="Mean observed objects per processed frame")
    axis.legend(); fig.tight_layout(); fig.savefig(figures / "activity_over_time.png", dpi=160); plt.close(fig)
    for name, color in (("pedestrian", "Greens"), ("vehicle", "Oranges")):
        subset = observed[observed.class_name == name]
        fig, axis = plt.subplots(figsize=(8, 4.5))
        if len(subset): axis.hist2d(subset.center_x, subset.center_y, bins=(64, 36), range=((0, width), (0, height)), cmap=color)
        axis.set(xlim=(0, width), ylim=(height, 0), title=f"Observed {name} positions", xlabel="registered x (px)", ylabel="registered y (px)")
        fig.tight_layout(); fig.savefig(figures / f"{name}_heatmap.png", dpi=160); plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for class_name, x, y in trajectory_paths(observed):
        axis.plot(x, y, color="#25835f" if class_name == "pedestrian" else "#d9823b", alpha=.35, linewidth=1)
    axis.set(xlim=(0, width), ylim=(height, 0), title="Observed trajectory segments", xlabel="registered x (px)", ylabel="registered y (px)")
    fig.tight_layout(); fig.savefig(figures / "trajectory_map.png", dpi=160); plt.close(fig)


def _concat_registered(cache: Path, destination: Path) -> None:
    sections = sorted(path for path in cache.glob("section_*") if (path / "COMPLETE").is_file())
    listing = destination.with_suffix(".concat.txt")
    listing.write_text("".join(f"file '{(path / 'registered.mp4').resolve()}'\n" for path in sections), encoding="utf-8")
    try:
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(destination)], check=True)
    finally:
        listing.unlink(missing_ok=True)


def process_video(video: Path, checkpoint: Path, output: Path, start_seconds: float = 0.0,
                  end_seconds: float | None = None, reference_seconds: float | None = None,
                  geometry: Path | None = None, sample_fps: float = 10.0, device: str = "0") -> Path:
    """Create a new, provenance-recorded output folder for one input video."""
    video, checkpoint, output = video.resolve(), checkpoint.resolve(), output.resolve()
    if not video.is_file() or not checkpoint.is_file():
        raise FileNotFoundError("Video and campusflow_final.pt must both exist.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    capture = cv2.VideoCapture(str(video)); native_fps = capture.get(cv2.CAP_PROP_FPS); frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)); capture.release()
    duration = frames / native_fps if native_fps else 0.0
    if sample_fps != 10.0: raise ValueError("The current reproducible pipeline uses its documented 10 fps default.")
    if not 0 <= start_seconds < duration: raise ValueError("start_seconds must lie within the input video.")
    end = duration if end_seconds is None else float(end_seconds)
    if not start_seconds < end <= duration: raise ValueError("end_seconds must be after start_seconds and within the input video.")
    reference = start_seconds if reference_seconds is None else float(reference_seconds)
    if not start_seconds <= reference < end: raise ValueError("registration reference must fall inside the processed interval.")
    if width % 2 or height % 2: raise ValueError(f"Video is {width}x{height}; width and height must be even. Re-export it first.")
    if geometry:
        # Check the scene before the slow detection step, not after it.
        if not geometry.is_file(): raise FileNotFoundError(geometry)
        scene = load_scene(geometry, width=width, height=height)
        if abs(scene["reference"]["source_timestamp_seconds"] - reference) > 0.05:
            raise ValueError("reference_seconds must match the scene's reference timestamp.")
    output.mkdir(parents=True)
    cache, tracking = output / "_work" / "detection_cache", output / "_work" / "tracking"
    prepare_cache(video, cache, checkpoint, start_seconds, end - start_seconds, reference, device)
    track_cached(cache, tracking, start_seconds, end - start_seconds, geometry, checkpoint, device)
    tracks = tracking / "integrated_tracks.parquet"; study = tracking / "integrated_trajectories.json"; overlay = tracking / "integrated.mp4"
    shutil.copy2(tracks, output / "tracks.parquet"); shutil.copy2(study, output / "trajectories.json"); shutil.copy2(overlay, output / "tracking_overlay.mp4")
    # Keep compact run diagnostics with the final deliverables. The large cache
    # remains local-only, but these files establish which recovery methods ran.
    for name in ("run_report.json", "semantic_redetection_debug.json"):
        source = tracking / name
        if source.is_file():
            shutil.copy2(source, output / name)
    sections = sorted(section for section in cache.glob("section_*") if (section / "COMPLETE").is_file())
    cached_detections = [pd.read_parquet(section / "detections.parquet") for section in sections if (section / "detections.parquet").is_file()]
    if cached_detections: pd.concat(cached_detections, ignore_index=True).to_parquet(output / "detections.parquet", index=False)
    _concat_registered(cache, output / "registered_video.mp4")
    tracks_data = pd.read_parquet(output / "tracks.parquet")
    frame_counts: Counter[int] = Counter()
    processed_timestamps: list[float] = []
    for section in sections:
        registration = pd.read_csv(section / "registration.csv")
        frame_counts.update(registration.timestamp_seconds.astype(int).tolist())
        processed_timestamps.extend(registration.timestamp_seconds.astype(float).tolist())
    _write_figures(tracks_data, frame_counts, output, width, height)
    if geometry:
        write_line_events(tracks_data, geometry, output)
        write_geometry_summary(tracks_data, geometry, processed_timestamps, output, sample_fps)
    report = {"format": "campusflow_processing_v1", "input_video": str(video), "input_video_sha256": _sha256(video),
              "checkpoint": str(checkpoint), "checkpoint_sha256": _sha256(checkpoint), "source_start_seconds": start_seconds,
              "source_end_seconds": end, "sample_fps": sample_fps, "registration_reference_seconds": reference,
              "geometry": str(geometry.resolve()) if geometry else None, "frame": {"width": width, "height": height},
              "processing": {"tile_size_pixels": tile_size_for(width, height), "tile_overlap": 0.20, "inference_image_size": 960,
                             "detector_confidence": 0.10, "nms_iou": 0.50,
                             "tracker": TRACKER_SETTINGS, "crop_recheck": RECHECK_SETTINGS,
                             "interpolation": {"max_gap_seconds": INTERPOLATION_MAX_GAP_SECONDS, "classes": ["pedestrian"]},
                             "trajectory_paths": {"max_gap_seconds": DEFAULT_MAX_GAP_SECONDS},
                             "line_events": {"max_gap_seconds": DEFAULT_LINE_MAX_GAP_SECONDS, "boundary_margin_pixels": DEFAULT_LINE_MARGIN_PIXELS, "cooldown_seconds": DEFAULT_LINE_COOLDOWN_SECONDS}},
              "position_provenance": {"detector": "observed YOLO detection", "semantic_redetection": "observed same-checkpoint crop reinspection", "optical_flow": "estimated; cannot start an ID", "interpolated": "estimated; excluded from observed metrics"}}
    (output / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--end-seconds", type=float)
    parser.add_argument("--reference-seconds", type=float)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    print(process_video(**vars(args)))


if __name__ == "__main__":
    main()
