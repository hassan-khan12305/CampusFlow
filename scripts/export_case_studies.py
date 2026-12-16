#!/usr/bin/env python3
"""Build reviewable case-study bundles for the static website.

Run ``derive_case_metrics.py`` and ``evaluate_case_runs.py`` first.

The source runs remain private. This exporter copies only selected figures and
aggregate JSON data; it never copies detections, tracks, or
per-frame trajectory records into the public site directory. The compressed
playback videos come from ``package_case_video.py``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path


CASES = {
    "mccosh": {
        "title": "McCosh Walk at Washington Road",
        "description": "An intersection of McCosh Walk, a major campus pedestrian corridor, and Washington Road.",
        "run": "mccosh_full_run",
        "geometry": "mccosh_walk_washington_01_scene.json",
        # The original file's metadata says 16:58:11Z. The processed file starts
        # 50 s later; that offset was checked by matching frames.
        "recording_start_utc": "2026-11-17T16:59:01Z",
        "recording_start_source": "Original file creation_time plus the 50 s trim",
        # Lines shown on the page: line id -> (display name, class counted).
        "analysis_lines": {"line_1796267685429_0": ("Washington Road", "vehicle"), "line_1796267716872_1": ("Main crosswalk", "pedestrian")},
    },
    "prospect": {
        "title": "Prospect Avenue at Washington Road",
        "description": "An intersection of Prospect Avenue and Washington Road, where heavily used campus pedestrian corridors meet.",
        "run": "prospect_full_run",
        "geometry": "prospect_washington_01_scene.json",
        "recording_start_utc": "2026-11-17T17:10:20Z",
        "recording_start_source": "File creation_time",
        "analysis_lines": {"line_1797210266013": ("Washington Road", "vehicle"), "line_1797210271232": ("Prospect Avenue", "vehicle"),
                           "line_1797210280844": ("Upper crosswalk", "pedestrian"), "line_1797210286982": ("Right crosswalk", "pedestrian"),
                           "line_1797210293810": ("Lower crosswalk", "pedestrian")},
    },
}
LAYERS = ("pedestrian_paths.png", "vehicle_paths.png", "pedestrian_concentration.png", "vehicle_concentration.png", "crosswalk_paths.png")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_activity(path: Path) -> tuple[list[dict[str, float | int]], dict[str, float | int]]:
    timeline: list[dict[str, float | int]] = []
    totals = Counter()
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            second = int(row.get("", row.get("second", 0)))
            frames = int(float(row["processed_frames"]))
            pedestrian = int(float(row.get("pedestrian_observations", 0) or 0))
            vehicle = int(float(row.get("vehicle_observations", 0) or 0))
            timeline.append({"second": second, "processed_frames": frames, "pedestrian_observations": pedestrian, "vehicle_observations": vehicle})
            totals.update(processed_frames=frames, pedestrian_observations=pedestrian, vehicle_observations=vehicle)
    summary = {
        "processed_frames": int(totals["processed_frames"]),
        "mean_pedestrians_per_processed_frame": totals["pedestrian_observations"] / totals["processed_frames"] if totals["processed_frames"] else None,
        "mean_vehicles_per_processed_frame": totals["vehicle_observations"] / totals["processed_frames"] if totals["processed_frames"] else None,
    }
    return timeline, summary


def image_direction(line: dict, direction: str) -> str:
    """Describe a signed direction by how it looks in the registered frame."""
    (x1, y1), (x2, y2) = line["points"]
    x, y = -(y2 - y1), x2 - x1  # points to the positive side
    if direction == "positive_to_negative":
        x, y = -x, -y
    if abs(x) >= abs(y):
        return "left to right" if x > 0 else "right to left"
    return "top to bottom" if y > 0 else "bottom to top"


def at_frame_edge(line: dict, width: int, height: int, margin: int = 25) -> bool:
    """Tell whether a line hugs one frame edge, where box centers rarely cross it."""
    xs, ys = zip(*line["points"])
    return max(xs) < margin or min(xs) > width - margin or max(ys) < margin or min(ys) > height - margin


def summarize_lines(path: Path, geometry: dict) -> list[dict[str, object]]:
    """Count passes per line, class, and direction, keeping true zero lines."""
    lines = {str(line["id"]): line for line in geometry.get("lines", [])}
    counts: Counter[tuple[str, str, str]] = Counter()
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            counts[(row["line_id"], row["class_name"], row["direction"])] += 1
    rows = [
        {"line_id": line_id, "line_name": lines[line_id].get("name", lines[line_id].get("label", line_id)), "class_name": class_name,
         "direction": direction, "image_direction": image_direction(lines[line_id], direction), "passes": passes}
        for (line_id, class_name, direction), passes in counts.items()
    ]
    counted = {line_id for line_id, _, _ in counts}
    rows += [{"line_id": line_id, "line_name": line.get("name", line.get("label", line_id)), "class_name": "any", "direction": "any", "image_direction": "any", "passes": 0}
             for line_id, line in lines.items() if line_id not in counted]
    size = geometry["reference"]["width"], geometry["reference"]["height"]
    for row in rows:
        row["at_frame_edge"] = at_frame_edge(lines[row["line_id"]], *size)
    return sorted(rows, key=lambda row: (row["line_name"], row["class_name"], row["direction"]))


def media_entry(asset_dir: Path) -> dict[str, object]:
    """Describe the playback copy made by package_case_video.py and the scene frame from extract_scene_frame.py."""
    scene = {"scene": "scene.jpg"} if (asset_dir / "scene.jpg").is_file() else {}
    if not all((asset_dir / name).is_file() for name in ("tracking.mp4", "poster.jpg")):
        return {"available": False, "message": "Playback media is not included in this build. Figures and aggregate summaries remain available.", **scene}
    return {"available": True, "video": "tracking.mp4", "poster": "poster.jpg",
            "message": "Green boxes are pedestrians and blue boxes are vehicles. Trails show recent positions.", **scene}


def export_case(source_root: Path, destination: Path, case_id: str, spec: dict, model: dict) -> None:
    run_dir = derived_dir = source_root / "outputs" / spec["run"]
    geometry_path = source_root / "data" / "geometry" / spec["geometry"]
    required = (run_dir / "run_manifest.json", run_dir / "run_report.json", run_dir / "activity_by_second.csv", geometry_path,
                *(derived_dir / name for name in ("derivation.json", "line_events.csv", "geometry_summary.json", "crosswalk_use.json", "reviewed_frame_evaluation.json", *LAYERS)))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing case inputs:\n" + "\n".join(missing))
    run, report, geometry = read_json(run_dir / "run_manifest.json"), read_json(run_dir / "run_report.json"), read_json(geometry_path)
    timeline, activity_summary = read_activity(run_dir / "activity_by_second.csv")
    derivation, evaluation = read_json(derived_dir / "derivation.json"), read_json(derived_dir / "reviewed_frame_evaluation.json")
    tracks_hash = hashlib.sha256((run_dir / "tracks.parquet").read_bytes()).hexdigest()
    if not derivation["tracks_sha256"] == evaluation["tracks_sha256"] == tracks_hash:
        raise ValueError(f"{case_id}: derived metrics do not match the frozen tracks. Rerun the derive and evaluate scripts.")
    line_passes = summarize_lines(derived_dir / "line_events.csv", geometry)
    geometry_metrics = read_json(derived_dir / "geometry_summary.json")
    rules = derivation["line_events"]
    case_data = {
        "format": "campusflow_public_case_v1",
        "site_id": case_id,
        "title": spec["title"],
        "description": spec["description"],
        "analysis": {
            "source_start_seconds": run["source_start_seconds"], "source_end_seconds": run["source_end_seconds"],
            "duration_seconds": run["source_end_seconds"] - run["source_start_seconds"], "sample_fps": run["sample_fps"],
            "frame": run["frame"], "registration_reference_seconds": run["registration_reference_seconds"],
            "activity": activity_summary, "timeline": timeline,
            "line_passes": line_passes,
            "analysis_lines": [{"line_id": row["line_id"], "name": spec["analysis_lines"][row["line_id"]][0], "class_name": row["class_name"],
                                "image_direction": row["image_direction"], "passes": row["passes"]}
                               for row in line_passes if spec["analysis_lines"].get(row["line_id"], (None, None))[1] == row["class_name"]],
            "crosswalk_use": read_json(derived_dir / "crosswalk_use.json"),
            "line_event_definition": f"A pass is one track observed clearly on one side of the line and then the other, with no gap over {rules['max_gap_seconds']} s. Positions within {rules['boundary_margin_pixels']:g} px of the line are treated as undecided, and repeat passes within {rules['cooldown_seconds']:g} s are ignored. Passes are not unique people, vehicles, or trips.",
            "recording": {"start_utc": spec["recording_start_utc"], "display_time_zone": "America/New_York", "source": spec["recording_start_source"], "camera_clock_verified": False},
            "media": media_entry(destination / "assets" / "cases" / case_id),
        },
        "geometry": {"available": True, "areas": geometry.get("areas", []), "lines": geometry.get("lines", []), "metrics": geometry_metrics},
        "evaluation": {key: evaluation[key] for key in ("frames_checked", "iou_threshold", "metrics", "note")},
        "provenance": {
            "model_sha256": run["checkpoint_sha256"], "model_architecture": model["architecture"],
            "input_video_sha256": run["input_video_sha256"], "run_code_sha256": report.get("code_sha256"),
            "run_name": spec["run"], "tracks_sha256": tracks_hash, "metric_code_sha256": derivation["spatial_events_sha256"], "geometry_scene_id": geometry.get("scene_id"),
        },
        "limitations": [
            "These are observations within one processed clip, not counts of all trips or typical daily demand.",
            "There may be missed detections or fragmented trajectories. Treat these results as an analysis of broad movement patterns, not individual counts.",
            "A line pass is not independently manually validated and does not establish safety, conflict, or collision risk.",
        ],
    }
    data_dir, asset_dir = destination / "data" / "cases", destination / "assets" / "cases" / case_id
    data_dir.mkdir(parents=True, exist_ok=True); asset_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / f"{case_id}.json").write_text(json.dumps(case_data, indent=2) + "\n", encoding="utf-8")
    for name in LAYERS:
        shutil.copy2(derived_dir / name, asset_dir / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).parents[1])
    parser.add_argument("--destination", type=Path, default=Path(__file__).parents[1] / "site")
    args = parser.parse_args()
    model = read_json(args.source_root / "models" / "model_manifest.json")
    for case_id, spec in CASES.items():
        export_case(args.source_root, args.destination, case_id, spec, model)
        print(f"Exported {case_id}")


if __name__ == "__main__":
    main()
