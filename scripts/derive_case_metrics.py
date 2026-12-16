#!/usr/bin/env python3
"""Compute the case-study metrics from each run's tracks with the current rules.

Reads ``outputs/<run>/tracks.parquet`` and the scene file, and writes the line
events, geometry summary, crosswalk use and map layers into the same folder,
with the hashes of every input in ``derivation.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from campusflow.spatial_events import (  # noqa: E402
    DEFAULT_LINE_COOLDOWN_SECONDS, DEFAULT_LINE_MARGIN_PIXELS, DEFAULT_LINE_MAX_GAP_SECONDS, DEFAULT_MAX_GAP_SECONDS,
    roadway_crossings, summarize_crosswalk_use, trajectory_paths, write_geometry_summary, write_line_events,
)

CASES = {
    # This McCosh line extends along the roadway past both edges of the marked
    # crosswalk. Prospect's lines each cover a marked crosswalk only.
    "mccosh_full_run": {"geometry": "mccosh_walk_washington_01_scene.json", "crosswalk_study_lines": ["line_1796267716872_1"]},
    # Prospect's drawn lines cover the marked crosswalks only, so these
    # centerlines run along each road past its crosswalks. They are used only
    # for crosswalk use; the reviewed scene file is not changed.
    "prospect_full_run": {"geometry": "prospect_washington_01_scene.json", "crosswalk_study_lines": [],
                          "added_study_lines": [
                              {"id": "study_washington_centerline", "name": "Washington Road centerline", "points": [[651, 0], [718, 1080]]},
                              {"id": "study_prospect_centerline", "name": "Prospect Avenue centerline", "points": [[829, 632], [1915, 610]]}]},
}
COLORS = {"pedestrian": "#25835f", "vehicle": "#d9823b"}
CROSSWALK_COLORS = {True: "#1fb57f", False: "#f08a2c"}  # inside, outside the marked crosswalk
HEAT_BINS = (96, 54)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layer(width: int, height: int):
    """Return a transparent, axis-free figure in registered-frame pixels."""
    figure = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set(xlim=(0, width), ylim=(height, 0))
    axis.axis("off")
    return figure, axis


def trajectory_grid(observed: pd.DataFrame, width: int, height: int,
                    max_gap_seconds: float = DEFAULT_MAX_GAP_SECONDS) -> np.ndarray:
    """Count, for each cell, how many tracks passed through it.

    A track counts once per cell however long it stays, so waiting or parked
    objects do not dominate. Consecutive positions within the gap limit are
    joined and sampled every few pixels so fast movers do not skip cells.
    """
    columns, rows = HEAT_BINS
    cell_w, cell_h = width / columns, height / rows
    ordered = observed.sort_values(["track_id", "timestamp_seconds"])
    track = ordered.track_id.to_numpy()
    x, y, t = (ordered[c].to_numpy(dtype=float) for c in ("center_x", "center_y", "timestamp_seconds"))
    joined = (track[1:] == track[:-1]) & (np.diff(t) <= max_gap_seconds)
    step = min(cell_w, cell_h) / 3
    owners, xs, ys = [track], [x], [y]
    for i in np.flatnonzero(joined):
        samples = int(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]) // step)
        if samples:
            f = np.arange(1, samples + 1) / (samples + 1)
            owners.append(np.full(samples, track[i])); xs.append(x[i] + f * (x[i + 1] - x[i])); ys.append(y[i] + f * (y[i + 1] - y[i]))
    owner, px, py = np.concatenate(owners), np.concatenate(xs), np.concatenate(ys)
    col = np.clip((px // cell_w).astype(int), 0, columns - 1)
    row = np.clip((py // cell_h).astype(int), 0, rows - 1)
    visits = pd.DataFrame({"track": owner, "cell": row * columns + col}).drop_duplicates()
    return np.bincount(visits.cell.to_numpy(), minlength=columns * rows).reshape(rows, columns).astype(float)


def write_layers(observed: pd.DataFrame, output: Path, width: int, height: int) -> None:
    paths = trajectory_paths(observed)
    for name, color in COLORS.items():
        figure, axis = layer(width, height)
        for class_name, x, y in paths:
            if class_name == name:
                axis.plot(x, y, color=color, alpha=0.4, linewidth=2)
        figure.savefig(output / f"{name}_paths.png", transparent=True)
        plt.close(figure)
        grid = trajectory_grid(observed[observed.class_name == name], width, height)
        np.savetxt(output / f"{name}_concentration.csv", grid, fmt="%d", delimiter=",")
        figure, axis = layer(width, height)
        ramp = LinearSegmentedColormap.from_list(name, [color + "30", color + "ff"])
        axis.imshow(np.ma.masked_equal(np.sqrt(grid), 0), extent=(0, width, height, 0), cmap=ramp, aspect="auto", interpolation="nearest")
        figure.savefig(output / f"{name}_concentration.png", transparent=True)
        plt.close(figure)


def write_crosswalk_use(tracks: pd.DataFrame, events: pd.DataFrame, geometry: Path, output: Path, spec: dict) -> dict:
    """Classify pedestrian passes of each road's centerline as inside or outside a marked crosswalk.

    A pass needs only a short continuous piece of track on both sides of the
    line, so it holds up when tracks break partway across the road.
    """
    scene = json.loads(geometry.read_text(encoding="utf-8"))
    added = spec.get("added_study_lines", [])
    if added:
        with tempfile.TemporaryDirectory() as folder:
            study_scene = Path(folder) / "scene.json"
            study_scene.write_text(json.dumps({**scene, "lines": added}), encoding="utf-8")
            events = pd.concat([events, pd.read_csv(write_line_events(tracks, study_scene, Path(folder)))], ignore_index=True)
    ids = spec["crosswalk_study_lines"] + [line["id"] for line in added]
    summary = summarize_crosswalk_use(events, scene, ids)
    drawn = {str(line.get("id")): line.get("points", line.get("line")) for line in scene.get("lines", [])}
    summary["study_lines"] = [{"id": i, "points": drawn[i]} for i in spec["crosswalk_study_lines"]] + [{"id": line["id"], "points": line["points"]} for line in added]
    (output / "crosswalk_use.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def write_crosswalk_layer(observed: pd.DataFrame, geometry: Path, output: Path, width: int, height: int) -> None:
    """Draw pedestrian roadway movements, green inside and orange outside marked crosswalks (picture only)."""
    _, stretches = roadway_crossings(observed, json.loads(geometry.read_text(encoding="utf-8")))
    figure, axis = layer(width, height)
    for inside, x, y in stretches:
        axis.plot(x, y, color=CROSSWALK_COLORS[inside], alpha=0.75, linewidth=2.5)
    figure.savefig(output / "crosswalk_paths.png", transparent=True)
    plt.close(figure)


def derive(run_name: str, spec: dict, destination: Path) -> None:
    run = ROOT / "outputs" / run_name
    geometry = ROOT / "data" / "geometry" / spec["geometry"]
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((run / "run_report.json").read_text(encoding="utf-8"))
    output = destination / run_name
    output.mkdir(parents=True, exist_ok=True)
    tracks = pd.read_parquet(run / "tracks.parquet")
    observed = tracks[tracks.observed.astype(bool)]
    # The case runs did not keep their frame clock. Every processed frame has
    # an observation in both, so observed times recover it; verify that here.
    processed = sorted(observed.timestamp_seconds.round(6).unique().tolist())
    if len(processed) != int(report["frames"]):
        raise ValueError(f"{run_name}: {len(processed)} observed times do not match {report['frames']} processed frames.")
    events = pd.read_csv(write_line_events(tracks, geometry, output))
    write_geometry_summary(tracks, geometry, processed, output, manifest["sample_fps"], spec["crosswalk_study_lines"])
    write_layers(observed, output, manifest["frame"]["width"], manifest["frame"]["height"])
    crosswalk = write_crosswalk_use(tracks, events, geometry, output, spec)
    # Keep geometry_summary.json in step with crosswalk_use.json, which may use
    # added study lines that the scene file does not contain.
    summary_path = output / "geometry_summary.json"
    geometry_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    geometry_summary["marked_crosswalk_use"] = {key: value for key, value in crosswalk.items() if key != "study_lines"}
    summary_path.write_text(json.dumps(geometry_summary, indent=2) + "\n", encoding="utf-8")
    write_crosswalk_layer(observed, geometry, output, manifest["frame"]["width"], manifest["frame"]["height"])
    (output / "derivation.json").write_text(json.dumps({
        "format": "campusflow_derived_metrics_v1", "run": run_name,
        "tracks_sha256": sha256(run / "tracks.parquet"), "geometry_sha256": sha256(geometry),
        "spatial_events_sha256": sha256(ROOT / "src" / "campusflow" / "spatial_events.py"),
        "processed_frames": len(processed),
        "line_events": {"max_gap_seconds": DEFAULT_LINE_MAX_GAP_SECONDS, "boundary_margin_pixels": DEFAULT_LINE_MARGIN_PIXELS,
                        "cooldown_seconds": DEFAULT_LINE_COOLDOWN_SECONDS, "count": int(len(events))},
        "concentration": {"columns": HEAT_BINS[0], "rows": HEAT_BINS[1], "value": "distinct tracks passing through each cell (observed positions joined within the gap limit)", "color_scale": "square root, scaled separately per class and case"},
        "crosswalk_study_line_ids": spec["crosswalk_study_lines"],
    }, indent=2) + "\n", encoding="utf-8")
    print(run_name, "line passes:", len(events))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    output = parser.parse_args().output
    for run_name, spec in CASES.items():
        derive(run_name, spec, output)


if __name__ == "__main__":
    main()
