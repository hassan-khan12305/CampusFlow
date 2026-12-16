"""Reproducible geometry summaries for observed CampusFlow trajectories.

A line pass needs one track to be observed clearly on one side of a finite
line and later clearly on the other side. Points inside the small boundary
margin are ambiguous: they are skipped rather than ending the pass, because
people usually move only a pixel or two between frames. A long observation gap
resets the track. Passes are not unique people or vehicles.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


DEFAULT_MAX_GAP_SECONDS = 0.5  # breaks drawn paths and roadway stretches
# Line passes allow a longer break: in crowds the tracker often loses a person
# for a moment mid-crossing, and 0.5 s dropped many real crosswalk crossings.
DEFAULT_LINE_MAX_GAP_SECONDS = 1.0
DEFAULT_LINE_MARGIN_PIXELS = 2.0
DEFAULT_LINE_COOLDOWN_SECONDS = 1.0
DEFAULT_CROSSWALK_EDGE_PIXELS = 5.0

# Older scene files express a class restriction through the line kind.
LINE_KIND_CLASSES = {"pedestrian_line": "pedestrian", "vehicle_line": "vehicle"}


def _as_point(value: object) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _cross(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _subtract(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return a[0] - b[0], a[1] - b[1]


def _signed_distance(a: tuple[float, float], b: tuple[float, float], point: tuple[float, float]) -> float:
    vector = _subtract(b, a)
    return _cross(vector, _subtract(point, a)) / math.hypot(*vector)


def _intersection(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> tuple[float, float] | None:
    """Return an intersection only when both finite segments meet."""
    r, s = _subtract(b, a), _subtract(d, c)
    denominator = _cross(r, s)
    if abs(denominator) < 1e-9:
        return None
    difference = _subtract(c, a)
    t, u = _cross(difference, s) / denominator, _cross(difference, r) / denominator
    if not 0.0 <= t <= 1.0 or not 0.0 <= u <= 1.0:
        return None
    return a[0] + t * r[0], a[1] + t * r[1]


def _class_allowed(line: dict[str, object], row: object) -> bool:
    """Honor ``classes`` (names or numeric IDs), then the older line ``kind``."""
    allowed = line.get("classes", line.get("class_restriction"))
    if allowed in (None, "", []):
        allowed = LINE_KIND_CLASSES.get(str(line.get("kind", "")))
        if allowed is None:
            return True
    values = allowed if isinstance(allowed, list) else [allowed]
    class_id, class_name = int(row.class_id), str(row.class_name)
    for value in values:
        if isinstance(value, (int, float)) and int(value) == class_id:
            return True
        if str(value).strip().lower() in {class_name.lower(), str(class_id)}:
            return True
    return False


def trajectory_paths(observed: pd.DataFrame, max_gap_seconds: float = DEFAULT_MAX_GAP_SECONDS) -> list[tuple[str, list[float], list[float]]]:
    """Return drawable (class, x, y) paths, split wherever observation lapses."""
    ordered = observed.sort_values(["track_id", "timestamp_seconds"])
    lapse = ordered.groupby("track_id").timestamp_seconds.diff() > max_gap_seconds
    new_path = lapse | ordered.track_id.ne(ordered.track_id.shift())
    return [(str(group.class_name.iloc[0]), group.center_x.tolist(), group.center_y.tolist())
            for _, group in ordered.groupby(new_path.cumsum(), sort=False) if len(group) > 1]


def write_line_events(
    tracks: pd.DataFrame,
    geometry: Path,
    output: Path,
    max_gap_seconds: float = DEFAULT_LINE_MAX_GAP_SECONDS,
    boundary_margin_pixels: float = DEFAULT_LINE_MARGIN_PIXELS,
    cooldown_seconds: float = DEFAULT_LINE_COOLDOWN_SECONDS,
) -> Path:
    """Write one de-duplicated directional event for each observed line pass."""
    if max_gap_seconds <= 0 or boundary_margin_pixels < 0 or cooldown_seconds < 0:
        raise ValueError("Line-event gap, margin, and cooldown must be non-negative (gap positive).")
    scene = json.loads(geometry.read_text(encoding="utf-8"))
    lines = []
    for line in scene.get("lines", []):
        points = line.get("points", line.get("line", []))
        if not isinstance(points, list) or len(points) != 2:
            continue
        a, b = _as_point(points[0]), _as_point(points[1])
        if a is not None and b is not None and a != b:
            lines.append((line, a, b))
    events: list[dict[str, object]] = []
    observed = tracks[tracks.observed.astype(bool)].sort_values(["track_id", "timestamp_seconds"])
    for track_id, group in observed.groupby("track_id", sort=False):
        rows = list(group.itertuples())
        for line, a, b in lines:
            if not _class_allowed(line, rows[0]):
                continue
            line_id = str(line.get("id", "line"))
            side = 0  # last side seen clearly outside the margin: -1, 0 (none yet), or 1
            crossing: tuple[float, float] | None = None
            crossing_gap = 0.0
            last_event = -math.inf
            previous = None
            for current in rows:
                timestamp = float(current.timestamp_seconds)
                point = float(current.center_x), float(current.center_y)
                if previous is not None:
                    gap = timestamp - previous[0]
                    if gap > max_gap_seconds:
                        side, crossing = 0, None
                    elif side:
                        hit = _intersection(previous[1], point, a, b)
                        if hit is not None:
                            crossing, crossing_gap = hit, gap
                previous = timestamp, point
                distance = _signed_distance(a, b, point)
                if abs(distance) <= boundary_margin_pixels:
                    continue
                new_side = 1 if distance > 0 else -1
                if side and new_side != side and crossing is not None and timestamp - last_event >= cooldown_seconds:
                    last_event = timestamp
                    events.append({
                        "track_id": int(track_id), "class_id": int(current.class_id), "class_name": str(current.class_name),
                        "line_id": line_id, "line_name": str(line.get("name", line.get("label", line_id))),
                        "timestamp_seconds": timestamp, "gap_seconds": crossing_gap, "crossing_x": crossing[0], "crossing_y": crossing[1],
                        "direction": "negative_to_positive" if new_side > 0 else "positive_to_negative",
                    })
                side, crossing = new_side, None
    events.sort(key=lambda event: (event["timestamp_seconds"], event["track_id"], event["line_id"]))
    destination = output / "line_events.csv"
    columns = ["track_id", "class_id", "class_name", "line_id", "line_name", "timestamp_seconds", "gap_seconds", "crossing_x", "crossing_y", "direction"]
    pd.DataFrame(events, columns=columns).to_csv(destination, index=False)
    return destination


def _inside(point: tuple[float, float], polygon: list[list[float]]) -> bool:
    """Return whether a point lies in an image-coordinate polygon."""
    x, y = point
    inside = False
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        x1, y1, x2, y2 = float(start[0]), float(start[1]), float(end[0]), float(end[1])
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _edge_distance(point: tuple[float, float], polygon: list[list[float]]) -> float:
    """Return the distance from a point to the nearest polygon edge."""
    nearest = math.inf
    for index, start in enumerate(polygon):
        a = float(start[0]), float(start[1])
        end = polygon[(index + 1) % len(polygon)]
        vector = _subtract((float(end[0]), float(end[1])), a)
        length = vector[0] ** 2 + vector[1] ** 2
        offset = _subtract(point, a)
        t = max(0.0, min(1.0, (offset[0] * vector[0] + offset[1] * vector[1]) / length)) if length else 0.0
        nearest = min(nearest, math.hypot(offset[0] - t * vector[0], offset[1] - t * vector[1]))
    return nearest


def summarize_crosswalk_use(
    events: pd.DataFrame,
    scene: dict,
    study_line_ids: list[str],
    edge_margin_pixels: float = DEFAULT_CROSSWALK_EDGE_PIXELS,
) -> dict[str, object]:
    """Classify pedestrian passes of reviewed lines as marked, outside, or uncertain.

    ``study_line_ids`` must name lines that extend across both the marked
    crosswalk and the roadway beside it. Location is where the track met the
    line, not the whole path. Passes close to a crosswalk edge or off the
    mapped roadway are uncertain and excluded from the fraction.
    """
    roads = [area["polygon"] for area in scene.get("areas", []) if area.get("kind") in ("road", "roadway")]
    crosswalks = [area["polygon"] for area in scene.get("areas", []) if area.get("kind") in ("crossing", "crosswalk")]
    if not study_line_ids:
        return {"available": False, "reason": "No reviewed line covers both the marked crosswalk and the roadway beside it. A line across a crosswalk alone cannot estimate crosswalk use."}
    if not roads or not crosswalks:
        return {"available": False, "reason": "Roadway and marked-crosswalk polygons are both required."}
    counts = {"marked": 0, "outside_marked": 0, "uncertain": 0}
    selected = events[events.line_id.isin(study_line_ids) & events.class_name.eq("pedestrian")]
    for row in selected.itertuples():
        point = float(row.crossing_x), float(row.crossing_y)
        near_edge = min(_edge_distance(point, polygon) for polygon in crosswalks) <= edge_margin_pixels
        if near_edge or not any(_inside(point, polygon) for polygon in roads):
            counts["uncertain"] += 1
        elif any(_inside(point, polygon) for polygon in crosswalks):
            counts["marked"] += 1
        else:
            counts["outside_marked"] += 1
    classified = counts["marked"] + counts["outside_marked"]
    return {
        "available": True, "line_ids": list(study_line_ids), **counts,
        "eligible_passes": int(len(selected)), "classified_passes": classified,
        "marked_fraction_of_classified": counts["marked"] / classified if classified else None,
        "edge_margin_pixels": edge_margin_pixels,
        "definition": "Observed pedestrian passes of the study line, classified by where the track met the line. Passes near a crosswalk edge or off the mapped roadway are uncertain. This covers only the roadway section the line spans, and passes are not unique people or verified complete crossings.",
    }


ROADWAY_KINDS = ("road", "intersection", "crossing")
DEFAULT_ROADWAY_MIN_SECONDS = 1.0


def roadway_crossings(
    observed: pd.DataFrame,
    scene: dict,
    max_gap_seconds: float = DEFAULT_MAX_GAP_SECONDS,
    min_seconds: float = DEFAULT_ROADWAY_MIN_SECONDS,
) -> tuple[dict[str, object], list[tuple[bool, list[float], list[float]]]]:
    """Count pedestrian movements through the roadway, inside or outside marked crosswalks.

    A movement is one stretch of a pedestrian track that stays inside the mapped
    roadway (road, intersection, and crossing areas) for at least
    ``min_seconds`` with no observation gap over ``max_gap_seconds``. It counts
    as inside the marked crosswalk when at least half of its positions fall in a
    crossing area. Movements are track stretches, not unique people or crossings:
    tracks often break partway across a road, so use this for drawing and count
    crossings with ``summarize_crosswalk_use`` on a centerline instead.
    Returns the summary and the drawable (inside, x, y) stretches.
    """
    areas = scene.get("areas", [])
    roadway = [area["polygon"] for area in areas if area.get("kind") in ROADWAY_KINDS]
    crossings = [area["polygon"] for area in areas if area.get("kind") == "crossing"]
    if not roadway or not crossings:
        return {"available": False, "reason": "The scene has no mapped roadway and crosswalk areas."}, []
    people = observed[observed.class_name == "pedestrian"].sort_values(["track_id", "timestamp_seconds"])
    points = list(zip(people.center_x.astype(float), people.center_y.astype(float)))
    in_road = pd.Series([any(_inside(point, polygon) for polygon in roadway) for point in points], index=people.index, dtype=bool)
    in_walk = pd.Series([any(_inside(point, polygon) for polygon in crossings) for point in points], index=people.index, dtype=bool)
    lapse = people.groupby("track_id").timestamp_seconds.diff() > max_gap_seconds
    new_stretch = lapse | people.track_id.ne(people.track_id.shift()) | in_road.ne(in_road.shift())
    stretches: list[tuple[bool, list[float], list[float]]] = []
    for _, group in people.groupby(new_stretch.cumsum(), sort=False):
        if not in_road[group.index[0]] or group.timestamp_seconds.iloc[-1] - group.timestamp_seconds.iloc[0] < min_seconds:
            continue
        stretches.append((bool(in_walk[group.index].mean() >= 0.5), group.center_x.tolist(), group.center_y.tolist()))
    inside = sum(1 for marked, _, _ in stretches if marked)
    return {
        "available": True, "inside_marked": inside, "outside_marked": len(stretches) - inside,
        "min_seconds": min_seconds, "max_gap_seconds": max_gap_seconds,
        "definition": "Stretches of one pedestrian track that stay in the mapped roadway for at least "
                      f"{min_seconds:g} s; inside when at least half of the positions are in a marked crosswalk.",
    }, stretches


def write_geometry_summary(
    tracks: pd.DataFrame,
    geometry: Path,
    processed_timestamps: list[float],
    output: Path,
    sample_fps: float = 10.0,
    crosswalk_study_line_ids: list[str] | None = None,
) -> Path:
    """Write conservative intersection co-occupancy and geometry availability.

    Co-occupancy is simultaneous observed presence of at least one pedestrian
    and one vehicle in the same user-drawn intersection polygon. It is not a
    conflict, near miss, or safety measure. Crosswalk use stays unavailable
    unless a reviewed study line is named here or flagged in the scene file with
    ``"crosswalk_study_line": true``. It reads ``line_events.csv`` in ``output``.
    """
    scene = json.loads(geometry.read_text(encoding="utf-8"))
    intersections = [area for area in scene.get("areas", []) if area.get("kind") == "intersection"]
    observed = tracks[tracks.observed.astype(bool)]
    observed = observed.copy()
    observed["_time_key"] = observed.timestamp_seconds.round(6)
    by_time = {float(timestamp): group for timestamp, group in observed.groupby("_time_key", sort=False)}
    summary: list[dict[str, object]] = []
    for area in intersections:
        polygon = area.get("polygon", [])
        qualifying: list[tuple[int, float]] = []
        for frame_index, timestamp in enumerate(processed_timestamps):
            rows = by_time.get(round(float(timestamp), 6))
            if rows is None:
                continue
            classes = {
                str(row.class_name)
                for row in rows.itertuples()
                if _inside((float(row.center_x), float(row.center_y)), polygon)
            }
            if {"pedestrian", "vehicle"}.issubset(classes):
                qualifying.append((int(frame_index), float(timestamp)))
        episodes: list[dict[str, float | int]] = []
        for frame_index, timestamp in qualifying:
            if (not episodes or frame_index != int(episodes[-1]["end_frame"]) + 1
                    or timestamp - float(episodes[-1]["end_seconds"]) > 1.5 / sample_fps):
                episodes.append({"start_frame": frame_index, "end_frame": frame_index, "start_seconds": timestamp, "end_seconds": timestamp})
            else:
                episodes[-1]["end_frame"] = frame_index
                episodes[-1]["end_seconds"] = timestamp
        for episode in episodes:
            episode["duration_seconds"] = round(float(episode["end_seconds"]) - float(episode["start_seconds"]) + 1 / sample_fps, 3)
        eligible = len(processed_timestamps)
        summary.append({
            "area_id": str(area.get("id", "intersection")), "area_name": str(area.get("name", area.get("label", area.get("id", "intersection")))),
            "eligible_processed_frames": eligible, "cooccupancy_frames": len(qualifying),
            "cooccupancy_fraction": len(qualifying) / eligible if eligible else None,
            "episodes": episodes, "episode_count": len(episodes),
            "definition": "At least one observed pedestrian and one observed vehicle inside this intersection polygon in the same processed frame. This is co-occupancy, not a conflict or safety measure.",
        })
    study_lines = list(crosswalk_study_line_ids or [
        str(line.get("id")) for line in scene.get("lines", []) if line.get("crosswalk_study_line") is True
    ])
    events_path = output / "line_events.csv"
    if study_lines and not events_path.is_file():
        raise FileNotFoundError("Write line events before summarizing crosswalk use.")
    events = pd.read_csv(events_path) if study_lines else pd.DataFrame()
    payload = {
        "format": "campusflow_geometry_summary_v1",
        "intersection_cooccupancy": summary,
        "marked_crosswalk_use": summarize_crosswalk_use(events, scene, study_lines),
    }
    destination = output / "geometry_summary.json"
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return destination
