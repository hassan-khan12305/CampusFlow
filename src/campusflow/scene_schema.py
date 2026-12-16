"""Portable CampusFlow scene-file validation and compatibility normalization."""
from __future__ import annotations

import json
import math
from pathlib import Path


AREA_KINDS = {"building", "solid", "occlusion", "road", "intersection", "crossing"}
AREA_ALIASES = {"crosswalk": "crossing", "roadway": "road", "obstacle": "solid"}
CLASSES = {"pedestrian", "cycle", "vehicle"}


def _point(value: object, width: int, height: int, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must be a two-number point.")
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must contain numbers.") from error
    if not math.isfinite(x) or not math.isfinite(y) or not 0 <= x < width or not 0 <= y < height:
        raise ValueError(f"{label} lies outside the {width}×{height} reference frame.")
    return [x, y]


def _polygon_area(points: list[list[float]]) -> float:
    return abs(sum(points[i][0] * points[(i + 1) % len(points)][1] - points[(i + 1) % len(points)][0] * points[i][1] for i in range(len(points)))) / 2


def validate_scene(scene: dict, *, video_name: str | None = None, width: int | None = None, height: int | None = None) -> dict:
    """Validate then return a normalized, backward-compatible scene dictionary."""
    if scene.get("format") != "campusflow_scene_v1":
        raise ValueError("Scene format must be campusflow_scene_v1.")
    if not isinstance(scene.get("scene_id"), str) or not scene["scene_id"].strip():
        raise ValueError("Scene must have a non-empty scene_id.")
    if scene.get("coordinate_system") != "registered_image_pixels":
        raise ValueError("Scene coordinates must be registered_image_pixels.")
    reference = scene.get("reference")
    if not isinstance(reference, dict):
        raise ValueError("Scene must contain a reference object.")
    try:
        scene_width, scene_height = int(reference["width"]), int(reference["height"])
        timestamp = float(reference["source_timestamp_seconds"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Scene reference requires width, height, and source_timestamp_seconds.") from error
    if scene_width <= 0 or scene_height <= 0 or not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("Scene reference dimensions and timestamp must be valid.")
    if width is not None and height is not None and (scene_width, scene_height) != (width, height):
        raise ValueError("Scene dimensions do not match the input video.")
    source_video = reference.get("source_video")
    if video_name and source_video and source_video != video_name:
        raise ValueError("Scene reference source_video does not match the input video filename.")
    normalized = {**scene, "reference": {**reference, "width": scene_width, "height": scene_height, "source_timestamp_seconds": timestamp}, "areas": [], "lines": []}
    used_ids: set[str] = set()
    for area in scene.get("areas", []):
        if not isinstance(area, dict):
            raise ValueError("Each area must be an object.")
        area_id = str(area.get("id", "")).strip()
        if not area_id or area_id in used_ids:
            raise ValueError("Area and line IDs must be unique and non-empty.")
        used_ids.add(area_id)
        kind = AREA_ALIASES.get(str(area.get("kind", "")).lower(), str(area.get("kind", "")).lower())
        if kind not in AREA_KINDS:
            raise ValueError(f"Unsupported area kind: {area.get('kind')!r}.")
        polygon = [_point(point, scene_width, scene_height, f"Area {area_id}") for point in area.get("polygon", [])]
        if len(polygon) < 3 or _polygon_area(polygon) <= 1e-6:
            raise ValueError(f"Area {area_id} needs a non-degenerate polygon with at least three points.")
        normalized["areas"].append({**area, "id": area_id, "kind": kind, "polygon": polygon})
    for line in scene.get("lines", []):
        if not isinstance(line, dict):
            raise ValueError("Each line must be an object.")
        line_id = str(line.get("id", "")).strip()
        if not line_id or line_id in used_ids:
            raise ValueError("Area and line IDs must be unique and non-empty.")
        used_ids.add(line_id)
        raw_points = line.get("points", line.get("line", []))
        if not isinstance(raw_points, list) or len(raw_points) != 2:
            raise ValueError(f"Line {line_id} needs exactly two endpoints.")
        points = [_point(point, scene_width, scene_height, f"Line {line_id}") for point in raw_points]
        if points[0] == points[1]:
            raise ValueError(f"Line {line_id} endpoints must differ.")
        raw_classes = line.get("classes", line.get("class_restriction", []))
        classes = raw_classes if isinstance(raw_classes, list) else [raw_classes]
        classes = [str(value).lower() for value in classes if str(value).strip()]
        if not set(classes).issubset(CLASSES):
            raise ValueError(f"Line {line_id} has an unsupported class restriction.")
        normalized["lines"].append({**line, "id": line_id, "points": points, "classes": classes})
    return normalized


def load_scene(path: Path, **expected: object) -> dict:
    return validate_scene(json.loads(path.read_text(encoding="utf-8")), **expected)
