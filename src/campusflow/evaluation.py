"""Score observed boxes against manually reviewed frames.

Only reviewed labels count as truth. ``model_suggestions.json`` files hold the model's
own suggestions, so scoring against them would be circular.
"""
from __future__ import annotations

import json
from pathlib import Path

CLASSES = {0: "pedestrian", 2: "vehicle"}
Box = tuple[float, float, float, float]


def box_iou(a: Box, b: Box) -> float:
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def match_frame(predictions: list[tuple[float, Box]], truth: list[Box], iou: float = 0.5) -> tuple[int, int, int]:
    """Greedily match one class in one frame; return (tp, fp, fn)."""
    remaining = list(truth)
    matched = 0
    for _, box in sorted(predictions, key=lambda item: item[0], reverse=True):
        scores = [box_iou(box, target) for target in remaining]
        if scores and max(scores) >= iou:
            remaining.pop(scores.index(max(scores)))
            matched += 1
    return matched, len(predictions) - matched, len(remaining)


def rates(tp: int, fp: int, fn: int) -> dict[str, float | int | None]:
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def load_reviewed(folder: Path) -> list[dict]:
    """Return reviewed frames as ``{filename, timestamp_seconds, boxes}``."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    path = folder / "reviewed.json"
    if not path.is_file():
        raise FileNotFoundError(f"Reviewed labels are missing: {path}. Do not substitute model_suggestions.json.")
    reviewed = json.loads(path.read_text(encoding="utf-8"))
    if reviewed.get("source_study_sha256") != manifest.get("source_study_sha256"):
        raise ValueError("Reviewed labels and frame manifest belong to different runs.")
    images = {item["filename"]: item for item in manifest["images"]}
    if not set(reviewed["annotations"]).issubset(images):
        raise ValueError("Reviewed labels name frames that are not in the manifest.")
    return [
        {"filename": name, "timestamp_seconds": float(images[name]["timestamp_seconds"]),
         "boxes": [(int(b["class_id"]), (float(b["x"]), float(b["y"]), float(b["x"]) + float(b["width"]), float(b["y"]) + float(b["height"]))) for b in boxes]}
        for name, boxes in sorted(reviewed["annotations"].items())
    ]
