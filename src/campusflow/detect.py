"""Run a reproducible first-pass pedestrian detector on extracted frames."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from campusflow.config import load_config


def _class_ids(model_names: dict[int, str] | list[str], wanted_names: list[str]) -> list[int]:
    """Resolve configured class names against the model's label map."""
    names = model_names if isinstance(model_names, dict) else dict(enumerate(model_names))
    normalized = {str(name).lower(): int(index) for index, name in names.items()}
    missing = [name for name in wanted_names if name.lower() not in normalized]
    if missing:
        raise ValueError(f"Model does not contain configured class(es): {', '.join(missing)}")
    return [normalized[name.lower()] for name in wanted_names]


def _draw_detections(image_path: Path, detections: list[dict[str, object]], destination: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not read extracted frame: {image_path}")
    for item in detections:
        x1, y1, x2, y2 = (int(float(item[key])) for key in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 2)
        label = f"{item['class_name']} {float(item['confidence']):.2f}"
        cv2.putText(image, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), image, [cv2.IMWRITE_JPEG_QUALITY, 95])


def _tile_origins(length: int, tile_size: int, overlap: float) -> list[int]:
    """Return crop origins that fully cover one image dimension."""
    if length <= tile_size:
        return [0]
    stride = max(1, round(tile_size * (1 - overlap)))
    last_origin = length - tile_size
    origins = list(range(0, last_origin + 1, stride))
    if origins[-1] != last_origin:
        origins.append(last_origin)
    return origins


def _nms(candidates: list[dict[str, float | int]], iou_threshold: float) -> list[dict[str, float | int]]:
    """Remove duplicate global-coordinate boxes produced in overlapping tiles."""
    selected: list[dict[str, float | int]] = []
    for candidate in sorted(candidates, key=lambda item: float(item["confidence"]), reverse=True):
        keep = True
        for accepted in selected:
            if candidate["class_id"] != accepted["class_id"]:
                continue
            left = max(float(candidate["x1"]), float(accepted["x1"]))
            top = max(float(candidate["y1"]), float(accepted["y1"]))
            right = min(float(candidate["x2"]), float(accepted["x2"]))
            bottom = min(float(candidate["y2"]), float(accepted["y2"]))
            intersection = max(0.0, right - left) * max(0.0, bottom - top)
            candidate_area = (float(candidate["x2"]) - float(candidate["x1"])) * (
                float(candidate["y2"]) - float(candidate["y1"])
            )
            accepted_area = (float(accepted["x2"]) - float(accepted["x1"])) * (
                float(accepted["y2"]) - float(accepted["y1"])
            )
            union = candidate_area + accepted_area - intersection
            if union and intersection / union >= iou_threshold:
                keep = False
                break
        if keep:
            selected.append(candidate)
    return selected


def _tiled_detections(
    model: object,
    image_path: Path,
    class_ids: list[int],
    confidence: float,
    iou: float,
    image_size: int,
    tile_size: int,
    tile_overlap: float,
    device: str | None = None,
    tile_batch_size: int = 24,
) -> list[dict[str, float | int]]:
    """Detect one image through the batched tiled inference path."""
    return _tiled_detections_batch(
        model, [image_path], class_ids, confidence, iou, image_size, tile_size,
        tile_overlap, device, tile_batch_size,
    )[0]


def _tiled_detections_batch(
    model: object,
    image_paths: list[Path],
    class_ids: list[int],
    confidence: float,
    iou: float,
    image_size: int,
    tile_size: int,
    tile_overlap: float,
    device: str | None,
    tile_batch_size: int,
) -> list[list[dict[str, float | int]]]:
    """Batch tiles from consecutive frames without mixing frame-level NMS.

    Video frames are independent detector inputs, but a T4 is underutilized
    when only one frame's 6--8 tiles are sent at a time.  We therefore batch
    tiles across a small group of frames, retain each tile's source-frame
    offset, and apply the same class-aware NMS independently afterward.
    """
    if tile_batch_size < 1:
        raise ValueError("tile_batch_size must be at least one")
    tiles: list[np.ndarray] = []
    offsets: list[tuple[int, int, int]] = []
    candidates: list[list[dict[str, float | int]]] = [[] for _ in image_paths]
    for frame_position, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Could not read extracted frame: {image_path}")
        height, width = image.shape[:2]
        for top in _tile_origins(height, tile_size, tile_overlap):
            for left in _tile_origins(width, tile_size, tile_overlap):
                tiles.append(image[top : min(top + tile_size, height), left : min(left + tile_size, width)])
                offsets.append((frame_position, left, top))

    use_half = device is not None and str(device).lower() != "cpu"
    for start in range(0, len(tiles), tile_batch_size):
        stop = min(start + tile_batch_size, len(tiles))
        result_iterator = model(
            tiles[start:stop], stream=True, conf=confidence, iou=iou,
            classes=class_ids, imgsz=image_size, device=device, quantize=16 if use_half else None,
            verbose=False,
        )
        for result, (frame_position, left, top) in zip(result_iterator, offsets[start:stop], strict=True):
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
                candidates[frame_position].append(
                    {
                        "class_id": int(box.cls[0].item()),
                        "confidence": float(box.conf[0].item()),
                        "x1": x1 + left,
                        "y1": y1 + top,
                        "x2": x2 + left,
                        "y2": y2 + top,
                    }
                )
    return [_nms(frame_candidates, iou) for frame_candidates in candidates]


def _format_rows(
    frame_meta: dict[str, str], candidates: list[dict[str, float | int]], names: dict[int, str]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for detection_id, candidate in enumerate(candidates):
        x1, y1, x2, y2 = (float(candidate[key]) for key in ("x1", "y1", "x2", "y2"))
        class_id = int(candidate["class_id"])
        rows.append(
            {
                "frame_index": int(frame_meta["frame_index"]),
                "timestamp_seconds": float(frame_meta["timestamp_seconds"]),
                "filename": frame_meta["filename"],
                "detection_id": detection_id,
                "class_id": class_id,
                "class_name": names[class_id],
                "confidence": float(candidate["confidence"]),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "center_x": (x1 + x2) / 2,
                "center_y": (y1 + y2) / 2,
                "bottom_center_x": (x1 + x2) / 2,
                "bottom_center_y": y2,
            }
        )
    return rows


def detect_frames(
    config_path: str | Path,
    frames_dir: str | Path,
    annotate_every: int,
    confidence: float | None = None,
    image_size: int | None = None,
    every_nth_frame: int = 1,
    run_name: str | None = None,
    tile_size: int | None = None,
    tile_overlap: float = 0.20,
) -> Path:
    """Detect configured classes and write tabular and visual QA artefacts."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("Install project requirements before running detection.") from error

    config, root = load_config(config_path)
    frames_path = Path(frames_dir).resolve()
    manifest_path = frames_path / "frames.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frame manifest was not found: {manifest_path}")
    manifest = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    if not manifest:
        raise ValueError("The frame manifest has no rows.")
    if every_nth_frame < 1:
        raise ValueError("every_nth_frame must be at least 1.")
    if tile_size is not None and tile_size < 64:
        raise ValueError("tile_size must be at least 64 pixels.")
    if not 0 <= tile_overlap < 1:
        raise ValueError("tile_overlap must be in the interval [0, 1).")
    manifest = manifest[::every_nth_frame]

    detector = config["processing"]["detector"]
    model = YOLO(detector["model"])
    class_ids = _class_ids(model.names, list(detector["classes"]))
    specialist_path = detector.get("pedestrian_specialist")
    specialist = YOLO(specialist_path) if specialist_path else None
    specialist_class = _class_ids(specialist.names, ["pedestrian"])[0] if specialist else None
    pedestrian_class = _class_ids(model.names, ["pedestrian"])[0]
    scene_id = config["project"]["scene_id"]
    clip_id = frames_path.name
    output_name = f"{clip_id}__{run_name}" if run_name else clip_id
    output_dir = root / "outputs" / "detections" / scene_id / output_name
    annotated_dir = output_dir / "annotated_frames"
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_files = [str(frames_path / item["filename"]) for item in manifest]
    rows: list[dict[str, object]] = []
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    resolved_confidence = confidence if confidence is not None else float(detector["confidence"])
    resolved_image_size = image_size or int(detector.get("image_size", 640))
    device = detector.get("device")
    use_half = device is not None and str(device).lower() != "cpu"
    if tile_size is None:
        result_iterator = zip(
            manifest,
            model(
                frame_files,
                stream=True,
                conf=resolved_confidence,
                iou=float(detector["iou"]),
                classes=class_ids,
                imgsz=resolved_image_size,
                device=device,
                quantize=16 if use_half else None,
                verbose=False,
            ),
            strict=True,
        )
        frame_candidates = (
            (
                frame_meta,
                [
                    {
                        "class_id": int(box.cls[0].item()),
                        "confidence": float(box.conf[0].item()),
                        "x1": float(box.xyxy[0][0].item()),
                        "y1": float(box.xyxy[0][1].item()),
                        "x2": float(box.xyxy[0][2].item()),
                        "y2": float(box.xyxy[0][3].item()),
                    }
                    for box in result.boxes
                ]
                if result.boxes is not None
                else [],
            )
            for frame_meta, result in result_iterator
        )
    else:
        tile_batch_size = int(detector.get("tile_batch_size", 24))
        frame_batch_size = int(detector.get("tile_frame_batch_size", 8))
        if frame_batch_size < 1:
            raise ValueError("tile_frame_batch_size must be at least one")

        def tiled_frame_candidates():
            for start in range(0, len(manifest), frame_batch_size):
                frame_batch = manifest[start : start + frame_batch_size]
                detections_batch = _tiled_detections_batch(
                    model,
                    [frames_path / item["filename"] for item in frame_batch],
                    class_ids,
                    resolved_confidence,
                    float(detector["iou"]),
                    resolved_image_size,
                    tile_size,
                    tile_overlap,
                    device,
                    tile_batch_size,
                )
                yield from zip(frame_batch, detections_batch, strict=True)

        frame_candidates = tiled_frame_candidates()

    for position, (frame_meta, candidates) in enumerate(frame_candidates):
        if position % 50 == 0:
            print(f"Detecting frame {position + 1}/{len(manifest)}", flush=True)
        if specialist is not None:
            image = cv2.imread(str(frames_path / frame_meta["filename"]))
            if image is None:
                raise RuntimeError(f"Cannot read {frame_meta['filename']}")
            x, y, w, h = detector.get("specialist_crop", [0, 380, 760, 570])
            result = specialist(image[y:y+h, x:x+w], conf=resolved_confidence,
                                iou=float(detector["iou"]), classes=[specialist_class],
                                imgsz=resolved_image_size, device=device, quantize=16 if use_half else None, verbose=False)[0]
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                    candidates.append({"class_id": pedestrian_class, "confidence": float(box.conf[0].item()),
                                       "x1": x1+x, "y1": y1+y, "x2": x2+x, "y2": y2+y})
            candidates = _nms(candidates, float(detector["iou"]))
        frame_rows = _format_rows(frame_meta, candidates, names)
        rows.extend(frame_rows)

        if annotate_every > 0 and int(frame_meta["frame_index"]) % annotate_every == 0:
            _draw_detections(frames_path / frame_meta["filename"], frame_rows, annotated_dir / frame_meta["filename"])

    columns = [
        "frame_index", "timestamp_seconds", "filename", "detection_id", "class_id", "class_name",
        "confidence", "x1", "y1", "x2", "y2", "center_x", "center_y", "bottom_center_x", "bottom_center_y",
    ]
    detections = pd.DataFrame(rows, columns=columns)
    detections.to_parquet(output_dir / "detections.parquet", index=False)
    counts = (
        detections.groupby(["frame_index", "timestamp_seconds"], as_index=False)
        .size()
        .rename(columns={"size": "detection_count"})
    )
    # Preserve zero-detection frames in the quality-assurance count output.
    counts = pd.DataFrame(manifest)[["frame_index", "timestamp_seconds"]].astype(
        {"frame_index": int, "timestamp_seconds": float}
    ).merge(counts, on=["frame_index", "timestamp_seconds"], how="left").fillna({"detection_count": 0})
    counts["detection_count"] = counts["detection_count"].astype(int)
    counts.to_csv(output_dir / "detection_counts.csv", index=False)
    run_metadata = {
        "model": detector["model"],
        "confidence": resolved_confidence,
        "iou": float(detector["iou"]),
        "image_size": resolved_image_size,
        "tile_size": tile_size,
        "tile_overlap": tile_overlap if tile_size else None,
        "tile_batch_size": int(detector.get("tile_batch_size", 24)) if tile_size else None,
        "tile_frame_batch_size": int(detector.get("tile_frame_batch_size", 8)) if tile_size else None,
        "device": device,
        "every_nth_frame": every_nth_frame,
        "input_frames": len(manifest),
        "source_frames_directory": str(frames_path.relative_to(root)),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--frames-dir", required=True, help="Directory created by extract_frames.")
    parser.add_argument(
        "--annotate-every",
        type=int,
        default=25,
        help="Write one annotated QA image per N sampled frames; 0 disables annotations.",
    )
    parser.add_argument("--confidence", type=float, default=None, help="Override the configured confidence threshold.")
    parser.add_argument("--image-size", type=int, default=None, help="Override the model inference size in pixels.")
    parser.add_argument("--every-nth-frame", type=int, default=1, help="Evaluate every Nth extracted frame.")
    parser.add_argument("--run-name", default=None, help="Suffix output directory to preserve experiment results.")
    parser.add_argument("--tile-size", type=int, default=None, help="Run inference on square crops of this size.")
    parser.add_argument("--tile-overlap", type=float, default=0.20, help="Fractional overlap between adjacent tiles.")
    args = parser.parse_args()
    output_dir = detect_frames(
        args.config,
        args.frames_dir,
        args.annotate_every,
        args.confidence,
        args.image_size,
        args.every_nth_frame,
        args.run_name,
        args.tile_size,
        args.tile_overlap,
    )
    print(f"Wrote detections to {output_dir}")


if __name__ == "__main__":
    main()
