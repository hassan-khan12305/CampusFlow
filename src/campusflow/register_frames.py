"""Register a short fixed-view frame sequence to its first frame."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from campusflow.config import load_config


def register_frames(config_path: str | Path, frames_dir: str | Path, reference_seconds: float | None = None) -> Path:
    config, root = load_config(config_path)
    source = Path(frames_dir).resolve()
    manifest = list(csv.DictReader((source / "frames.csv").open(encoding="utf-8")))
    if not manifest:
        raise ValueError("Frame manifest is empty.")
    if reference_seconds is None:
        reference_color = cv2.imread(str(source / manifest[0]["filename"]))
    else:
        capture = cv2.VideoCapture(str(root / config["video"]["path"]))
        capture.set(cv2.CAP_PROP_POS_MSEC, reference_seconds * 1000)
        ok, reference_color = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"Could not read reference frame at {reference_seconds}s.")
    if reference_color is None:
        raise RuntimeError("Could not read reference frame.")
    reference = cv2.cvtColor(reference_color, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(reference, maxCorners=1500, qualityLevel=0.01, minDistance=10)
    if points is None:
        raise RuntimeError("Could not find fixed visual features for registration.")
    height, width = reference.shape
    transforms: list[np.ndarray] = []
    diagnostics: list[dict[str, object]] = []
    for position, item in enumerate(manifest):
        if position % 100 == 0:
            print(f"Registering frame {position + 1}/{len(manifest)}", flush=True)
        color = cv2.imread(str(source / item["filename"]))
        if color is None:
            raise RuntimeError(f"Could not read {item['filename']}")
        current = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(reference, current, points, None)
        if tracked is None or status is None:
            raise RuntimeError(f"Feature tracking failed on {item['filename']}")
        valid = status.ravel().astype(bool)
        if valid.sum() < 4:
            raise RuntimeError(f"Too few matching features to register {item['filename']} at {item['timestamp_seconds']}s.")
        reference_to_current, inliers = cv2.estimateAffinePartial2D(points[valid], tracked[valid], method=cv2.RANSAC)
        if reference_to_current is None:
            raise RuntimeError(f"Could not estimate image transform for {item['filename']}")
        current_to_reference = cv2.invertAffineTransform(reference_to_current)
        transforms.append(current_to_reference)
        diagnostics.append(
            {
                "filename": item["filename"],
                "timestamp_seconds": item["timestamp_seconds"],
                "translation_x_px": float(reference_to_current[0, 2]),
                "translation_y_px": float(reference_to_current[1, 2]),
                "feature_inliers": int(inliers.sum()) if inliers is not None else 0,
            }
        )

    scene_id = config["project"]["scene_id"]
    output_dir = root / "outputs" / "registered" / scene_id / source.name
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_mask = np.full((height, width), 255, dtype=np.uint8)
    for item, transform in zip(manifest, transforms, strict=True):
        color = cv2.imread(str(source / item["filename"]))
        registered = cv2.warpAffine(color, transform, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        cv2.imwrite(str(output_dir / item["filename"]), registered, [cv2.IMWRITE_JPEG_QUALITY, 95])
        source_mask = np.full((height, width), 255, dtype=np.uint8)
        valid_mask &= cv2.warpAffine(source_mask, transform, (width, height), flags=cv2.INTER_NEAREST, borderValue=0)
    with (output_dir / "frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["frame_index", "timestamp_seconds", "filename"])
        writer.writeheader(); writer.writerows(manifest)
    cv2.imwrite(str(output_dir / "shared_valid_region.png"), valid_mask)
    Path(output_dir / "registration.csv").write_text(
        "filename,timestamp_seconds,translation_x_px,translation_y_px,feature_inliers\n" +
        "\n".join(
            f"{row['filename']},{row['timestamp_seconds']},{row['translation_x_px']},{row['translation_y_px']},{row['feature_inliers']}" for row in diagnostics
        ) + "\n", encoding="utf-8"
    )
    (output_dir / "registration_metadata.json").write_text(json.dumps({"reference_frame": manifest[0]["filename"] if reference_seconds is None else None, "reference_timestamp_seconds": float(manifest[0]["timestamp_seconds"]) if reference_seconds is None else reference_seconds, "width": width, "height": height, "shared_valid_fraction": float((valid_mask > 0).mean()), "low_inlier_frames": sum(int(row["feature_inliers"]) < 50 for row in diagnostics)}, indent=2) + "\n", encoding="utf-8")
    low_inlier_frames = sum(int(row["feature_inliers"]) < 50 for row in diagnostics)
    if low_inlier_frames:
        print(f"Warning: {low_inlier_frames} frames had fewer than 50 registration inliers; inspect this section's alignment.", flush=True)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--frames-dir", required=True)
    args = parser.parse_args()
    output = register_frames(args.config, args.frames_dir)
    print(f"Wrote registered frames to {output}")


if __name__ == "__main__":
    main()
