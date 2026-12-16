#!/usr/bin/env python3
"""Score the case runs' observed boxes against manually reviewed frames.

The labels were drawn on frames from earlier runs, so each case states how to
align them: a time offset for the trimmed McCosh file, and an image transform
where the registration reference changed (Prospect). Needs the source videos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from campusflow.evaluation import CLASSES, load_reviewed, match_frame, rates  # noqa: E402

CASES = {
    # The current McCosh file starts 50 s into the recording that was labelled.
    "mccosh": {"labels": "mccosh_test", "run": "mccosh_full_run", "video": "DJI_0501.MP4", "label_time_offset": -50.0},
    "prospect": {"labels": "prospect_test", "run": "prospect_full_run", "video": "DJI_0502.MP4", "label_time_offset": 0.0},
}


def frame_at(video: Path, seconds: float) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read {video} at {seconds}s.")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def reference_transform(video: Path, old: float, new: float) -> tuple[np.ndarray, int]:
    """Estimate the affine map from the old reference frame to the new one."""
    first, second = frame_at(video, old), frame_at(video, new)
    points = cv2.goodFeaturesToTrack(first, maxCorners=1500, qualityLevel=0.01, minDistance=10)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(first, second, points, None)
    valid = status.ravel().astype(bool)
    matrix, inliers = cv2.estimateAffinePartial2D(points[valid], moved[valid], method=cv2.RANSAC)
    if matrix is None or int(inliers.sum()) < 50:
        raise RuntimeError("Could not align the labelled reference with the run reference.")
    return matrix, int(inliers.sum())


def evaluate(case: str, spec: dict, labels_root: Path = ROOT / "data" / "manual_labels",
             runs_root: Path = ROOT / "outputs", videos_root: Path = ROOT) -> dict:
    labels = labels_root / spec["labels"]
    run = runs_root / spec["run"]
    manifest = json.loads((labels / "manifest.json").read_text(encoding="utf-8"))
    run_manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    old = float(manifest["registration_reference_seconds"]) + spec["label_time_offset"]
    new = float(run_manifest["registration_reference_seconds"])
    if abs(old - new) <= 0.001:
        matrix, inliers = np.array([[1.0, 0, 0], [0, 1.0, 0]]), None
    else:
        matrix, inliers = reference_transform(videos_root / spec["video"], old, new)
    tracks = pd.read_parquet(run / "tracks.parquet")
    tracks = tracks[tracks.observed.astype(bool)]
    times = np.sort(tracks.timestamp_seconds.unique())
    totals = {name: [0, 0, 0] for name in CLASSES.values()}
    frames = []
    for frame in load_reviewed(labels):
        wanted = frame["timestamp_seconds"] + spec["label_time_offset"]
        nearest = float(times[np.abs(times - wanted).argmin()])
        if abs(nearest - wanted) > 0.06:
            raise ValueError(f"No processed frame near {wanted}s in {case}.")
        rows = tracks[tracks.timestamp_seconds == nearest]
        entry = {"filename": frame["filename"], "run_source_seconds": nearest}
        for class_id, name in CLASSES.items():
            truth = []
            for label_class, (x1, y1, x2, y2) in frame["boxes"]:
                if label_class == class_id:
                    corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]]) @ matrix.T
                    center, scale = corners.mean(axis=0), float(np.hypot(matrix[0, 0], matrix[1, 0]))
                    half_w, half_h = (x2 - x1) * scale / 2, (y2 - y1) * scale / 2
                    truth.append((center[0] - half_w, center[1] - half_h, center[0] + half_w, center[1] + half_h))
            predictions = [(float(r.confidence), (float(r.x1), float(r.y1), float(r.x2), float(r.y2))) for r in rows[rows.class_name == name].itertuples()]
            counts = match_frame(predictions, truth)
            totals[name] = [a + b for a, b in zip(totals[name], counts)]
            entry[name] = dict(zip(("tp", "fp", "fn"), counts))
        frames.append(entry)
    return {
        "format": "campusflow_reviewed_frame_evaluation_v1", "case": case, "run": spec["run"],
        "tracks_sha256": hashlib.sha256((run / "tracks.parquet").read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256((labels / "reviewed.json").read_bytes()).hexdigest(),
        "label_alignment": {"time_offset_seconds": spec["label_time_offset"], "reference_transform": matrix.tolist(), "transform_inliers": inliers},
        "frames_checked": len(frames), "iou_threshold": 0.5,
        "metrics": {name: rates(*counts) for name, counts in totals.items()}, "frames": frames,
        "note": "Observed tracked boxes in reviewed frames only. This does not validate track identity, line passes, or co-occupancy. Review started from model suggestions that were then corrected by hand.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-root", type=Path, default=ROOT / "data" / "manual_labels", help="folder holding mccosh_test/ and prospect_test/")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "outputs", help="folder holding the final run folders")
    parser.add_argument("--videos-root", type=Path, default=ROOT, help="folder holding the source videos")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    output = args.output
    for case, spec in CASES.items():
        report = evaluate(case, spec, args.labels_root, args.runs_root, args.videos_root)
        folder = output / spec["run"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "reviewed_frame_evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(case, report["label_alignment"], json.dumps(report["metrics"]))


if __name__ == "__main__":
    main()
