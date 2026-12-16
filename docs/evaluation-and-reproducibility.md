# Evaluation and reproducibility

## Accuracy

Both results below were produced with notebook 3, which we used to evaluate the model. It is kept in the repository as a record and is not needed to process video.

### VisDrone validation

Part 1 of the notebook downloads the 548 VisDrone2019-DET validation images, maps their classes as in training, and runs Ultralytics validation on `models/campusflow_final.pt` at 960 px.

| Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: |
| 0.77 | 0.62 | 0.68 | 0.39 |

These are averages over the three classes. The validation images were used to pick the best training epoch, so they measure fit to VisDrone rather than performance at a new site.

### Final tracks against hand-labeled frames

We built a browser tool for drawing and correcting boxes and hand-labeled 12 frames from each case-study recording: 536 pedestrians and 79 vehicles. Labeling started from the model's suggestions, which were then corrected by hand; only the corrected boxes are used as truth.

Part 2 of the notebook runs [`scripts/evaluate_case_runs.py`](../scripts/evaluate_case_runs.py). At each labeled frame it takes the observed boxes of the final tracks and matches them to the labels; a box is correct when it overlaps a labeled box by at least 50% (IoU 0.5). The labels were drawn on frames from an earlier processing of the same videos, so the script aligns them first: the McCosh label times are shifted by −50 s (the processed file starts 50 s into the recording), and the Prospect labels are mapped to the run's reference frame with an image alignment fitted on the source video.

| Site | Class | Labeled | Correct | False | Missed | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| McCosh Walk | pedestrians | 283 | 125 | 60 | 158 | 68% | 44% |
| McCosh Walk | vehicles | 10 | 10 | 1 | 0 | 91% | 100% |
| Prospect Avenue | pedestrians | 253 | 132 | 72 | 121 | 65% | 52% |
| Prospect Avenue | vehicles | 69 | 68 | 17 | 1 | 80% | 99% |

Vehicles are found almost every time. Pedestrians are harder because most are only about 20 px tall in these recordings.

What this does not show: the frames come from the two case-study recordings, so they are not a test of a new site; McCosh has only 10 labeled vehicles; and neither evaluation checks track identity, line crossings, crosswalk use or co-occupancy.

The hand labels, the case runs and the source videos are not in this repository. Part 2 reads them from the project's Drive folder (`data/manual_labels/`, `outputs/`, `input/`).

## Reproducing a processing run

The same video, scene, model, code and package versions give the same detections; a different GPU or library version can change boxes and tracks slightly. To make a run repeatable:

1. Set `SOURCE_REVISION` in notebook 2 to a tag or commit rather than `main`.
2. Keep the input video unchanged. Its SHA-256 is written to `run_manifest.json`.
3. Keep the scene file with the video.
4. Keep `run_manifest.json`, `run_report.json` and `notebook_provenance.json` with the outputs. Together they record the video and model fingerprints, every setting, the code fingerprints and the code version.
5. Watch the overlay before using the numbers.

Times are seconds in the source video. Do not use a file's modification time as a recording time.

## Reproducing training

See [Methods](methods.md#detector). Notebook 1 saves a candidate model and never replaces the supplied one.

## The case studies

| Case | Video | Processed | Reference frame | Frames |
| --- | --- | ---: | ---: | ---: |
| McCosh Walk at Washington Road | `DJI_0501.MP4` | 0–657.7 s | 130.0 s | 6,568 |
| Prospect Avenue at Washington Road | `DJI_0502.MP4` | 0–129.7 s | 60.0 s | 1,297 |

Both were recorded on November 17, 2026, at 1920×1080, and processed at 10 fps with `models/campusflow_final.pt`. The tracks are kept exactly as processed. The measures on the website were computed from them with the current metric code:

| On the case page | Made by |
| --- | --- |
| Tracking video and poster image | [`scripts/package_case_video.py`](../scripts/package_case_video.py) (720p, no audio or metadata) |
| Scene photo behind the maps | [`scripts/extract_scene_frame.py`](../scripts/extract_scene_frame.py) (the reference frame) |
| Paths, heatmaps, line crossings, crosswalk use, intersection | [`scripts/derive_case_metrics.py`](../scripts/derive_case_metrics.py) |
| Accuracy table | [`scripts/evaluate_case_runs.py`](../scripts/evaluate_case_runs.py) |
| The page data file and images | [`scripts/export_case_studies.py`](../scripts/export_case_studies.py), into `site/data/cases/` and `site/assets/cases/` |

To rebuild them, from the repository root with the case runs, scene files and labels in place:

```bash
python3 scripts/derive_case_metrics.py
python3 scripts/evaluate_case_runs.py
python3 scripts/export_case_studies.py
```

`derive_case_metrics.py` records the fingerprints of the tracks, scene and metric code in each run's `derivation.json`, and `export_case_studies.py` stops if the metrics and the evaluation were not computed from the same tracks.

The case pages show only the vehicle and pedestrian gates: Washington Road and the main crosswalk at McCosh; Washington Road, Prospect Avenue and the three crosswalks at Prospect.

Two notes on the case runs: they were made before `run_manifest.json` recorded the full settings (the settings are the ones in [Methods](methods.md#settings)), and their `run_report.json` fingerprints an earlier version of `integrated_tracking.py` that differs from the current one only in code organization.
