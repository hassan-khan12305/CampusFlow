# Methods

CampusFlow has three parts: a detector trained for drone footage, a pipeline that turns a video into tracks, and the measures computed from those tracks. This page describes each with the settings in the code.

## Detector

[`models/campusflow_final.pt`](../models/campusflow_final.pt) is a YOLO11s detector trained on VisDrone2019-DET. It is the only model used, both for detection and for rechecks during tracking.

| Setting | Value |
| --- | --- |
| Architecture | YOLO11s, starting from the COCO-pretrained `yolo11s.pt` |
| Training data | VisDrone2019-DET train split, 6,471 images |
| Validation data | VisDrone2019-DET val split, 548 images |
| Classes | 0 pedestrian, 1 cycle, 2 vehicle |
| Epochs, image size, batch | 30, 960, 8 |
| Optimizer | Ultralytics `auto` (AdamW, lr0 0.001429), seed 0 |
| Ultralytics | 8.4.221 |
| SHA-256 | `556c676c5404d53c13dc56f4bc7dd450ebc42e1d655c1bcf8ad1cc760a66ac48` |

VisDrone is a public set of drone images from many cities, with small objects seen from above, like the Princeton footage. Its categories are mapped to three classes:

| Class | VisDrone categories |
| --- | --- |
| pedestrian | pedestrian, people |
| cycle | bicycle, tricycle, awning-tricycle, motor |
| vehicle | car, van, truck, bus |

Ignored regions, "others", and boxes marked ignored are dropped. Cycles are detected but not tracked.

[Notebook 1](../notebooks/CampusFlow_1_Training_Colab.ipynb) reproduces the training in Colab. It downloads VisDrone, converts the labels, trains with the settings above, and saves a candidate model and manifest to Drive. It resumes after a disconnect and never replaces the supplied model. A retrained model will not be byte-identical, because GPU training is not deterministic; VisDrone scores close to those in [Evaluation](evaluation-and-reproducibility.md#visdrone-validation) mean the training was reproduced.

## Processing pipeline

[`src/campusflow/video_workflow.py`](../src/campusflow/video_workflow.py) runs every step. Notebook 2 and `python -m campusflow.video_workflow` both call it.

```text
video (+ optional scene)
  1. sample at 10 fps
  2. align every frame to one reference frame
  3. detect in overlapping tiles
  4. track pedestrians and vehicles, with rechecks for missed objects
  5. reconnect broken tracks and fill short gaps
  6. write the run folder
```

### Settings

| Stage | Setting | Value |
| --- | --- | --- |
| Sampling | rate | 10 fps |
| Detection | tiles | 640 px squares at 1080p (larger frames get proportionally larger tiles), 20% overlap |
| Detection | inference size, confidence | 960, 0.10 |
| Detection | duplicate removal | class-aware NMS, IoU 0.50 |
| Tracking | ByteTrack high / low threshold | 0.30 / 0.10 |
| Tracking | threshold to start a track | pedestrian 0.40, vehicle 0.70 |
| Tracking | track buffer, match threshold | 30 frames (3 s), 0.90 |
| Rechecks | inference size, confidence | 640, 0.30 |
| Rechecks | lost tracks | missing 1 to 3 frames |
| Rechecks | motion proposals | every 5th frame, at most 2; background from up to 21 frames |
| Reconnection | search window | 1.5 s |
| Gap filling | pedestrian gaps | up to 1.0 s |

Each run writes these settings to `run_manifest.json`. The constants are `TRACKER_SETTINGS`, `RECHECK_SETTINGS` and `INTERPOLATION_MAX_GAP_SECONDS` in [`integrated_tracking.py`](../src/campusflow/integrated_tracking.py).

### 1. Sampling

The video is processed in 60-second sections, each sampled at 10 fps by source time ([`extract_frames.py`](../src/campusflow/extract_frames.py)). Each section's detections are cached with a manifest of the video, model and code fingerprints, and a cache that does not match the current inputs is refused.

### 2. Alignment

[`register_frames.py`](../src/campusflow/register_frames.py) finds up to 1,500 corner features in the reference frame, follows them into each sampled frame with Lucas–Kanade optical flow, fits a rotation, scale and shift with RANSAC, and warps the frame into the reference view. Every later position, and the scene, is in this reference frame, so the analysis does not move when the drone drifts. Frames with fewer than 50 matched features are reported.

### 3. Tiled detection

People in the case-study footage are about 20 px tall. Shrinking a whole 1080p frame to the model's input would make them smaller still, so [`detect.py`](../src/campusflow/detect.py) splits each frame into eight overlapping 640 px tiles and reads each at 960 px, which enlarges them. Boxes are mapped back to the frame, and duplicates from overlapping tiles are removed with class-aware NMS. The low confidence of 0.10 keeps weak detections for the tracker; weak boxes can continue a track but not start one.

### 4. Tracking

Pedestrians and vehicles have separate ByteTrack trackers, so a pedestrian box is never matched to a vehicle track. Each track has a Kalman filter that predicts its next box. Every frame, boxes are matched to the predictions in two rounds: confident boxes (0.30 and above) first, then weaker boxes (0.10 to 0.30) against the tracks still unmatched. A track with no match is kept for 3 s before it ends. Boxes inside building or solid areas are removed before tracking.

A new track starts only from a box that passes both ByteTrack's threshold and CampusFlow's own (pedestrian 0.40, vehicle 0.70). The high vehicle threshold stops road markings, which the model sometimes scores as weak vehicles, from becoming vehicle tracks.

**Finding missed objects.** Adapted from OATrack's occlusion-aware recovery, the same model looks again at two kinds of places:

- **Lost tracks.** For a track missing for 1 to 3 frames, its last box is moved forward by its last velocity, and that crop is checked.
- **Motion.** A background image is built from the median of up to 21 frames. Every fifth frame, small moving blobs that no detection covers are found, and the two largest are checked.

At most three crops per frame are checked, each read at 640 px. A box found this way must match the class, size and expected position of a recent track. A box from a motion crop that matches no track must be confirmed on two consecutive frames before it can start one.

**Short gaps.** For a track missing fewer than 3 frames, the median optical flow inside its last box gives a shifted box that the tracker can use to hold the track. These positions are saved as estimates.

### 5. Reconnection and gap filling

After the whole video is tracked, [`continuity.py`](../src/campusflow/continuity.py) joins a track that ends to one that starts up to 1.5 s later when they have the same class, move in a consistent direction, line up with the first track's velocity, have similar box sizes and similar colors, and are each other's clear best match. Linked tracks keep one ID.

Gaps in pedestrian tracks of up to 1.0 s are then filled by straight-line interpolation.

### Observed and estimated positions

| `source` | `observed` | Meaning |
| --- | --- | --- |
| `detector` | true | A detection matched to a track |
| `semantic_redetection` | true | A box found by a recheck crop |
| `optical_flow` | false | A flow-shifted box holding a track for a frame or two |
| `interpolated` | false | A position filled in a short pedestrian gap |

Every measure uses observed positions only. In the case studies, estimates are 12% (McCosh) and 14% (Prospect) of pedestrian positions.

## Metrics

All measures are computed from observed positions, in reference-frame pixels and source-video seconds. A track is not a unique person: one person can produce several tracks if their track breaks.

### Paths and heatmaps

A path joins a track's observed positions in time order, and breaks wherever two positions are more than 0.5 s apart, so a missed stretch is not drawn as a straight jump.

The heatmaps on the website count how many distinct tracks passed through each cell of a 96 × 54 grid, joining positions less than 0.5 s apart and sampling the joining segment every third of a cell. Each track counts once per cell, so people waiting and parked cars do not dominate, and the map shows which paths and crossings are used most. The images use a square-root color scale, scaled separately for each class. (The run's own `figures/*_heatmap.png` are simpler: observed positions per cell on a 64 × 36 grid.)

### Activity over time

```text
pedestrians (or vehicles) in view = observed positions in a period / processed frames in that period
```

The website averages this over 10-second periods. A person standing still adds one position in every frame.

### Line crossings

[`spatial_events.py`](../src/campusflow/spatial_events.py) records a crossing when a track:

1. has observed positions on both sides of the line (positions within 2 px of the line are skipped);
2. has no gap over 1.0 s between those positions;
3. crosses the drawn segment itself, not its extension;
4. is of a class the line counts; and
5. has not crossed the same line in the previous 1.0 s.

The 1 s gap allows for the brief detection losses that are common in crowds. At McCosh, a 0.5 s gap found 24 pedestrian passes inside the marked crosswalk, while the observed time people spent in it (424 person-seconds at about 10 s per crossing) implied about 42; with 1 s it finds 43.

Each crossing is `negative_to_positive` or `positive_to_negative` relative to the order of the line's endpoints.

### Crosswalk use

Crosswalk use counts pedestrian crossings of a study line that runs along the road past both edges of the marked crosswalk, and classifies each by the point where the track met the line:

- **inside**: within a marked-crosswalk polygon;
- **outside**: on the roadway but not in a crosswalk;
- **uncertain**: within 5 px of a crosswalk edge, or off the mapped road. These are left out of the percentage.

A crossing needs only a short piece of track on each side of the line, so it still counts when a track breaks partway across the road. At McCosh the drawn main-crosswalk line already runs along Washington Road. At Prospect two road centerlines are added for this measure: Washington Road from (651, 0) to (718, 1080) and Prospect Avenue from (829, 632) to (1915, 610).

The crosswalk map on the case pages draws pedestrian stretches that stay on the roadway for at least 1 s, green when mostly inside a crosswalk and orange otherwise. It is a picture of where people crossed, not a count, because one crossing often breaks into several stretches.

### Pedestrians and vehicles in the intersection together

For each intersection polygon, every processed frame is checked for at least one observed pedestrian and one observed vehicle inside it. The result is the share of frames where both were present, and the episodes when it happened. An episode ends when a frame is skipped. The case pages join episodes less than 2 s apart into one moment, because one event is often split by a frame without a detection.

This measures sharing space, not conflict or safety.
