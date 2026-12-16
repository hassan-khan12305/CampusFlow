# Using CampusFlow on your own video

This guide takes one drone video from recording to results with the supplied model. No training is needed.

## 1. Record

- Fly at about 30 to 40 m with the camera pointing straight down, and hold the drone as steady as you can. Every frame is aligned to one reference frame, so a large change of view breaks the alignment.
- 1920×1080 is the resolution the pipeline was tuned on. Width and height must be even. For 4K footage, downscaling to 1080p is the safest choice, because some recovery distances are fixed pixel values tuned at 1080p.
- Results are in image pixels. CampusFlow does not convert them to distances or speeds.

Expect some missed pedestrians. In the two case studies the final tracks found about half of the hand-labeled pedestrians and nearly every vehicle ([Evaluation](evaluation-and-reproducibility.md#accuracy)). Watch the overlay video before relying on the numbers.

You need the video, a Google account with Drive space, and a Colab GPU runtime (a T4 works).

## 2. Set up the scene

Open the [Process a video](https://hassan-khan12305.github.io/CampusFlow/process/) page. The video is read by your browser and is never uploaded.

1. Choose the video file. To keep editing a scene you saved earlier, load it with **Import scene JSON**.
2. Scrub to a sharp, steady frame and click **Use current** to lock it as the reference. All shapes are drawn on this frame. Changing the reference later clears the shapes, after a confirmation, because they would no longer line up.
3. Optionally draw shapes. Choose **Area polygon** or **Counting line**, give it a name, and click on the frame:
   - an area: click each corner, then click the first corner again or **Finish polygon**;
   - a line: click its two endpoints, and choose whether it counts pedestrians, vehicles, or both.
4. Click **Download scene JSON**, which takes you to step 2. If you only want tracks, figures and activity, click **Use video without geometry** instead.

If the browser cannot play your camera's video format, skip the scene. The notebook reads more formats than browsers do.

### Area types

| Type | What it does |
| --- | --- |
| Building / obstacle, Other solid obstacle | Nothing is tracked inside it. Use for rooftops and other places people cannot be. |
| Occlusion area | Marks where trees or structures hide people. It is recorded with the scene but does not change the results. |
| Roadway | Needed for crosswalk use. |
| Intersection | Enables the measure of pedestrians and vehicles in the intersection together. |
| Marked crosswalk | Needed for crosswalk use. |

### Counting lines

A line counts every track that crosses it, in each direction. The order of the two endpoints sets which direction is which, so keep it fixed once you start comparing results. Lines drawn along the very edge of the frame miss most crossings, because box centers rarely reach the edge.

Crosswalk use (how many pedestrians crossed the road inside the marked crosswalk and how many outside it) needs a line that runs along the road past both edges of the crosswalk, marked `"crosswalk_study_line": true`. The editor cannot set that flag; add it to the downloaded JSON by hand. [Methods](methods.md#crosswalk-use) explains the measure.

### Scene file format

```json
{
  "format": "campusflow_scene_v1",
  "scene_id": "my_scene",
  "coordinate_system": "registered_image_pixels",
  "reference": {"source_video": "my_video.mp4", "source_timestamp_seconds": 12.345, "width": 1920, "height": 1080},
  "areas": [{"id": "area_1", "name": "north crosswalk", "kind": "crossing", "polygon": [[10, 10], [200, 10], [200, 120]]}],
  "lines": [{"id": "line_1", "name": "north gate", "points": [[100, 200], [300, 200]], "classes": ["pedestrian"]}]
}
```

Coordinates are pixels in the reference frame, with the origin at the upper left. Area kinds are `building`, `solid`, `occlusion`, `road`, `intersection` and `crossing`. A line's `classes` may be empty (all classes) or list `pedestrian` and/or `vehicle`. [`src/campusflow/scene_schema.py`](../src/campusflow/scene_schema.py) checks the file before processing: the frame size must match the video, every shape needs a unique ID, polygons need at least three points, and lines exactly two.

## 3. Process on a Colab GPU

Put the files in Drive:

```text
MyDrive/CampusFlow/
  input/
    my_video.mp4
    my_scene_scene.json      (optional)
  outputs/                   (the notebook writes run folders here)
```

Keep the video's file name: the scene records it, and the notebook stops if the names differ.

Step 2 of the Process a video page shows the settings for your video and scene. Click **Copy notebook settings**, open [notebook 2](../notebooks/CampusFlow_2_Process_Video_Colab.ipynb) in Colab, choose **Runtime → Change runtime type → T4 GPU**, paste the settings into the configuration cell, and run all cells.

```python
DRIVE_PROJECT_ROOT = Path('/content/drive/MyDrive/CampusFlow')
DRIVE_VIDEO_PATH = DRIVE_PROJECT_ROOT / 'input' / 'my_video.mp4'
DRIVE_SCENE_GEOMETRY = None        # or DRIVE_PROJECT_ROOT / 'input' / 'my_scene_scene.json'
DRIVE_CHECKPOINT_PATH = None       # None uses models/campusflow_final.pt from this repository
RUN_NAME = 'my_video_run'          # a folder that already has files is never overwritten
START_SECONDS = 0.0
END_SECONDS = None                 # None means the end of the video
REFERENCE_SECONDS = None           # None takes the scene's reference frame
SAMPLE_FPS = 10.0                  # fixed
DEVICE = '0'
```

The notebook installs its packages, downloads the CampusFlow code and model from this repository, copies the inputs to Colab's local disk, processes the video, and copies the run folder to `outputs/<RUN_NAME>/` in Drive.

### Common errors

| Message | Fix |
| --- | --- |
| `Could not fetch ...` | The revision does not exist or does not have the code, or Colab could not reach GitHub. |
| `Choose a new RUN_NAME; completed output exists` | That output folder already has files. |
| `The scene JSON was made for a different video filename.` | Rename the video back, or make the scene again from this video. |
| `REFERENCE_SECONDS must match the selected scene JSON.` | Leave `REFERENCE_SECONDS = None`. |
| `registration reference must fall inside the processed interval.` | Change `START_SECONDS` or `END_SECONDS` to include the reference frame. |
| `Scene dimensions do not match the input video.` | The scene was drawn on a different version of the video. |
| `width and height must be even` | Re-export the video with even dimensions. |
| `Too few matching features to register ...` | The camera moved too far from the reference frame. Trim the video or pick another reference. |

A warning that some frames had fewer than 50 registration matches means alignment there may be poor; check the overlay at that point.

### Running without Colab

On a machine with Python 3.12, FFmpeg and a GPU:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m campusflow.video_workflow \
  --video my_video.mp4 --checkpoint models/campusflow_final.pt \
  --output outputs/my_video_run --device 0
```

Use `--device mps` on an Apple silicon Mac or `--device cpu` without a GPU (much slower). Add `--geometry my_scene_scene.json --reference-seconds <seconds>` for a scene, and `--start-seconds` / `--end-seconds` to trim.

## 4. Review the results

Watch `tracking_overlay.mp4` first: check that the view holds still, and look for false boxes, missed people and tracks that break.

For a quick analysis, open step 3 of the Process a video page and choose the run folder downloaded from Drive. It shows trajectory counts, paths or a heatmap over the scene, activity over time, line crossings, and intersection results. Files are read in your browser and not uploaded.

### Run folder

| File | Contents |
| --- | --- |
| `tracking_overlay.mp4` | The aligned video with a box, ID and short trail on every tracked pedestrian (green) and vehicle (blue) |
| `registered_video.mp4` | The video aligned to the reference frame, so the camera stays still |
| `trajectories.json` | Every track as a list of points (time, x, y, and whether the position was observed or estimated), plus the scene |
| `tracks.parquet` | The same tracks as a table, one row per position, with boxes and confidence |
| `detections.parquet` | Every detection before tracking |
| `activity_by_second.csv` | Pedestrians and vehicles seen per processed frame, each second |
| `line_events.csv` | One row per line crossing: track, line, time, direction and where it crossed (with a scene) |
| `geometry_summary.json` | Pedestrian–vehicle co-occupancy of each intersection, and crosswalk use (with a scene) |
| `figures/` | Activity over time, all trajectories, and pedestrian and vehicle heatmaps |
| `run_manifest.json` | The video and model fingerprints (SHA-256), time range and every setting |
| `run_report.json` | Processing statistics: frames, rechecks, reconnections, run time, code fingerprints |
| `semantic_redetection_debug.json` | A log of each search for a lost object |
| `notebook_provenance.json` | The version of the CampusFlow code the notebook used |

Positions marked `observed = false` were estimated to fill short gaps; they are drawn in the files but left out of every count. [Methods](methods.md#metrics) defines each measure.
