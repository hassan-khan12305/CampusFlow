# CampusFlow

CampusFlow maps how pedestrians and vehicles move through a space, using overhead drone video. It finds and tracks every person and vehicle in the video, then turns those tracks into mobility analysis: the paths people take, which areas and crossings are used most, how activity changes over time, how many people and vehicles cross chosen lines, how many pedestrians use a marked crosswalk, and how often pedestrians and vehicles share an intersection.

We built it for CEE 420 at Princeton and applied it to two intersections on campus.

**Website: [hassan-khan12305.github.io/CampusFlow](https://hassan-khan12305.github.io/CampusFlow/)**

The website has the two case studies and a tool to run CampusFlow on your own video.

## Case studies

Both recordings were made on November 17, 2026:

- **McCosh Walk and Washington Road**, where a major campus walkway crosses a main road (about 11 minutes)
- **Prospect Avenue and Washington Road**, where busy campus walking routes meet (about 2 minutes)

Each case page shows the tracked video, the paths of every pedestrian and vehicle over the real scene, heatmaps, activity over time, line crossings, crosswalk use, the moments when pedestrians and vehicles were in the intersection together, and the model's accuracy at that site.

## Process your own video

The [Process a video](https://hassan-khan12305.github.io/CampusFlow/process/) page takes you through three steps:

1. **Set up the scene.** Open your drone video in the browser, pick a stable reference frame, and optionally draw buildings, roads, crosswalks, intersections and counting lines. Download the scene file.
2. **Process with a GPU.** Put the video and scene file in Google Drive and run [notebook 2](notebooks/CampusFlow_2_Process_Video_Colab.ipynb) in Google Colab. The page gives you the settings to paste in.
3. **Review the results.** The page explains each output file. Choose your finished run folder and it shows the paths, a heatmap, activity over time, line crossings and intersection results.

Recordings work best from 30 to 40 m, with the drone held steady and the camera pointing straight down. Step-by-step instructions are in [docs/using-campusflow.md](docs/using-campusflow.md).

## How it works

CampusFlow has three parts.

**1. A detector trained for drone footage.** A YOLO11s model trained on VisDrone2019-DET, a large set of drone images, to find pedestrians, cycles and vehicles ([`models/campusflow_final.pt`](models/campusflow_final.pt)). Training is in [notebook 1](notebooks/CampusFlow_1_Training_Colab.ipynb).

**2. A video processing and tracking pipeline.**

```text
10 frames per second
→ align every frame to one reference frame (Lucas–Kanade + RANSAC), so the scene stays still
→ detect in overlapping 640 px tiles, so small people stay visible
→ track pedestrians and vehicles separately with ByteTrack
→ look again for objects that were just lost or that a motion check finds
→ fill short gaps, marked as estimates and left out of the counts
```

**3. Analysis and evaluation.** Paths, trajectory heatmaps, activity, line crossings, crosswalk use and intersection co-occupancy are computed from the tracks. We hand-labeled 24 frames from the two recordings with an annotation tool we built, and scored the final tracks against them.

The [methodology page](https://hassan-khan12305.github.io/CampusFlow/methodology.html) explains each step.

## Accuracy

On the VisDrone2019-DET validation images the detector scores precision 0.77, recall 0.62, mAP50 0.68 and mAP50-95 0.39.

Final tracks against the hand-labeled frames (536 pedestrians and 79 vehicles, matched at IoU 0.5):

| Site | Class | Precision | Recall |
| --- | --- | ---: | ---: |
| McCosh Walk | Pedestrians | 68% | 44% |
| McCosh Walk | Vehicles | 91% | 100% |
| Prospect Avenue | Pedestrians | 65% | 52% |
| Prospect Avenue | Vehicles | 80% | 99% |

Vehicles are found almost every time. Pedestrians are harder because most are only about 20 pixels tall in these recordings.

## Repository

| Path | Contents |
| --- | --- |
| `site/` | The website, including the Process a video page (`site/process/`) |
| `src/campusflow/` | Processing, tracking, metric and evaluation code |
| `notebooks/` | Colab notebooks: 1 training, 2 processing, 3 evaluation |
| `models/` | The trained detector and its manifest |
| `scripts/` | Scripts that compute the case-study metrics, run the evaluation, and build the website |
| `tests/` | Unit tests |
| `docs/` | Documentation (below) |

## Documentation

- [Using CampusFlow on your own video](docs/using-campusflow.md): recording, the scene editor, the processing notebook, and the output files
- [Methods](docs/methods.md): the detector, the processing pipeline, and how each measure is computed
- [Evaluation and reproducibility](docs/evaluation-and-reproducibility.md): accuracy, reproducing results, and how the case studies were made
- [Development](docs/development.md): code map, tests, and the website build

The case-study runs, the hand labels and the source videos are not in this repository.

## Limits

The results describe one recording at each site, not typical daily traffic. A line crossing is one pass by one track, not a unique person, and missed detections and broken tracks make pedestrian counts low. Sharing an intersection is not a measure of conflict or safety. Positions are in image pixels, so CampusFlow does not report distances or speeds.
