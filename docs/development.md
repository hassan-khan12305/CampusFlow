# Development

## Code map

| Path | Role |
| --- | --- |
| `src/campusflow/video_workflow.py` | Processing entry point (`process_video`, or `python -m campusflow.video_workflow`). Checks inputs, runs caching and tracking, writes the run folder. |
| `src/campusflow/extract_frames.py` | 10 fps sampling by source time |
| `src/campusflow/register_frames.py` | Lucas–Kanade + RANSAC alignment to the reference frame |
| `src/campusflow/detect.py` | Tiled YOLO detection and class-aware NMS |
| `src/campusflow/integrated_tracking.py` | Detection cache, per-class ByteTrack, rechecks, optical-flow support, overlay video, `trajectories.json`. Holds the tracker and recheck settings. |
| `src/campusflow/continuity.py` | Reconnecting broken tracks and filling short pedestrian gaps |
| `src/campusflow/spatial_events.py` | Line crossings, co-occupancy, crosswalk use, roadway stretches |
| `src/campusflow/scene_schema.py` | Scene file checks |
| `src/campusflow/evaluation.py` | Box matching against hand labels |
| `src/campusflow/config.py` | Config loader for the standalone command lines of the sampling, alignment and detection modules |
| `scripts/` | Case-study metrics, evaluation, page export, case video and scene image, site build |
| `site/` | The website; `site/process/` is the Process a video page (`process.js` for steps 1 and 2, `results.js` for step 3) |
| `notebooks/` | Colab notebooks: 1 training, 2 processing, 3 evaluation |

## Tests and checks

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
python3 -m py_compile src/campusflow/*.py scripts/*.py
node --check site/process/process.js site/process/results.js site/assets/case.js
```

The 18 unit tests cover scene checks, line crossings, co-occupancy and crosswalk use, and processing helpers.

`requirements.txt` pins the Python environment (OpenCV, NumPy 1.x, pandas, PyArrow, Matplotlib, Ultralytics 8.4.237 and `lap`). The notebooks install their own packages in Colab.

## Website

```bash
python3 scripts/build_public_site.py --destination _site
python3 -m http.server 8000 --directory _site
```

The build copies `site/` and nothing else. [`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml) runs the same build on every push to `main` and deploys it to GitHub Pages (set the repository's Pages source to **GitHub Actions**). It runs only in `hassan-khan12305/CampusFlow`, so a copy of the repository never publishes.

The case pages read `site/data/cases/<site>.json` through one renderer, `site/assets/case.js`. The case videos are served as plain files, so a visitor can save them.

## Rules

- Never edit the tracks of a processed run. Make a new run instead.
- Change `models/campusflow_final.pt` and `models/model_manifest.json` together.
- Keep a scene file's reference time and frame size with its shapes.
- Keep datasets, footage, labels, run outputs and extra model weights out of the repository.
- Describe results precisely: a track is not a unique person, sharing an intersection is not a safety measure, and model output is not ground truth.
