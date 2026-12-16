import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from campusflow.spatial_events import roadway_crossings, summarize_crosswalk_use, write_geometry_summary, write_line_events


def row(track_id, timestamp, x, y, class_id=0, class_name="pedestrian"):
    return {"track_id": track_id, "timestamp_seconds": timestamp, "center_x": x, "center_y": y,
            "class_id": class_id, "class_name": class_name, "observed": True}


class LineEventTests(unittest.TestCase):
    def write_scene(self, directory, line):
        path = directory / "scene.json"
        path.write_text(json.dumps({"lines": [line]}), encoding="utf-8")
        return path

    def test_requires_short_observed_crossing_and_cooldown(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            scene = self.write_scene(directory, {"id": "gate", "name": "gate", "points": [[-10, 0], [10, 0]]})
            tracks = pd.DataFrame([
                row(1, 0.0, 0, -6), row(1, 0.1, 0, 6),  # one valid pass
                row(1, 0.2, 0, -6),  # reverse pass is inside the 1 s cooldown
                row(1, 0.6, 0, -6), row(1, 1.0, 0, -6), row(1, 1.3, 0, 6),  # valid after cooldown
                row(2, 0.0, 0, -6), row(2, 1.2, 0, 6),  # gap over 1 s is too long
            ])
            destination = write_line_events(tracks, scene, directory)
            events = pd.read_csv(destination)
            self.assertEqual(len(events), 2)
            self.assertEqual(events.direction.tolist(), ["negative_to_positive", "negative_to_positive"])

    def test_respects_finite_line_and_class_restriction(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            scene = self.write_scene(directory, {"id": "ped_gate", "points": [[-1, 0], [1, 0]], "classes": ["pedestrian"]})
            tracks = pd.DataFrame([
                row(1, 0.0, 0, -5), row(1, 0.1, 0, 5),
                row(2, 0.0, 5, -5), row(2, 0.1, 5, 5),  # crosses the infinite, not finite, line
                row(3, 0.0, 0, -5, 2, "vehicle"), row(3, 0.1, 0, 5, 2, "vehicle"),
            ])
            events = pd.read_csv(write_line_events(tracks, scene, directory))
            self.assertEqual(events.track_id.tolist(), [1])

    def events_for(self, line, rows):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            return pd.read_csv(write_line_events(pd.DataFrame(rows), self.write_scene(directory, line), directory))

    def test_counts_slow_walkers_in_both_directions(self):
        gate = {"id": "gate", "points": [[-50, 0], [50, 0]]}
        # 1 px per frame: several points fall inside the 2 px margin.
        down = [row(1, i / 10, 0, i - 5) for i in range(11)]
        up = [row(2, i / 10, 0, 5 - i) for i in range(11)]
        events = self.events_for(gate, down + up)
        self.assertEqual(dict(zip(events.track_id, events.direction)), {1: "negative_to_positive", 2: "positive_to_negative"})
        self.assertTrue((events.crossing_y.abs() < 1e-9).all())

    def test_ignores_jitter_and_turning_back_on_the_line(self):
        gate = {"id": "gate", "points": [[-50, 0], [50, 0]]}
        turned_back = [-5, -1, 1, -1, 1, -1, -5]
        self.assertEqual(len(self.events_for(gate, [row(1, i / 10, 0, y) for i, y in enumerate(turned_back)])), 0)

    def test_ignores_passing_around_the_end_of_the_line(self):
        gate = {"id": "gate", "points": [[-1, 0], [1, 0]]}
        self.assertEqual(len(self.events_for(gate, [row(1, i / 10, 5, i - 5) for i in range(11)])), 0)

    def test_gap_inside_margin_resets_the_track(self):
        gate = {"id": "gate", "points": [[-50, 0], [50, 0]]}
        rows = [row(1, 0.0, 0, -5), row(1, 0.1, 0, -1), row(1, 1.3, 0, 1), row(1, 1.4, 0, 5)]
        self.assertEqual(len(self.events_for(gate, rows)), 0)

    def test_older_line_kind_restricts_class(self):
        gate = {"id": "gate", "kind": "vehicle_line", "classes": [], "points": [[-50, 0], [50, 0]]}
        rows = [row(1, 0.0, 0, -5), row(1, 0.1, 0, 5), row(2, 0.0, 0, -5, 2, "vehicle"), row(2, 0.1, 0, 5, 2, "vehicle")]
        self.assertEqual(self.events_for(gate, rows).track_id.tolist(), [2])


class GeometrySummaryTests(unittest.TestCase):
    SQUARE = [[0, 0], [100, 0], [100, 100], [0, 100]]

    def test_cooccupancy_splits_at_missing_frames(self):
        scene = {"areas": [{"id": "box", "kind": "intersection", "polygon": self.SQUARE}], "lines": []}
        times = [0.0, 0.1, 0.2, 0.9, 1.0]  # 0.3-0.8 s was never processed
        rows = [r for t in times for r in (row(1, t, 50, 50), row(2, t, 60, 60, 2, "vehicle"))]
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "scene.json"
            path.write_text(json.dumps(scene), encoding="utf-8")
            result = json.loads(write_geometry_summary(pd.DataFrame(rows), path, times, directory).read_text())
        box = result["intersection_cooccupancy"][0]
        self.assertEqual((box["cooccupancy_frames"], box["episode_count"]), (5, 2))
        self.assertEqual([e["duration_seconds"] for e in box["episodes"]], [0.3, 0.2])
        self.assertFalse(result["marked_crosswalk_use"]["available"])

    def test_crosswalk_use_counts_and_denominator(self):
        scene = {"areas": [{"id": "road", "kind": "road", "polygon": self.SQUARE},
                           {"id": "walk", "kind": "crossing", "polygon": [[0, 40], [100, 40], [100, 60], [0, 60]]}]}
        points = (("pedestrian", 50), ("pedestrian", 20), ("pedestrian", 41), ("pedestrian", 150), ("vehicle", 50))
        events = pd.DataFrame([{"line_id": "g", "class_name": c, "crossing_x": 50, "crossing_y": y} for c, y in points])
        use = summarize_crosswalk_use(events, scene, ["g"])
        self.assertEqual((use["marked"], use["outside_marked"], use["uncertain"], use["eligible_passes"]), (1, 1, 2, 4))
        self.assertEqual(use["marked_fraction_of_classified"], 0.5)
        self.assertFalse(summarize_crosswalk_use(events, scene, [])["available"])

    def test_roadway_crossings_inside_outside_and_minimum(self):
        scene = {"areas": [{"kind": "road", "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]},
                           {"kind": "crossing", "polygon": [[40, 0], [60, 0], [60, 100], [40, 100]]}]}
        rows = [row(1, t / 10, 50, 105 - t * 7) for t in range(16)]          # in crosswalk for 1 s
        rows += [row(2, t / 10, 10, 105 - t * 7) for t in range(16)]         # outside crosswalk
        rows += [row(3, t / 10, 20, 50) for t in range(5)]                    # too short
        rows += [row(4, t / 10, 80, 50, 2, "vehicle") for t in range(20)]     # not a pedestrian
        summary, stretches = roadway_crossings(pd.DataFrame(rows), scene)
        self.assertEqual((summary["inside_marked"], summary["outside_marked"]), (1, 1))
        self.assertEqual(len(stretches), 2)
        self.assertFalse(roadway_crossings(pd.DataFrame(rows), {"areas": []})[0]["available"])

    def test_line_pass_allows_one_second_break(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            scene = directory / "scene.json"
            scene.write_text(json.dumps({"lines": [{"id": "gate", "points": [[-10, 0], [10, 0]]}]}), encoding="utf-8")
            tracks = pd.DataFrame([row(1, 0.0, 0, -6), row(1, 0.9, 0, 6)])
            self.assertEqual(len(pd.read_csv(write_line_events(tracks, scene, directory))), 1)


if __name__ == "__main__":
    unittest.main()
