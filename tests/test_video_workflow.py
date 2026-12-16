"""Checks for video lengths, sizes, and empty clips that once broke processing."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from campusflow.integrated_tracking import scene_for_export, section_spans, tile_size_for, track_table  # noqa: E402


class VideoWorkflowTests(unittest.TestCase):
    def test_tiny_remainder_is_dropped(self):
        self.assertEqual(section_spans(0.0, 60.027), [(0.0, 60.0)])
        self.assertEqual(len(section_spans(0.0, 60.06)), 2)

    def test_sections_cover_the_requested_interval(self):
        spans = section_spans(5.0, 125.0)
        self.assertEqual([start for start, _ in spans], [5.0, 65.0, 125.0])
        self.assertAlmostEqual(sum(length for _, length in spans), 125.0)

    def test_tiles_scale_only_above_1080p(self):
        self.assertEqual(tile_size_for(1920, 1080), 640)
        self.assertEqual(tile_size_for(1280, 720), 640)
        self.assertEqual(tile_size_for(3840, 2160), 1280)

    def test_empty_run_keeps_track_columns(self):
        table = track_table([])
        self.assertTrue(table.empty)
        self.assertTrue(table[table.observed.astype(bool)].empty)

    def test_exported_gates_keep_class_restriction(self):
        scene = {"areas": [], "lines": [
            {"id": "a", "name": "ped", "points": [[0, 0], [1, 1]], "classes": ["Pedestrian"]},
            {"id": "b", "points": [[0, 0], [1, 1]], "class_restriction": 2},
            {"id": "c", "kind": "vehicle_line", "points": [[0, 0], [1, 1]]},
            {"id": "d", "points": [[0, 0], [1, 1]], "classes": []},
        ]}
        gates = {gate["id"]: gate for gate in scene_for_export(scene)["gates"]}
        self.assertEqual(gates["a"]["classes"], ["pedestrian"])
        self.assertEqual(gates["a"]["points"], [[0, 0], [1, 1]])
        self.assertEqual(gates["b"]["classes"], ["vehicle"])
        self.assertEqual((gates["c"]["classes"], gates["c"]["kind"]), (["vehicle"], "vehicle_line"))
        self.assertEqual(gates["d"]["classes"], [])


if __name__ == "__main__":
    unittest.main()
