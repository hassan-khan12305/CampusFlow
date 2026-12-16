import unittest

from campusflow.scene_schema import validate_scene


def scene():
    return {
        "format": "campusflow_scene_v1", "scene_id": "test", "coordinate_system": "registered_image_pixels",
        "reference": {"source_video": "clip.mp4", "source_timestamp_seconds": 1.0, "width": 100, "height": 50},
        "areas": [{"id": "area", "kind": "crosswalk", "polygon": [[0, 0], [20, 0], [0, 20]]}],
        "lines": [{"id": "line", "points": [[5, 0], [5, 30]], "classes": ["pedestrian"]}],
    }


class SceneSchemaTests(unittest.TestCase):
    def test_normalizes_aliases_and_validates_video(self):
        result = validate_scene(scene(), video_name="clip.mp4", width=100, height=50)
        self.assertEqual(result["areas"][0]["kind"], "crossing")
        self.assertEqual(result["lines"][0]["classes"], ["pedestrian"])

    def test_rejects_invalid_reference_and_shape(self):
        invalid = scene(); invalid["lines"][0]["points"] = [[5, 0], [5, 0]]
        with self.assertRaisesRegex(ValueError, "endpoints"):
            validate_scene(invalid)
        invalid = scene(); invalid["areas"][0]["id"] = "line"
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_scene(invalid)


if __name__ == "__main__":
    unittest.main()
