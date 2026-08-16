import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from video_inference_common import agreement_statistics, box_iou


class VideoInferenceTests(unittest.TestCase):
    def test_box_iou(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [5, 5, 15, 15]), 25 / 175)
        self.assertEqual(box_iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)

    def test_class_aware_greedy_agreement(self):
        baseline = {
            "frames": [
                {
                    "frame_index": 0,
                    "detections": [
                        {"bbox_xyxy": [0, 0, 10, 10], "label": 1, "class_name": "Car"}
                    ],
                }
            ]
        }
        predictive = {
            "frames": [
                {
                    "frame_index": 0,
                    "detections": [
                        {"bbox_xyxy": [0, 0, 10, 10], "label": 1, "class_name": "Car"},
                        {"bbox_xyxy": [0, 0, 10, 10], "label": 2, "class_name": "Pedestrian"},
                    ],
                }
            ]
        }
        stats = agreement_statistics(baseline, predictive)
        self.assertEqual(stats["matched_detections"], 1)
        self.assertEqual(stats["baseline_only"], 0)
        self.assertEqual(stats["predictive_only"], 1)


if __name__ == "__main__":
    unittest.main()

