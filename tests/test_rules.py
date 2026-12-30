"""Chạy: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import MM_PER_PX, UNKNOWN
from src.pipeline import analyze_image
from src.rules import classify

GOOD = {"length_mm": 6.0, "end_blunt": 0.6, "end_diff": 0.1, "a_mean": -3, "texture_rel": 1.7, "ab_std": 3.1,
        "L_mean": 52, "L_low": 0.2, "stain_ratio": 0.01, "texture": 1.7, "b_med": 13, "solidity": 0.985}


class RuleTest(unittest.TestCase):
    def check(self, label, **change):
        self.assertEqual(classify([{**GOOD, **change}])[0], label)

    def test_labels(self):
        self.check("Tốt")
        self.check("Vỡ", length_mm=3.5)
        self.check("Hỏng", L_low=0.5)
        self.check("Hỏng", L_low=0.35, solidity=0.95)
        self.check("Tốt", L_low=0.35)  # một dấu hiệu nhẹ chưa đủ
        self.check("Tạp chất", length_mm=8.0, b_med=22)  # vỏ trấu
        self.check("Tạp chất", length_mm=3.5, texture_rel=3.0, L_mean=40, texture=2.4)

    def test_long_grain_is_not_a_defect(self):
        self.check("Tốt", length_mm=8.5)

    def test_defect_on_either_view_counts(self):
        self.assertEqual(classify([GOOD, {**GOOD, "L_low": 0.5}])[0], "Hỏng")

    def test_unmeasurable(self):
        self.assertEqual(classify([])[0], UNKNOWN)


class PipelineTest(unittest.TestCase):
    def scene(self, *ellipses):
        img = np.full((700, 1000, 3), 8, np.uint8)
        for center, axes, angle in ellipses:
            cv2.ellipse(img, center, axes, angle, 0, 360, (120, 150, 150), -1)
        return img

    def test_size_in_mm_and_touching_grains(self):
        out = analyze_image(self.scene(((200, 200), (100, 55), 0), ((395, 200), (100, 55), 0), ((700, 500), (100, 55), 40)))
        self.assertEqual(len(out["grains"]), 3)
        self.assertAlmostEqual(out["grains"][-1]["length_mm"], 200 * MM_PER_PX, delta=0.25)

    def test_border_grain_is_unknown(self):
        out = analyze_image(self.scene(((0, 300), (100, 55), 0), ((500, 300), (100, 55), 0)))
        self.assertEqual([g["label"] for g in out["grains"]].count(UNKNOWN), 1)

    def test_empty(self):
        self.assertEqual(analyze_image(np.zeros((300, 300, 3), np.uint8))["grains"], [])


if __name__ == "__main__":
    unittest.main()
