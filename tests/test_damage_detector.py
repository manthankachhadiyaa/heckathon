import unittest
import os
import tempfile
import cv2
import numpy as np
from src.damage_detector import detect_damage

class TestDamageDetector(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.clean_path = os.path.join(self.test_dir.name, "clean.jpg")
        self.damaged_path = os.path.join(self.test_dir.name, "damaged.jpg")
        
        # 1. Clean image: pure white
        clean_img = np.ones((200, 200, 3), dtype=np.uint8) * 255
        cv2.imwrite(self.clean_path, clean_img)

        # 2. Damaged image: high-contrast intersecting lines/cracks
        damaged_img = np.ones((200, 200, 3), dtype=np.uint8) * 255
        # Draw some lines/cracks
        cv2.line(damaged_img, (10, 10), (190, 190), (0, 0, 0), 2)
        cv2.line(damaged_img, (10, 190), (190, 10), (0, 0, 0), 2)
        cv2.line(damaged_img, (100, 0), (100, 200), (0, 0, 0), 2)
        cv2.circle(damaged_img, (100, 100), 50, (0, 0, 0), 2)
        cv2.imwrite(self.damaged_path, damaged_img)

    def tearDown(self):
        self.test_dir.cleanup()

    def test_detect_damage_clean(self):
        res = detect_damage(self.clean_path)
        self.assertEqual(res["damage_type"], "none")
        self.assertLess(res["damage_score"], 0.1)

    def test_detect_damage_heavy(self):
        res = detect_damage(self.damaged_path)
        self.assertNotEqual(res["damage_type"], "none")
        self.assertGreater(res["damage_score"], 0.2)

if __name__ == "__main__":
    unittest.main()
