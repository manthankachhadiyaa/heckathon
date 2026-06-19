import unittest
import os
import tempfile
import cv2
import numpy as np
from src.image_validator import (
    check_blur,
    check_brightness,
    check_visibility,
    validate_image
)

class TestImageValidator(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        
        # Create different test images
        self.good_path = os.path.join(self.test_dir.name, "good.jpg")
        self.blurry_path = os.path.join(self.test_dir.name, "blurry.jpg")
        self.dark_path = os.path.join(self.test_dir.name, "dark.jpg")
        self.flat_path = os.path.join(self.test_dir.name, "flat.jpg")
        
        # 1. Good image with sharp features/pattern (high variance, normal brightness)
        good_img = np.ones((300, 300, 3), dtype=np.uint8) * 128
        # Draw some sharp lines/circles to create high Laplacian variance
        cv2.circle(good_img, (150, 150), 50, (255, 255, 255), -1)
        cv2.rectangle(good_img, (30, 30), (100, 100), (100, 255, 100), 5)
        for i in range(0, 300, 10):
            cv2.line(good_img, (i, 0), (300-i, 300), (0, 0, 255), 2)
        cv2.imwrite(self.good_path, good_img)

        # 2. Blurry image (apply strong Gaussian blur on the good one)
        blurry_img = cv2.GaussianBlur(good_img, (21, 21), 0)
        cv2.imwrite(self.blurry_path, blurry_img)

        # 3. Dark image (low brightness)
        dark_img = np.ones((300, 300, 3), dtype=np.uint8) * 10
        cv2.imwrite(self.dark_path, dark_img)

        # 4. Flat / Solid color image (obstructed/no detail)
        flat_img = np.ones((300, 300, 3), dtype=np.uint8) * 128
        cv2.imwrite(self.flat_path, flat_img)

    def tearDown(self):
        self.test_dir.cleanup()

    def test_check_blur(self):
        good = cv2.imread(self.good_path)
        blurry = cv2.imread(self.blurry_path)
        
        self.assertFalse(check_blur(good, threshold=100.0))
        self.assertTrue(check_blur(blurry, threshold=100.0))

    def test_check_brightness(self):
        good = cv2.imread(self.good_path)
        dark = cv2.imread(self.dark_path)
        
        # good img mean is normal
        self.assertFalse(check_brightness(good, low_threshold=30.0, high_threshold=240.0))
        # dark img mean is too low
        self.assertTrue(check_brightness(dark, low_threshold=30.0, high_threshold=240.0))

    def test_check_visibility(self):
        good = cv2.imread(self.good_path)
        flat = cv2.imread(self.flat_path)
        
        # good image has variation/detail
        self.assertFalse(check_visibility(good, std_threshold=15.0))
        # flat image has 0 standard deviation
        self.assertTrue(check_visibility(flat, std_threshold=15.0))

    def test_validate_image_workflow(self):
        # Good image validation
        res_good = validate_image(self.good_path)
        self.assertTrue(res_good["valid_image"])
        self.assertEqual(res_good["risk_flags"], [])

        # Blurry validation
        res_blurry = validate_image(self.blurry_path, blur_threshold=150.0)
        self.assertFalse(res_blurry["valid_image"])
        self.assertIn("blurry_image", res_blurry["risk_flags"])

        # Dark validation
        res_dark = validate_image(self.dark_path, low_brightness_threshold=30.0)
        self.assertFalse(res_dark["valid_image"])
        self.assertIn("low_light_or_glare", res_dark["risk_flags"])

        # Obstructed/Flat validation
        res_flat = validate_image(self.flat_path, visibility_threshold=15.0)
        self.assertFalse(res_flat["valid_image"])
        self.assertIn("cropped_or_obstructed", res_flat["risk_flags"])

if __name__ == "__main__":
    unittest.main()
