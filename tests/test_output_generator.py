import unittest
import os
import tempfile
import pandas as pd
from src.output_generator import save_output_csv, REQUIRED_COLUMNS

class TestOutputGenerator(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.output_path = os.path.join(self.test_dir.name, "output.csv")
        
        self.sample_results = [
            {
                "user_id": "USR101",
                "image_paths": ["img1.jpg", "img2.jpg"],
                "user_claim": "Auto Damage (CLM001)",
                "claim_object": "car",
                "evidence_standard_met": True,
                "evidence_standard_met_reason": "Met",
                "risk_flags": ["some_risk"],
                "issue_type": "dent",
                "object_part": "bumper",
                "claim_status": "supported",
                "claim_status_justification": "Matches",
                "supporting_image_ids": ["img1.jpg"],
                "valid_image": True,
                "severity": "medium"
            }
        ]

    def tearDown(self):
        self.test_dir.cleanup()

    def test_save_output_csv_exact_columns(self):
        save_output_csv(self.sample_results, self.output_path)
        
        # Load and verify columns
        df = pd.read_csv(self.output_path)
        self.assertEqual(list(df.columns), REQUIRED_COLUMNS)
        self.assertEqual(df.loc[0, "image_paths"], "img1.jpg;img2.jpg")
        self.assertEqual(df.loc[0, "risk_flags"], "some_risk")

    def test_save_output_csv_validation_failure(self):
        # Result missing a key
        invalid_results = [{"user_id": "USR101"}]
        with self.assertRaises(ValueError):
            save_output_csv(invalid_results, self.output_path)

if __name__ == "__main__":
    unittest.main()
