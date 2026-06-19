import unittest
import os
import tempfile
import pandas as pd
from datetime import date
from src.claim_parser import (
    ClaimRecord,
    UserHistory,
    EvidenceRequirement,
    load_csv_safely,
    parse_claims,
    parse_user_history,
    parse_evidence_requirements
)

class TestCSVLoader(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        
        # Create temp CSVs
        self.claims_path = os.path.join(self.test_dir.name, "claims.csv")
        self.user_history_path = os.path.join(self.test_dir.name, "user_history.csv")
        self.evidence_path = os.path.join(self.test_dir.name, "evidence_requirements.csv")
        
        pd.DataFrame({
            "claim_id": ["C1", "C2"],
            "user_id": ["U1", "U2"],
            "claim_amount": [100.0, 200.50],
            "claim_type": ["Auto", "Property"],
            "date": ["2026-06-19", "2026-06-20"],
            "images": ["img1.png;img2.png", ""]
        }).to_csv(self.claims_path, index=False)
        
        pd.DataFrame({
            "user_id": ["U1", "U2"],
            "past_claim_count": [3, 0],
            "accept_claim": [2, 0],
            "manual_review_claim": [0, 0],
            "rejected_claim": [1, 0],
            "last_90_days_claim_count": [1, 0],
            "history_flags": ["prior_fraud", "none"],
            "history_summary": ["Suspect", "Clean"]
        }).to_csv(self.user_history_path, index=False)
        
        pd.DataFrame({
            "claim_object": ["car", "laptop"],
            "issue_type": ["dent", "crack"],
            "minimum_image_evidence": [2, 1]
        }).to_csv(self.evidence_path, index=False)

    def tearDown(self):
        self.test_dir.cleanup()

    def test_load_csv_safely(self):
        df = load_csv_safely(self.claims_path, ["claim_id", "user_id"])
        self.assertEqual(len(df), 2)
        
        with self.assertRaises(ValueError):
            load_csv_safely(self.claims_path, ["non_existent_column"])

    def test_parse_claims(self):
        claims = parse_claims(self.claims_path)
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0].claim_id, "C1")
        self.assertEqual(claims[0].images, ["img1.png", "img2.png"])
        self.assertEqual(claims[1].images, [])

    def test_parse_user_history(self):
        histories = parse_user_history(self.user_history_path)
        self.assertEqual(len(histories), 2)
        self.assertEqual(histories[0].user_id, "U1")
        self.assertEqual(histories[0].history_flags, ["prior_fraud"])
        self.assertEqual(histories[1].history_summary, "Clean")

    def test_parse_evidence_requirements(self):
        reqs = parse_evidence_requirements(self.evidence_path)
        self.assertEqual(len(reqs), 2)
        self.assertEqual(reqs[0].claim_object, "car")
        self.assertEqual(reqs[0].minimum_image_evidence, 2)

    def test_extract_claim_info(self):
        from src.claim_parser import extract_claim_info
        
        # Test basic laptop screen crack
        res = extract_claim_info("My laptop screen cracked after falling.")
        self.assertEqual(res["issue_type"], "crack")
        self.assertEqual(res["object_part"], "screen")

        # Test car bumper dent
        res2 = extract_claim_info("The rear bumper of my vehicle has a dent.")
        self.assertEqual(res2["issue_type"], "dent")
        self.assertEqual(res2["object_part"], "rear_bumper")

        # Test unknown case
        res3 = extract_claim_info("Something is wrong with my item.")
        self.assertEqual(res3["issue_type"], "unknown")
        self.assertEqual(res3["object_part"], "item")

if __name__ == "__main__":
    unittest.main()
