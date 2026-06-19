import unittest
from src.claim_parser import EvidenceRequirement
from src.evidence_checker import check_evidence

class TestEvidenceChecker(unittest.TestCase):
    def setUp(self):
        self.requirements = [
            EvidenceRequirement(claim_object="car", issue_type="dent", minimum_image_evidence=2),
            EvidenceRequirement(claim_object="laptop", issue_type="crack", minimum_image_evidence=1)
        ]

    def test_check_evidence_success(self):
        vals = [
            {"valid_image": True, "risk_flags": []},
            {"valid_image": True, "risk_flags": []}
        ]
        res = check_evidence("car", "dent", self.requirements, vals)
        self.assertTrue(res["evidence_standard_met"])

    def test_check_evidence_insufficient_images(self):
        vals = [
            {"valid_image": True, "risk_flags": []}
        ]
        res = check_evidence("car", "dent", self.requirements, vals)
        self.assertFalse(res["evidence_standard_met"])
        self.assertIn("Insufficient image evidence", res["evidence_standard_met_reason"])

    def test_check_evidence_not_visible(self):
        vals = [
            {"valid_image": False, "risk_flags": ["cropped_or_obstructed"]}
        ]
        res = check_evidence("laptop", "crack", self.requirements, vals)
        self.assertFalse(res["evidence_standard_met"])
        self.assertIn("not visible", res["evidence_standard_met_reason"])

    def test_check_evidence_bad_quality(self):
        vals = [
            {"valid_image": False, "risk_flags": ["blurry_image"]}
        ]
        res = check_evidence("laptop", "crack", self.requirements, vals)
        self.assertFalse(res["evidence_standard_met"])
        self.assertIn("quality", res["evidence_standard_met_reason"])

if __name__ == "__main__":
    unittest.main()
