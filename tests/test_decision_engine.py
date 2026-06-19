import unittest
from src.decision_engine import evaluate_claim

class TestDecisionEngine(unittest.TestCase):
    def test_evaluate_claim_supported(self):
        claim_extraction = {"issue_type": "dent", "object_part": "front_bumper"}
        image_analysis = [{"issue_type": "dent", "object_part": "front_bumper", "severity": "medium", "damage_visible": True}]
        evidence = {"evidence_standard_met": True, "evidence_standard_met_reason": ""}
        risk = {"risk_score": 0.2, "is_high_risk": False, "risk_flags": []}
        image_vals = [{"valid_image": True, "risk_flags": []}]

        res = evaluate_claim("CLM001", claim_extraction, image_analysis, evidence, risk, image_vals)
        self.assertEqual(res["claim_status"], "supported")

    def test_evaluate_claim_contradicted(self):
        claim_extraction = {"issue_type": "dent", "object_part": "front_bumper"}
        # Image analysis shows front_bumper is visible but no damage exists
        image_analysis = [{"issue_type": "none", "object_part": "front_bumper", "severity": "none", "damage_visible": False}]
        evidence = {"evidence_standard_met": True, "evidence_standard_met_reason": ""}
        risk = {"risk_score": 0.2, "is_high_risk": False, "risk_flags": []}
        image_vals = [{"valid_image": True, "risk_flags": []}]

        res = evaluate_claim("CLM002", claim_extraction, image_analysis, evidence, risk, image_vals)
        self.assertEqual(res["claim_status"], "contradicted")

    def test_evaluate_claim_invalid_image(self):
        claim_extraction = {"issue_type": "dent", "object_part": "front_bumper"}
        image_analysis = [{"issue_type": "dent", "object_part": "front_bumper", "severity": "medium", "damage_visible": True}]
        evidence = {"evidence_standard_met": True, "evidence_standard_met_reason": ""}
        risk = {"risk_score": 0.2, "is_high_risk": False, "risk_flags": []}
        image_vals = [{"valid_image": False, "risk_flags": ["blurry_image"]}]

        res = evaluate_claim("CLM003", claim_extraction, image_analysis, evidence, risk, image_vals)
        self.assertEqual(res["claim_status"], "not_enough_information")

if __name__ == "__main__":
    unittest.main()
