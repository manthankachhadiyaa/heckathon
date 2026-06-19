import unittest
from datetime import date
from src.claim_parser import ClaimRecord, UserHistory
from src.risk_analyzer import analyze_risk, analyze_history_row

class TestRiskAnalyzer(unittest.TestCase):
    def setUp(self):
        self.claim = ClaimRecord(
            claim_id="CLM001",
            user_id="USR101",
            claim_amount=3000.0,  # exceeds auto baseline of 2000
            claim_type="Auto Damage",
            date=date(2026, 6, 19),
            images=[]
        )
        self.user_history = [
            UserHistory(
                user_id="USR101",
                past_claim_count=3,
                accept_claim=2,
                manual_review_claim=0,
                rejected_claim=1,
                last_90_days_claim_count=1,
                history_flags=["none"],
                history_summary="Clean"
            ),
            UserHistory(
                user_id="USR102",
                past_claim_count=5,
                accept_claim=1,
                manual_review_claim=1,
                rejected_claim=3,  # rejected > accepted -> user_history_risk
                last_90_days_claim_count=4,  # > threshold -> manual_review_required
                history_flags=["fraud"],
                history_summary="Fraud suspicious"
            )
        ]

    def test_analyze_history_row(self):
        # USR101: rejected=1, accepted=2, last_90_days=1. Threshold = 2
        res1 = analyze_history_row(self.user_history[0], threshold=2)
        self.assertEqual(res1["risk_flags"], [])

        # USR102: rejected=3, accepted=1, last_90_days=4. Threshold = 2
        res2 = analyze_history_row(self.user_history[1], threshold=2)
        self.assertIn("user_history_risk", res2["risk_flags"])
        self.assertIn("manual_review_required", res2["risk_flags"])

    def test_analyze_risk_low_risk(self):
        res = analyze_risk(self.claim, self.user_history)
        self.assertFalse(res["is_high_risk"])
        # Amount deviation: (3000-2000)/2000 = 0.5. deviation_risk = 0.5.
        # fraud: 0.0, rating: 0.0.
        # Score = 0.0*0.5 + 0.5*0.3 + 0.0*0.2 = 0.15
        self.assertAlmostEqual(res["risk_score"], 0.15, places=2)

    def test_analyze_risk_high_risk_fraud(self):
        high_risk_claim = ClaimRecord(
            claim_id="CLM002",
            user_id="USR102",
            claim_amount=1000.0,
            claim_type="Auto Damage",
            date=date(2026, 6, 19),
            images=[]
        )
        res = analyze_risk(high_risk_claim, self.user_history, recent_claim_threshold=2)
        self.assertIn("user_history_risk", res["risk_flags"])
        self.assertIn("manual_review_required", res["risk_flags"])

if __name__ == "__main__":
    unittest.main()
