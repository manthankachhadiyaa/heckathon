import unittest
from src.evaluator import calculate_multiclass_metrics

class TestEvaluator(unittest.TestCase):
    def test_calculate_multiclass_metrics_perfect(self):
        y_true = ["supported", "contradicted", "not_enough_information"]
        y_pred = ["supported", "contradicted", "not_enough_information"]
        
        metrics = calculate_multiclass_metrics(y_true, y_pred)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_precision"], 1.0)
        self.assertEqual(metrics["macro_recall"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)

    def test_calculate_multiclass_metrics_partial(self):
        y_true = ["supported", "supported", "not_enough_information"]
        y_pred = ["supported", "not_enough_information", "not_enough_information"]
        
        metrics = calculate_multiclass_metrics(y_true, y_pred)
        self.assertEqual(metrics["accuracy"], 0.6667)
        # Class details check
        self.assertIn("supported", metrics["class_details"])
        self.assertIn("not_enough_information", metrics["class_details"])

if __name__ == "__main__":
    unittest.main()
