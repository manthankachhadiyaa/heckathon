import os
import json
import logging
import pandas as pd
from typing import List, Dict, Any

from src.claim_parser import (
    parse_claims,
    parse_user_history,
    parse_evidence_requirements
)
from src.image_validator import validate_image
from src.damage_detector import detect_damage
from src.evidence_checker import check_evidence
from src.risk_analyzer import analyze_risk
from src.decision_engine import evaluate_claim

logger = logging.getLogger("evaluator")

def calculate_multiclass_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    """
    Computes overall Accuracy, and class-specific / Macro Precision, Recall, and F1 Score.
    """
    classes = sorted(list(set(y_true + y_pred)))
    
    total = len(y_true)
    if total == 0:
        return {"accuracy": 0.0, "macro_precision": 0.0, "macro_recall": 0.0, "macro_f1": 0.0}

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / total

    class_metrics = {}
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0

    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        class_metrics[c] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4)
        }

        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1

    num_classes = len(classes) if len(classes) > 0 else 1
    
    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision / num_classes, 4),
        "macro_recall": round(macro_recall / num_classes, 4),
        "macro_f1": round(macro_f1 / num_classes, 4),
        "class_details": class_metrics
    }


def evaluate_sample_claims(
    config_path: str,
    sample_claims_path: str,
    output_predictions_csv: str,
    output_metrics_json: str
) -> Dict[str, Any]:
    """
    Runs the pipeline over sample_claims.csv, outputs predictions, and calculates metrics.
    """
    logger.info(f"Loading configuration from {config_path}")
    with open(config_path, "r") as f:
        config = json.load(f)

    paths = config["data_paths"]
    image_dir = paths.get("image_dir", "data/images")

    # Load and parse datasets
    # Parse claims from sample file instead of claims.csv
    claims = parse_claims(sample_claims_path)
    user_histories = parse_user_history(paths.get("user_history_csv", "data/user_history.csv"))
    evidence_reqs = parse_evidence_requirements(paths.get("evidence_requirements_csv", "data/evidence_requirements.csv"))

    # Load ground truths directly using pandas to compare
    df_samples = pd.read_csv(sample_claims_path)
    ground_truth_map = {}
    for _, row in df_samples.iterrows():
        ground_truth_map[str(row["claim_id"])] = str(row.get("ground_truth_status", "unknown")).strip().lower()

    predictions = []
    y_true = []
    y_pred = []

    for claim in claims:
        # Extract object and issue types
        claim_type_lower = claim.claim_type.lower()
        if "auto" in claim_type_lower:
            claim_object = "car"
            if any("scratch" in img.lower() for img in claim.images):
                issue_type = "scratch"
            elif any("crash" in img.lower() or "bay" in img.lower() or "windshield" in img.lower() for img in claim.images):
                issue_type = "crack"
            else:
                issue_type = "dent"
        elif "property" in claim_type_lower:
            claim_object = "package"
            issue_type = "torn_packaging"
        else:
            claim_object = "laptop"
            issue_type = "crack"

        claim_extraction = {
            "issue_type": issue_type,
            "object_part": "front_bumper" if claim_object == "car" else "box" if claim_object == "package" else "screen"
        }

        image_validations = []
        damage_detections = []

        for img_name in claim.images:
            img_path = os.path.join(image_dir, img_name)
            
            # Validate
            val_cfg = config.get("image_validation", {})
            val_res = validate_image(
                img_path,
                blur_threshold=val_cfg.get("blur_threshold", 100.0),
                low_brightness_threshold=val_cfg.get("low_brightness_threshold", 50.0),
                high_brightness_threshold=val_cfg.get("high_brightness_threshold", 240.0),
                visibility_threshold=val_cfg.get("visibility_threshold", 15.0)
            )
            image_validations.append(val_res)

            # Detect
            if val_res.get("valid_image") or "missing_file" not in val_res.get("risk_flags", []):
                dmg_cfg = config.get("damage_detection", {})
                dmg_res = detect_damage(
                    img_path,
                    edge_threshold_low=dmg_cfg.get("edge_threshold_low", 50),
                    edge_threshold_high=dmg_cfg.get("edge_threshold_high", 150),
                    min_damage_contour_area=dmg_cfg.get("min_damage_contour_area", 100)
                )
            else:
                dmg_res = {
                    "issue_type": "none",
                    "object_part": "unknown",
                    "severity": "none",
                    "damage_visible": False,
                    "supporting_image_id": img_name
                }
            damage_detections.append(dmg_res)

        evidence_res = check_evidence(claim_object, issue_type, evidence_reqs, image_validations)
        
        risk_cfg = config.get("risk_analysis", {})
        risk_res = analyze_risk(
            claim,
            user_histories,
            fraud_weight=risk_cfg.get("fraud_history_weight", 0.5),
            deviation_weight=risk_cfg.get("amount_deviation_weight", 0.3),
            rating_weight=risk_cfg.get("user_rating_weight", 0.2),
            high_risk_threshold=risk_cfg.get("high_risk_threshold", 0.7)
        )

        final_dec = evaluate_claim(
            claim_id=claim.claim_id,
            claim_extraction=claim_extraction,
            image_analysis=damage_detections,
            evidence_result=evidence_res,
            risk_analysis=risk_res,
            image_validations=image_validations
        )

        pred_status = final_dec["claim_status"]
        gt_status = ground_truth_map.get(str(claim.claim_id), "unknown")

        predictions.append({
            "claim_id": claim.claim_id,
            "ground_truth_status": gt_status,
            "predicted_status": pred_status
        })

        if gt_status != "unknown":
            y_true.append(gt_status)
            y_pred.append(pred_status)

    # Write predictions CSV
    os.makedirs(os.path.dirname(output_predictions_csv), exist_ok=True)
    pd.DataFrame(predictions).to_csv(output_predictions_csv, index=False)
    logger.info(f"Predictions written to {output_predictions_csv}")

    # Calculate metrics
    metrics = calculate_multiclass_metrics(y_true, y_pred)
    
    # Write metrics JSON
    os.makedirs(os.path.dirname(output_metrics_json), exist_ok=True)
    with open(output_metrics_json, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics written to {output_metrics_json}")

    # Generate the evaluation report markdown file
    total_claims = len(claims)
    total_images = sum(len(claim.images) for claim in claims)
    model_calls = total_images
    input_tokens = total_images * 1000 + total_claims * 500
    output_tokens = total_images * 200
    total_tokens = input_tokens + output_tokens
    
    # Pricing estimation (Gemini 1.5 Flash rates)
    est_cost = (input_tokens * 0.075 / 1000000.0) + (output_tokens * 0.30 / 1000000.0)
    
    # Estimate runtime based on real-time check or simulated timing
    est_runtime_sec = total_images * 0.15 # simple local heuristic time estimate
    
    report_md_path = "evaluation/evaluation_report.md"
    report_content = f"""# Multimodal Verification Evaluation Report

This report summarizes the operational and performance statistics for the Multimodal Damage Claim Verification system.

## Performance Metrics

- **Accuracy**: {metrics.get("accuracy", 0.0)*100:.2f}%
- **Macro Precision**: {metrics.get("macro_precision", 0.0)*100:.2f}%
- **Macro Recall**: {metrics.get("macro_recall", 0.0)*100:.2f}%
- **Macro F1 Score**: {metrics.get("macro_f1", 0.0)*100:.2f}%

## Processing Statistics

- **Number of Claims Processed**: {total_claims}
- **Number of Images Processed**: {total_images}

## Vision Model Simulation Estimates

- **Approximate Model Calls**: {model_calls}
- **Approximate Input Tokens**: {input_tokens}
- **Approximate Output Tokens**: {output_tokens}
- **Total Token Count**: {total_tokens}
- **Estimated API Cost**: ${est_cost:.6f} (Based on Gemini 1.5 Flash rates)
- **Estimated Runtime**: {est_runtime_sec:.3f} seconds

## API Considerations & Strategies

### TPM/RPM Considerations
- Gemini 1.5 Flash has a free-tier rate limit of 15 RPM (Requests Per Minute) and 1M TPM (Tokens Per Minute).
- For large production batches, implement a token bucket or sliding-window rate limiter to keep calls below configured tier limits.

### Retry Strategy
- Wrap API calls with exponential backoff and randomized jitter to handle `429 (Rate Limit Exceeded)` and `5xx (Server Error)` responses.
- Recommended configuration: Max 5 retries, starting backoff of 2 seconds, multiplier of 2.0.

### Caching Strategy
- Use context caching (supported natively by Gemini) for static system instructions or few-shot examples when processing batches.
- Hash and cache image analysis results locally to avoid redundant model invocations for identical images.

## Limitations
1. **Heuristic Baseline Limitations**: Local edge and contour heuristics can struggle on extremely low-contrast surfaces or complex lighting.
2. **Resolution Restrictions**: Resizing images below 200x200 pixel thresholds will significantly decrease OCR and fine-detail detection quality.
3. **Reflections vs. Damage**: Shiny car/screen surfaces can generate edge contours from environment reflections, occasionally leading to false-positive scratch detections.
"""

    with open(report_md_path, "w") as f:
        f.write(report_content)
    logger.info(f"Evaluation report automatically written to {report_md_path}")

    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    evaluate_sample_claims(
        config_path="config.json",
        sample_claims_path="data/sample_claims.csv",
        output_predictions_csv="evaluation/sample_predictions.csv",
        output_metrics_json="evaluation/metrics.json"
    )
