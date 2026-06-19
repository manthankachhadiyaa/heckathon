import os
import json
import logging
import pandas as pd
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity"
]

def format_list(value: Any) -> str:
    """Helper to convert list elements into a semicolon-separated string."""
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    return str(value)

def save_output_csv(results: List[Dict[str, Any]], output_path: str) -> None:
    """
    Saves list of claim validation/evaluation dicts into output.csv.
    Enforces exact column ordering and formatting rules.
    """
    logger.info(f"Validating and writing outputs to {output_path}")

    validated_rows = []
    
    for r in results:
        # Validation checks
        missing_keys = [col for col in REQUIRED_COLUMNS if col not in r]
        if missing_keys:
            raise ValueError(f"Result missing required output column(s): {missing_keys}")
        
        # Build raw row with formatting rules
        row = {
            "user_id": str(r["user_id"]),
            "image_paths": format_list(r["image_paths"]),
            "user_claim": str(r["user_claim"]),
            "claim_object": str(r["claim_object"]),
            "evidence_standard_met": bool(r["evidence_standard_met"]),
            "evidence_standard_met_reason": str(r["evidence_standard_met_reason"]),
            "risk_flags": format_list(r["risk_flags"]),
            "issue_type": str(r["issue_type"]),
            "object_part": str(r["object_part"]),
            "claim_status": str(r["claim_status"]),
            "claim_status_justification": str(r["claim_status_justification"]),
            "supporting_image_ids": format_list(r["supporting_image_ids"]),
            "valid_image": bool(r["valid_image"]),
            "severity": str(r["severity"])
        }
        validated_rows.append(row)

    # Convert to DataFrame with exact column order
    df = pd.DataFrame(validated_rows)
    df = df[REQUIRED_COLUMNS]
    
    df.to_csv(output_path, index=False)
    logger.info(f"Successfully validated and wrote {len(validated_rows)} rows to {output_path}")


def generate_metrics_and_reports(
    results: List[Dict[str, Any]], 
    metrics_path: str, 
    report_path: str
) -> None:
    """
    Generates JSON metrics and a detailed markdown evaluation report.
    """
    logger.info("Generating evaluation metrics and report")
    
    total_claims = len(results)
    if total_claims == 0:
        logger.warning("No results to generate metrics for.")
        return

    # Compute statistics
    supported_count = sum(1 for r in results if r.get("claim_status") == "supported")
    contradicted_count = sum(1 for r in results if r.get("claim_status") == "contradicted")
    nei_count = sum(1 for r in results if r.get("claim_status") == "not_enough_information")
    
    metrics = {
        "summary": {
            "total_processed_claims": total_claims,
            "supported": supported_count,
            "contradicted": contradicted_count,
            "not_enough_information": nei_count,
            "supported_rate": round(supported_count / total_claims, 4),
            "contradicted_rate": round(contradicted_count / total_claims, 4),
            "nei_rate": round(nei_count / total_claims, 4)
        }
    }

    # Save metrics JSON
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    # Generate markdown report
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    report_content = f"""# Multimodal Damage Claim Verification Evaluation Report

This report summarizes the operational decisions made by the verification system.

## Operational Summary

- **Total Claims Processed**: {total_claims}
- **Supported Claims**: {supported_count} ({metrics['summary']['supported_rate']*100:.2f}%)
- **Contradicted Claims**: {contradicted_count} ({metrics['summary']['contradicted_rate']*100:.2f}%)
- **Not Enough Information (NEI)**: {nei_count} ({metrics['summary']['nei_rate']*100:.2f}%)

## Detailed Decisions Log

| User ID | Claim Object | Issue Type | Claim Status | Justification |
|---|---|---|---|---|
"""
    for r in results:
        report_content += f"| {r.get('user_id')} | {r.get('claim_object')} | {r.get('issue_type')} | {r.get('claim_status')} | {r.get('claim_status_justification')} |\n"

    with open(report_path, "w") as f:
        f.write(report_content)
    logger.info(f"Evaluation report saved to {report_path}")
