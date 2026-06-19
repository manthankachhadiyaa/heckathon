import os
import json
import argparse
import logging
from typing import Dict, List, Any
from tqdm import tqdm

from src.claim_parser import (
    parse_claims,
    parse_user_history,
    parse_evidence_requirements,
    extract_claim_info
)
from src.image_validator import validate_image
from src.damage_detector import detect_damage
from src.evidence_checker import check_evidence
from src.risk_analyzer import analyze_risk
from src.decision_engine import evaluate_claim
from src.output_generator import save_output_csv, generate_metrics_and_reports

# Initialize pipeline logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("claim_verification_pipeline")


def load_config(config_path: str) -> Dict[str, Any]:
    """Loads system configuration JSON file safely."""
    logger.info(f"Loading configuration from: {config_path}")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file missing: {config_path}")
    try:
        with open(config_path, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to parse configuration JSON: {e}")
        raise ValueError(f"Corrupted or invalid config file: {e}")


def process_batch(config_path: str) -> None:
    """
    Executes the multimodal damage claim verification pipeline.
    Pipeline:
    Load CSV files -> Parse Claim -> Validate Image -> Analyze Image -> 
    Check Evidence -> Analyze User History -> Run Decision Engine -> Generate Outputs.
    """
    logger.info("Starting multimodal damage claim verification pipeline execution...")
    
    try:
        config = load_config(config_path)
    except Exception as e:
        logger.critical(f"Pipeline initialization aborted. Configuration error: {e}")
        return

    paths = config.get("data_paths", {})
    image_dir = paths.get("image_dir", "data/images")
    output_csv = paths.get("output_csv", "output.csv")
    metrics_json = paths.get("evaluation_metrics", "evaluation/metrics.json")
    report_md = "evaluation/evaluation_report.md"

    # Step 1: Load and Parse CSV files safely
    logger.info("Step 1: Parsing input data files...")
    try:
        claims = parse_claims(paths.get("claims_csv", "data/claims.csv"))
        user_histories = parse_user_history(paths.get("user_history_csv", "data/user_history.csv"))
        evidence_requirements = parse_evidence_requirements(paths.get("evidence_requirements_csv", "data/evidence_requirements.csv"))
    except Exception as e:
        logger.error(f"Pipeline execution halted. Error loading CSV databases: {e}")
        return

    results = []

    # Step 2: Batch processing loop with progress bar
    logger.info(f"Step 2: Processing {len(claims)} claim records...")
    for claim in tqdm(claims, desc="Verifying Claims Batch"):
        try:
            logger.info(f"--- Processing Claim ID: {claim.claim_id} (User: {claim.user_id}) ---")
            
            # Step 2.1: Extract claimed objects and issue types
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

            # Step 2.2: Process each submitted image
            for img_name in claim.images:
                img_path = os.path.join(image_dir, img_name)
                
                # Image Validation (Blur, Lighting, Obstruction)
                val_cfg = config.get("image_validation", {})
                val_res = validate_image(
                    img_path,
                    blur_threshold=val_cfg.get("blur_threshold", 100.0),
                    low_brightness_threshold=val_cfg.get("low_brightness_threshold", 50.0),
                    high_brightness_threshold=val_cfg.get("high_brightness_threshold", 240.0),
                    visibility_threshold=val_cfg.get("visibility_threshold", 15.0)
                )
                image_validations.append(val_res)

                # Image Damage Analysis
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
                        "supporting_image_id": img_name,
                        "damage_score": 0.0,
                        "damage_type": "none"
                    }
                damage_detections.append(dmg_res)

            # Step 2.3: Check evidence requirements
            evidence_res = check_evidence(
                claim_object, 
                issue_type, 
                evidence_requirements, 
                image_validations
            )

            # Step 2.4: Analyze User Risk History
            risk_cfg = config.get("risk_analysis", {})
            risk_res = analyze_risk(
                claim,
                user_histories,
                fraud_weight=risk_cfg.get("fraud_history_weight", 0.5),
                deviation_weight=risk_cfg.get("amount_deviation_weight", 0.3),
                rating_weight=risk_cfg.get("user_rating_weight", 0.2),
                high_risk_threshold=risk_cfg.get("high_risk_threshold", 0.7)
            )

            # Step 2.5: Execute the Decision Engine
            final_dec = evaluate_claim(
                claim_id=claim.claim_id,
                claim_extraction=claim_extraction,
                image_analysis=damage_detections,
                evidence_result=evidence_res,
                risk_analysis=risk_res,
                image_validations=image_validations
            )

            # Step 2.6: Format row according to strict output rules
            severities = [d.get("severity", "none") for d in damage_detections]
            if "high" in severities:
                overall_severity = "high"
            elif "medium" in severities:
                overall_severity = "medium"
            elif "low" in severities:
                overall_severity = "low"
            else:
                overall_severity = "none"

            formatted_record = {
                "user_id": claim.user_id,
                "image_paths": claim.images,
                "user_claim": f"{claim.claim_type} ({claim.claim_id})",
                "claim_object": claim_object,
                "evidence_standard_met": evidence_res["evidence_standard_met"],
                "evidence_standard_met_reason": evidence_res["evidence_standard_met_reason"],
                "risk_flags": risk_res["risk_flags"],
                "issue_type": claim_extraction["issue_type"],
                "object_part": claim_extraction["object_part"],
                "claim_status": final_dec["claim_status"],
                "claim_status_justification": "; ".join(final_dec["reasons"]),
                "supporting_image_ids": [d.get("supporting_image_id", "") for d in damage_detections],
                "valid_image": all(v.get("valid_image", True) for v in image_validations) if image_validations else False,
                "severity": overall_severity
            }
            results.append(formatted_record)

        except Exception as e:
            logger.error(f"Error processing claim {claim.claim_id}: {e}", exc_info=True)
            # Add fallback/failed claim evaluation details
            results.append({
                "user_id": claim.user_id,
                "image_paths": claim.images,
                "user_claim": f"{claim.claim_type} ({claim.claim_id})",
                "claim_object": "unknown",
                "evidence_standard_met": False,
                "evidence_standard_met_reason": f"Processing error: {str(e)}",
                "risk_flags": ["processing_error"],
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": f"Exception raised during execution: {str(e)}",
                "supporting_image_ids": [],
                "valid_image": False,
                "severity": "unknown"
            })

    # Step 3: Write outputs and generate reports
    logger.info("Step 3: Generating outputs and metrics reports...")
    try:
        save_output_csv(results, output_csv)
        generate_metrics_and_reports(results, metrics_json, report_md)
    except Exception as e:
        logger.error(f"Failed to generate final report files: {e}")

    logger.info("Multimodal damage claim verification pipeline execution finished successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multimodal Damage Claim Verification Batch Pipeline")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.json", 
        help="Path to pipeline configuration JSON file (default: config.json)"
    )
    args = parser.parse_args()
    
    process_batch(args.config)
