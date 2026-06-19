import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

def evaluate_claim(
    claim_id: str,
    claim_extraction: Dict[str, Any],
    image_analysis: List[Dict[str, Any]],
    evidence_result: Dict[str, Any],
    risk_analysis: Dict[str, Any],
    image_validations: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Evaluates the claim status based on image validation, evidence completeness, 
    matching detected issues, and visual contradiction rules.
    
    Inputs:
    - claim_extraction: Dict with 'issue_type' and 'object_part'
    - image_analysis: List of vision detection results (issue_type, object_part, severity, damage_visible)
    - evidence_result: Dict with 'evidence_standard_met'
    - risk_analysis: Dict with 'risk_flags' and 'risk_score'
    - image_validations: List of quality validations
    
    Output Claim Status allowed values:
    - supported
    - contradicted
    - not_enough_information
    """
    logger.info(f"Evaluating decision status for claim: {claim_id}")
    
    reasons = []
    claim_status = "not_enough_information"

    # Rule 1: If image invalid -> not_enough_information
    any_invalid_image = False
    for idx, img_val in enumerate(image_validations):
        if not img_val.get("valid_image", True):
            any_invalid_image = True
            reasons.append(f"Image {idx+1} is invalid (flags: {img_val.get('risk_flags')})")
            
    if any_invalid_image:
        claim_status = "not_enough_information"
        reasons.append("Claim status set to not_enough_information due to invalid image quality.")
        return {
            "claim_id": claim_id,
            "decision": claim_status,
            "claim_status": claim_status,
            "reasons": reasons,
            "max_damage_score": 0.0,
            "detected_damage_types": [],
            "risk_score": risk_analysis.get("risk_score", 0.0)
        }

    # Rule 2: If evidence standard not met -> not_enough_information
    if not evidence_result.get("evidence_standard_met", False):
        claim_status = "not_enough_information"
        reasons.append(f"Evidence standard not met: {evidence_result.get('evidence_standard_met_reason')}")
        return {
            "claim_id": claim_id,
            "decision": claim_status,
            "claim_status": claim_status,
            "reasons": reasons,
            "max_damage_score": 0.0,
            "detected_damage_types": [],
            "risk_score": risk_analysis.get("risk_score", 0.0)
        }

    claimed_issue = claim_extraction.get("issue_type", "unknown").lower()
    claimed_part = claim_extraction.get("object_part", "unknown").lower()

    # Analyze vision analysis findings
    issue_matched = False
    part_visible_no_damage = False
    detected_types = []
    max_score = 0.0
    sev_map = {"none": 0.0, "low": 0.25, "medium": 0.6, "high": 1.0, "unknown": 0.0}

    for img_an in image_analysis:
        det_issue = img_an.get("issue_type", "none").lower()
        det_part = img_an.get("object_part", "unknown").lower()
        dmg_visible = img_an.get("damage_visible", False)
        severity = img_an.get("severity", "none").lower()
        
        if det_issue != "none":
            detected_types.append(det_issue)
            
        score = sev_map.get(severity, 0.0)
        if score > max_score:
            max_score = score

        # Rule 3 condition: detected issue matches claimed issue
        if det_issue == claimed_issue:
            issue_matched = True
            
        # Rule 4 condition: relevant part clearly visible and no damage exists
        # Part matches and there is no visible damage
        if claimed_part != "unknown" and claimed_part in det_part and not dmg_visible:
            part_visible_no_damage = True

    if issue_matched:
        claim_status = "supported"
        reasons.append(f"Claim supported: Detected issue '{claimed_issue}' matches claimed issue.")
    elif part_visible_no_damage:
        claim_status = "contradicted"
        reasons.append(f"Claim contradicted: Claimed part '{claimed_part}' is visible but no damage exists.")
    else:
        claim_status = "not_enough_information"
        reasons.append("Claim status set to not_enough_information: No matching issues or clear contradictions found.")

    return {
        "claim_id": claim_id,
        "decision": claim_status,
        "claim_status": claim_status,
        "reasons": reasons,
        "max_damage_score": max_score,
        "detected_damage_types": list(set(detected_types)),
        "risk_score": risk_analysis.get("risk_score", 0.0)
    }
