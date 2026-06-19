import logging
from typing import List, Dict, Any
from src.claim_parser import EvidenceRequirement

logger = logging.getLogger(__name__)

def check_evidence(
    claim_object: str,
    issue_type: str,
    evidence_reqs: List[EvidenceRequirement],
    image_validations: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Checks if the submitted image evidence meets requirements for the given object and issue type.
    
    Rules:
    - Read minimum_image_evidence.
    - Verify whether image analysis provides sufficient evidence.
    - If claimed area is not visible (flagged as 'cropped_or_obstructed'): evidence_standard_met = false
    - If image quality prevents verification (blurry, dark/glare, missing/corrupted): evidence_standard_met = false
    """
    logger.info(f"Checking evidence standard for {claim_object} - {issue_type}")
    
    # 1. Retrieve requirement
    req = None
    for r in evidence_reqs:
        if (r.claim_object.strip().lower() == claim_object.strip().lower() and 
            r.issue_type.strip().lower() == issue_type.strip().lower()):
            req = r
            break

    if req is None:
        logger.warning(f"No evidence requirements found for {claim_object} - {issue_type}")
        # Default minimum is 1 if not specified
        min_evidence = 1
    else:
        min_evidence = req.minimum_image_evidence

    evidence_standard_met = True
    reason = "Evidence meets minimum standards."

    # 2. Check sufficient evidence count
    if len(image_validations) < min_evidence:
        evidence_standard_met = False
        reason = f"Insufficient image evidence: submitted {len(image_validations)}, required minimum {min_evidence}."
        return {
            "evidence_standard_met": evidence_standard_met,
            "evidence_standard_met_reason": reason
        }

    # 3. Verify quality and visibility flags
    for idx, val in enumerate(image_validations):
        flags = val.get("risk_flags", [])
        
        # Check if claimed area is not visible
        if "cropped_or_obstructed" in flags:
            evidence_standard_met = False
            reason = f"Claimed area is not visible in image {idx+1} due to obstruction or crop."
            break
            
        # Check if quality issues prevent verification
        quality_issues = ["blurry_image", "low_light_or_glare", "missing_file", "corrupted_or_unreadable", "failed_to_load"]
        has_quality_issue = any(q in flags for q in quality_issues)
        if has_quality_issue:
            evidence_standard_met = False
            reason = f"Image quality in image {idx+1} prevents verification (flags: {flags})."
            break

    return {
        "evidence_standard_met": evidence_standard_met,
        "evidence_standard_met_reason": reason
    }
