import logging
from typing import Dict, List, Any
from src.claim_parser import ClaimRecord, UserHistory

logger = logging.getLogger(__name__)

# Base typical/expected amounts per claim type to compute deviations
CLAIM_TYPE_BASELINES = {
    "auto damage": 2000.0,
    "property damage": 15000.0
}

def analyze_history_row(row: Any, threshold: int = 2) -> Dict[str, List[str]]:
    """
    Analyzes a single user history row (dict or UserHistory object) to generate risk flags.
    Rules:
    - If rejected_claim > accept_claim: add 'user_history_risk'
    - If last_90_days_claim_count exceeds threshold: add 'manual_review_required'
    """
    logger.info("Running risk analysis on user history row")
    risk_flags = []

    if row is None:
        return {"risk_flags": risk_flags}

    # Retrieve values depending on whether input is dict or object
    if hasattr(row, "rejected_claim"):
        rejected = getattr(row, "rejected_claim", 0)
        accepted = getattr(row, "accept_claim", 0)
        last_90_days = getattr(row, "last_90_days_claim_count", 0)
    elif isinstance(row, dict):
        rejected = int(row.get("rejected_claim", 0))
        accepted = int(row.get("accept_claim", 0))
        last_90_days = int(row.get("last_90_days_claim_count", 0))
    else:
        return {"risk_flags": risk_flags}

    if rejected > accepted:
        risk_flags.append("user_history_risk")

    if last_90_days > threshold:
        risk_flags.append("manual_review_required")

    return {"risk_flags": risk_flags}


def analyze_risk(
    claim: ClaimRecord,
    user_history_list: List[UserHistory],
    fraud_weight: float = 0.5,
    deviation_weight: float = 0.3,
    rating_weight: float = 0.2,
    high_risk_threshold: float = 0.7,
    recent_claim_threshold: int = 2
) -> Dict[str, Any]:
    """
    Computes a risk score (0.0 to 1.0) and lists risk flags for a given claim and user history.
    """
    logger.info(f"Analyzing risk for claim {claim.claim_id} by user {claim.user_id}")
    
    # 1. Retrieve user history
    user_hist = None
    for h in user_history_list:
        if h.user_id == claim.user_id:
            user_hist = h
            break

    # Get flags from history row
    history_res = analyze_history_row(user_hist, threshold=recent_claim_threshold)
    risk_flags = history_res["risk_flags"]

    # Compute a base risk score
    if user_hist is None:
        logger.warning(f"No user history found for user: {claim.user_id}.")
        fraud_risk = 0.2
        rating_risk = 0.3
        risk_flags.append("new_user_no_history")
    else:
        # Map past history to fraud risk
        fraud_risk = 1.0 if "user_history_risk" in risk_flags else 0.0
        rating_risk = 0.8 if "manual_review_required" in risk_flags else 0.0

    # 2. Amount deviation risk
    claim_type_lower = claim.claim_type.lower()
    baseline = CLAIM_TYPE_BASELINES.get(claim_type_lower, 5000.0)
    if claim.claim_amount > baseline:
        deviation_ratio = (claim.claim_amount - baseline) / baseline
        deviation_risk = min(deviation_ratio, 1.0)
        if deviation_ratio > 0.5:
            risk_flags.append("high_claim_amount_deviation")
    else:
        deviation_risk = 0.0

    # Calculate overall risk score
    raw_score = (
        (fraud_risk * fraud_weight) + 
        (deviation_risk * deviation_weight) + 
        (rating_risk * rating_weight)
    )
    risk_score = min(max(raw_score, 0.0), 1.0)
    is_high_risk = risk_score >= high_risk_threshold

    if is_high_risk:
        risk_flags.append("risk_score_exceeds_threshold")

    result = {
        "risk_score": float(round(risk_score, 2)),
        "is_high_risk": is_high_risk,
        "risk_flags": risk_flags
    }
    
    logger.info(f"Risk analysis result for claim {claim.claim_id}: {result}")
    return result
