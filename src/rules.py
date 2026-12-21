"""Business rules engine and cost-based decision logic for Mobile Wallet fraud.

Implements 7 domain-specific rules and combines rule triggers with the ML
model's fraud probability score to output an Approve / Review / Block decision
along with a human-readable reason.
"""

from typing import Any, Dict, List, Tuple

import pandas as pd


# Cost assumptions (PKR) used to justify decision thresholds
COST_MISSED_FRAUD_PKR = 15_000.0
COST_MANUAL_REVIEW_PKR = 350.0

# Thresholds derived from asymmetric cost (FN >> FP)
REVIEW_THRESHOLD = 0.30
BLOCK_THRESHOLD = 0.70

NIGHT_HOURS = set(range(0, 5))  # 00:00 - 04:59

RULES_TABLE: List[Dict[str, str]] = [
    {
        "rule_id": "R1_VELOCITY_BURST",
        "condition": "tx_count_10m >= 5",
        "action": "Block",
        "reason": "Velocity burst: 5+ transfers within 10 minutes",
        "fp_risk": "Medium (active merchants or bulk payouts)",
    },
    {
        "rule_id": "R2_LARGE_NIGHT",
        "condition": "hour in [0..4] and amount_pkr > 3 * customer_avg_amount",
        "action": "Block",
        "reason": "Large night-time transfer above 3x customer average",
        "fp_risk": "Low",
    },
    {
        "rule_id": "R3_NEW_DEVICE_HIGH",
        "condition": "is_new_device is True and amount_pkr > 2.5 * customer_avg_amount",
        "action": "Review",
        "reason": "High-value transfer from a newly logged-in device",
        "fp_risk": "Medium (legitimate phone upgrade)",
    },
    {
        "rule_id": "R4_AMOUNT_SPIKE",
        "condition": "amount_pkr > 3.5 * customer_avg_amount",
        "action": "Review",
        "reason": "Amount exceeds 3.5x customer typical spending",
        "fp_risk": "Medium (rent, tuition, or emergency payments)",
    },
    {
        "rule_id": "R5_FAILED_PINS",
        "condition": "failed_pin_attempts >= 2",
        "action": "Review",
        "reason": "Multiple failed PIN attempts prior to transfer",
        "fp_risk": "Low-Medium (user mistyped PIN)",
    },
    {
        "rule_id": "R6_NEW_INTL_RECIPIENT",
        "condition": "is_new_recipient is True and is_international is True",
        "action": "Review",
        "reason": "International transfer to a new recipient",
        "fp_risk": "Low",
    },
    {
        "rule_id": "R7_NIGHT_NEW_COMBO",
        "condition": "is_new_device and is_new_recipient and hour in [0..4]",
        "action": "Block",
        "reason": "New device + new recipient during night window",
        "fp_risk": "Very Low",
    },
]


def _extract_hour(row: Dict[str, Any]) -> int:
    """Safely parse transaction hour (0-23) from timestamp or hour field."""
    if "hour" in row and pd.notna(row["hour"]):
        return int(row["hour"])
    ts = pd.to_datetime(row.get("timestamp"), errors="coerce")
    if pd.isna(ts):
        return 12
    return int(ts.hour)


def evaluate_rules(row: Dict[str, Any]) -> Tuple[List[str], str]:
    """Evaluate all 7 business rules on a single transaction dictionary.

    Returns:
        triggered_reasons: List of human-readable reason strings.
        rule_action: Highest-severity action ('Approve', 'Review', or 'Block').
    """
    amount = float(row.get("amount_pkr", 0.0))
    avg_amount = max(float(row.get("customer_avg_amount", 1.0)), 1.0)
    tx_count_10m = int(row.get("tx_count_10m", 1))
    failed_pins = int(row.get("failed_pin_attempts", 0))
    is_new_device = bool(row.get("is_new_device", False))
    is_new_recipient = bool(row.get("is_new_recipient", False))
    is_international = bool(row.get("is_international", False))
    hour = _extract_hour(row)

    block_reasons: List[str] = []
    review_reasons: List[str] = []

    if tx_count_10m >= 5:
        block_reasons.append("R1: Velocity burst (5+ transfers in 10 mins)")
    if hour in NIGHT_HOURS and amount > 3.0 * avg_amount:
        block_reasons.append("R2: Large night-time transfer (>3x avg)")
    if is_new_device and is_new_recipient and hour in NIGHT_HOURS:
        block_reasons.append("R7: New device + new recipient at night")

    if is_new_device and amount > 2.5 * avg_amount:
        review_reasons.append("R3: High-value transfer from new device")
    if amount > 3.5 * avg_amount:
        review_reasons.append("R4: Amount spike (>3.5x customer avg)")
    if failed_pins >= 2:
        review_reasons.append("R5: Multiple failed PIN attempts (>=2)")
    if is_new_recipient and is_international:
        review_reasons.append("R6: International transfer to new recipient")

    all_reasons = block_reasons + review_reasons
    if block_reasons:
        return all_reasons, "Block"
    if review_reasons:
        return all_reasons, "Review"
    return [], "Approve"


def make_decision(
    fraud_score: float,
    row: Dict[str, Any],
    review_threshold: float = REVIEW_THRESHOLD,
    block_threshold: float = BLOCK_THRESHOLD,
) -> Tuple[str, str]:
    """Combine ML fraud probability score with business rules.

    Returns:
        decision: 'Approve', 'Review', or 'Block'
        reason: Concise explanation for analysts and customers.
    """
    rule_reasons, rule_action = evaluate_rules(row)

    if rule_action == "Block" or fraud_score >= block_threshold:
        reasons = list(rule_reasons)
        if fraud_score >= block_threshold:
            reasons.append(f"ML score {fraud_score:.2f} >= {block_threshold:.2f} (high risk)")
        return "Block", "; ".join(reasons)

    if rule_action == "Review" or fraud_score >= review_threshold:
        reasons = list(rule_reasons)
        if fraud_score >= review_threshold:
            reasons.append(f"ML score {fraud_score:.2f} >= {review_threshold:.2f} (moderate risk)")
        return "Review", "; ".join(reasons)

    return "Approve", "Low ML risk score and no business rules triggered"


def compute_expected_cost(
    false_negatives: int,
    false_positives: int,
    cost_fn: float = COST_MISSED_FRAUD_PKR,
    cost_fp: float = COST_MANUAL_REVIEW_PKR,
) -> float:
    """Calculate total estimated business cost in PKR."""
    return (false_negatives * cost_fn) + (false_positives * cost_fp)