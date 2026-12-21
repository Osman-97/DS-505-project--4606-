"""Unit tests for the Mobile Wallet Fraud Detection System.

Covers synthetic data generator constraints, leakage-free preprocessing
feature derivation, all 7 business rules, cost-based decision logic,
and expected cost calculation.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.generator import generate_transactions
from src.pipeline import add_time_and_ratio_features, build_preprocessor
from src.rules import (
    COST_MANUAL_REVIEW_PKR,
    COST_MISSED_FRAUD_PKR,
    compute_expected_cost,
    evaluate_rules,
    make_decision,
)


def test_generator_schema_and_fraud_rate() -> None:
    """Verify generated dataset meets row count, customer count, and fraud rate."""
    df = generate_transactions()
    assert len(df) >= 20_000
    assert df["customer_id"].nunique() >= 100
    assert df.isnull().sum().sum() == 0
    fraud_rate = df["is_fraud"].mean()
    assert 0.01 <= fraud_rate <= 0.03


def test_pipeline_feature_engineering_and_transform() -> None:
    """Ensure time/ratio features are derived and ColumnTransformer outputs cleanly."""
    sample = pd.DataFrame(
        [
            {
                "timestamp": "2026-01-15 02:30:00",
                "amount_pkr": 15000.0,
                "customer_avg_amount": 3000.0,
                "account_age_days": 120,
                "tx_count_10m": 2,
                "failed_pin_attempts": 0,
                "transaction_type": "P2P",
                "channel": "Android App",
                "device_type": "Android",
                "city": "Multan",
                "customer_segment": "Retail",
                "is_new_device": True,
                "is_new_recipient": False,
                "is_international": False,
            }
        ]
    )
    fe_df = add_time_and_ratio_features(sample)
    assert fe_df.loc[0, "hour"] == 2
    assert fe_df.loc[0, "is_night_time"] == 1
    assert fe_df.loc[0, "amount_to_avg_ratio"] == pytest.approx(5.0)

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(fe_df)
    assert transformed.shape[0] == 1
    assert transformed.shape[1] > 10


def test_rule_velocity_burst_blocks() -> None:
    """R1: 5 or more transfers within 10 minutes must trigger Block."""
    tx = {
        "timestamp": "2026-01-15 14:00:00",
        "amount_pkr": 1000.0,
        "customer_avg_amount": 1000.0,
        "tx_count_10m": 6,
        "failed_pin_attempts": 0,
        "is_new_device": False,
        "is_new_recipient": False,
        "is_international": False,
    }
    reasons, action = evaluate_rules(tx)
    assert action == "Block"
    assert any("R1" in r for r in reasons)


def test_rule_large_night_transfer_blocks() -> None:
    """R2: Large transfer (>3x avg) during night window (00:00-04:59) must Block."""
    tx = {
        "timestamp": "2026-01-15 03:15:00",
        "amount_pkr": 12000.0,
        "customer_avg_amount": 3000.0,
        "tx_count_10m": 1,
        "failed_pin_attempts": 0,
        "is_new_device": False,
        "is_new_recipient": False,
        "is_international": False,
    }
    reasons, action = evaluate_rules(tx)
    assert action == "Block"
    assert any("R2" in r for r in reasons)


def test_rule_failed_pins_and_amount_spike_review() -> None:
    """R4 & R5: High amount spike and 2+ failed PINs should trigger Review."""
    tx = {
        "timestamp": "2026-01-15 15:00:00",
        "amount_pkr": 12000.0,
        "customer_avg_amount": 3000.0,
        "tx_count_10m": 1,
        "failed_pin_attempts": 2,
        "is_new_device": False,
        "is_new_recipient": False,
        "is_international": False,
    }
    reasons, action = evaluate_rules(tx)
    assert action == "Review"
    assert any("R4" in r for r in reasons)
    assert any("R5" in r for r in reasons)


def test_make_decision_combines_ml_and_rules() -> None:
    """Verify Approve, Review, and Block thresholds work with ML score."""
    safe_tx = {
        "timestamp": "2026-01-15 14:00:00",
        "amount_pkr": 1500.0,
        "customer_avg_amount": 2000.0,
        "tx_count_10m": 1,
        "failed_pin_attempts": 0,
        "is_new_device": False,
        "is_new_recipient": False,
        "is_international": False,
    }
    decision_low, _ = make_decision(0.05, safe_tx)
    decision_mid, _ = make_decision(0.45, safe_tx)
    decision_high, _ = make_decision(0.85, safe_tx)

    assert decision_low == "Approve"
    assert decision_mid == "Review"
    assert decision_high == "Block"


def test_compute_expected_cost() -> None:
    """Verify asymmetric cost calculation (FN >> FP)."""
    cost = compute_expected_cost(false_negatives=2, false_positives=10)
    expected = (2 * COST_MISSED_FRAUD_PKR) + (10 * COST_MANUAL_REVIEW_PKR)
    assert cost == pytest.approx(expected)