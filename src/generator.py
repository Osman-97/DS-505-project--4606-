"""Seeded synthetic transaction generator for Scenario 1: Mobile Wallet App.

Generates 25,000 realistic mobile wallet transactions across 300 customers
with mixed feature types (numeric, categorical, timestamp, boolean) and a
controlled fraud rate between 1% and 3%.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


RANDOM_SEED = 42
NUM_TRANSACTIONS = 25_000
NUM_CUSTOMERS = 300
TARGET_FRAUD_RATE = 0.023  # Strictly between 1% and 3%

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FULL_DATASET_PATH = DATA_DIR / "mobile_wallet_transactions.csv"
SAMPLE_DATASET_PATH = DATA_DIR / "sample_transactions.csv"
SAMPLE_SIZE = 500


def build_customer_profiles(
    rng: np.random.Generator, num_customers: int = NUM_CUSTOMERS
) -> pd.DataFrame:
    """Create baseline behavioral profiles for synthetic customers."""
    customer_ids = [f"CUST_{i:04d}" for i in range(1, num_customers + 1)]
    segments = rng.choice(
        ["student", "salaried", "merchant", "freelancer"],
        size=num_customers,
        p=[0.25, 0.45, 0.20, 0.10],
    )
    cities = rng.choice(
        ["Multan", "Lahore", "Karachi", "Islamabad", "Faisalabad"],
        size=num_customers,
        p=[0.30, 0.25, 0.20, 0.15, 0.10],
    )
    avg_amount_map = {
        "student": 2_200.0,
        "salaried": 7_500.0,
        "merchant": 18_000.0,
        "freelancer": 11_000.0,
    }
    avg_tx_amount = np.array(
        [avg_amount_map[seg] * rng.uniform(0.75, 1.35) for seg in segments]
    )
    account_age_days = rng.integers(30, 1_500, size=num_customers)

    return pd.DataFrame(
        {
            "customer_id": customer_ids,
            "customer_segment": segments,
            "home_city": cities,
            "customer_avg_amount": np.round(avg_tx_amount, 2),
            "account_age_days": account_age_days,
        }
    )


def generate_transactions(
    num_transactions: int = NUM_TRANSACTIONS,
    num_customers: int = NUM_CUSTOMERS,
    target_fraud_rate: float = TARGET_FRAUD_RATE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate synthetic Mobile Wallet transactions with injected fraud patterns.

    Compulsory fraud patterns implemented:
        1. Velocity burst: 5 or more transfers within 10 minutes.
        2. New-device login flag: transfers shortly after a new device login.
        3. Large night-time transfers: unusually high amounts between 00:00 and 05:00.

    Also injects stealthy fraud cases and noisy legitimate cases to avoid
    trivial separability.
    """
    rng = np.random.default_rng(seed)
    profiles = build_customer_profiles(rng, num_customers=num_customers)

    start_ts = pd.Timestamp("2025-01-01 00:00:00")
    end_ts = pd.Timestamp("2025-03-31 23:59:59")
    total_seconds = int((end_ts - start_ts).total_seconds())

    num_fraud = int(round(num_transactions * target_fraud_rate))
    num_legit = num_transactions - num_fraud

    # Base legitimate transactions
    cust_idx = rng.integers(0, num_customers, size=num_legit)
    legit_cust = profiles.iloc[cust_idx].reset_index(drop=True)

    # Skew legitimate hours toward daytime (08:00 - 22:00)
    hour_probs = np.array(
        [
            0.01, 0.008, 0.006, 0.006, 0.008, 0.012,
            0.025, 0.04, 0.055, 0.065, 0.07, 0.07,
            0.075, 0.075, 0.07, 0.065, 0.065, 0.065,
            0.06, 0.05, 0.04, 0.03, 0.02, 0.01,
        ]
    )
    hour_probs = hour_probs / hour_probs.sum()

    days_offset = rng.integers(0, 90, size=num_legit)
    hours = rng.choice(np.arange(24), size=num_legit, p=hour_probs)
    minutes = rng.integers(0, 60, size=num_legit)
    seconds = rng.integers(0, 60, size=num_legit)
    legit_timestamps = (
        start_ts
        + pd.to_timedelta(days_offset, unit="D")
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(minutes, unit="m")
        + pd.to_timedelta(seconds, unit="s")
    )

    # Amounts around customer's typical spending
    legit_amounts = np.maximum(
        100.0,
        legit_cust["customer_avg_amount"].to_numpy()
        * rng.lognormal(mean=-0.1, sigma=0.55, size=num_legit),
    )

    tx_types = rng.choice(
        ["p2p_transfer", "bill_payment", "merchant_pay", "cash_out", "top_up"],
        size=num_legit,
        p=[0.40, 0.22, 0.20, 0.10, 0.08],
    )
    channels = rng.choice(
        ["android_app", "ios_app", "ussd", "web_portal"],
        size=num_legit,
        p=[0.55, 0.25, 0.12, 0.08],
    )
    device_types = np.where(
        channels == "ios_app",
        "iphone",
        np.where(channels == "ussd", "feature_phone", "android_phone"),
    )
    legit_new_device = rng.random(num_legit) < 0.04
    legit_is_intl = rng.random(num_legit) < 0.02
    legit_failed_pins = rng.choice([0, 1, 2], size=num_legit, p=[0.92, 0.06, 0.02])
    legit_tx_count_10m = rng.choice([1, 2, 3, 4], size=num_legit, p=[0.78, 0.15, 0.05, 0.02])
    legit_receiver_new = rng.random(num_legit) < 0.15
    legit_location = np.where(
        rng.random(num_legit) < 0.90,
        legit_cust["home_city"].to_numpy(),
        rng.choice(["Multan", "Lahore", "Karachi", "Islamabad", "Faisalabad"], size=num_legit),
    )

    # Inject noisy legitimate cases (~2% of legit) so problem is realistic
    noisy_idx = rng.choice(num_legit, size=int(0.02 * num_legit), replace=False)
    half = len(noisy_idx) // 2
    legit_new_device[noisy_idx[:half]] = True
    legit_amounts[noisy_idx[:half]] *= rng.uniform(2.5, 4.0, size=half)
    legit_tx_count_10m[noisy_idx[half:]] = rng.integers(5, 7, size=len(noisy_idx) - half)

    legit_df = pd.DataFrame(
        {
            "customer_id": legit_cust["customer_id"],
            "timestamp": legit_timestamps,
            "amount_pkr": np.round(legit_amounts, 2),
            "customer_avg_amount": legit_cust["customer_avg_amount"],
            "transaction_type": tx_types,
            "channel": channels,
            "device_type": device_types,
            "city": legit_location,
            "customer_segment": legit_cust["customer_segment"],
            "account_age_days": legit_cust["account_age_days"],
            "tx_count_10m": legit_tx_count_10m,
            "failed_pin_attempts": legit_failed_pins,
            "is_new_device": legit_new_device,
            "is_new_recipient": legit_receiver_new,
            "is_international": legit_is_intl,
            "fraud_pattern": "none",
            "is_fraud": 0,
        }
    )

    # Inject fraud patterns
    fraud_rows = []
    velocity_count = int(num_fraud * 0.35)
    new_device_count = int(num_fraud * 0.25)
    night_large_count = int(num_fraud * 0.25)
    stealth_count = num_fraud - (velocity_count + new_device_count + night_large_count)

    def _sample_fraud_customers(n: int) -> pd.DataFrame:
        idx = rng.integers(0, num_customers, size=n)
        return profiles.iloc[idx].reset_index(drop=True)

    # Pattern 1: Velocity burst (5+ transfers within 10 minutes)
    fc = _sample_fraud_customers(velocity_count)
    i = 0
    while i < velocity_count:
        burst_size = int(min(rng.integers(5, 8), velocity_count - i))
        if burst_size < 5 and len(fraud_rows) > 0:
            burst_size = velocity_count - i
        cust = fc.iloc[i]
        burst_start = start_ts + pd.to_timedelta(int(rng.integers(0, total_seconds - 600)), unit="s")
        for j in range(burst_size):
            ts = burst_start + pd.to_timedelta(int(rng.integers(0, 540)), unit="s")
            fraud_rows.append(
                {
                    "customer_id": cust["customer_id"],
                    "timestamp": ts,
                    "amount_pkr": round(float(cust["customer_avg_amount"] * rng.uniform(1.2, 3.2)), 2),
                    "customer_avg_amount": cust["customer_avg_amount"],
                    "transaction_type": str(rng.choice(["p2p_transfer", "cash_out"])),
                    "channel": str(rng.choice(["android_app", "web_portal"])),
                    "device_type": "android_phone",
                    "city": str(rng.choice(["Karachi", "Lahore", "Islamabad"])),
                    "customer_segment": cust["customer_segment"],
                    "account_age_days": int(cust["account_age_days"]),
                    "tx_count_10m": int(max(5, burst_size + rng.integers(0, 2))),
                    "failed_pin_attempts": int(rng.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.2, 0.1])),
                    "is_new_device": bool(rng.random() < 0.60),
                    "is_new_recipient": bool(rng.random() < 0.85),
                    "is_international": bool(rng.random() < 0.08),
                    "fraud_pattern": "velocity_burst",
                    "is_fraud": 1,
                }
            )
        i += burst_size

    # Pattern 2: New-device login flag + unusual transfer
    fc = _sample_fraud_customers(new_device_count)
    for k in range(new_device_count):
        cust = fc.iloc[k]
        ts = start_ts + pd.to_timedelta(int(rng.integers(0, total_seconds)), unit="s")
        fraud_rows.append(
            {
                "customer_id": cust["customer_id"],
                "timestamp": ts,
                "amount_pkr": round(float(cust["customer_avg_amount"] * rng.uniform(2.8, 6.5)), 2),
                "customer_avg_amount": cust["customer_avg_amount"],
                "transaction_type": str(rng.choice(["p2p_transfer", "cash_out", "merchant_pay"])),
                "channel": str(rng.choice(["android_app", "ios_app", "web_portal"])),
                "device_type": str(rng.choice(["android_phone", "iphone"])),
                "city": str(rng.choice(["Multan", "Lahore", "Karachi", "Islamabad"])),
                "customer_segment": cust["customer_segment"],
                "account_age_days": int(cust["account_age_days"]),
                "tx_count_10m": int(rng.choice([1, 2, 3, 4], p=[0.35, 0.35, 0.20, 0.10])),
                "failed_pin_attempts": int(rng.choice([0, 1, 2, 3], p=[0.35, 0.30, 0.25, 0.10])),
                "is_new_device": True,
                "is_new_recipient": bool(rng.random() < 0.90),
                "is_international": bool(rng.random() < 0.15),
                "fraud_pattern": "new_device_login",
                "is_fraud": 1,
            }
        )

    # Pattern 3: Large night-time transfers (00:00 - 05:00)
    fc = _sample_fraud_customers(night_large_count)
    for k in range(night_large_count):
        cust = fc.iloc[k]
        day = int(rng.integers(0, 90))
        hr = int(rng.integers(0, 5))
        ts = start_ts + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hr, unit="h") + pd.to_timedelta(int(rng.integers(0, 3600)), unit="s")
        fraud_rows.append(
            {
                "customer_id": cust["customer_id"],
                "timestamp": ts,
                "amount_pkr": round(float(cust["customer_avg_amount"] * rng.uniform(3.5, 9.0)), 2),
                "customer_avg_amount": cust["customer_avg_amount"],
                "transaction_type": str(rng.choice(["p2p_transfer", "cash_out"])),
                "channel": str(rng.choice(["android_app", "ios_app", "web_portal"])),
                "device_type": str(rng.choice(["android_phone", "iphone"])),
                "city": str(cust["home_city"]),
                "customer_segment": cust["customer_segment"],
                "account_age_days": int(cust["account_age_days"]),
                "tx_count_10m": int(rng.choice([1, 2, 3], p=[0.55, 0.30, 0.15])),
                "failed_pin_attempts": int(rng.choice([0, 1, 2], p=[0.55, 0.30, 0.15])),
                "is_new_device": bool(rng.random() < 0.45),
                "is_new_recipient": bool(rng.random() < 0.80),
                "is_international": bool(rng.random() < 0.12),
                "fraud_pattern": "large_night_transfer",
                "is_fraud": 1,
            }
        )

    # Pattern 4: Stealthy fraud (blends in with legitimate behavior)
    fc = _sample_fraud_customers(stealth_count)
    for k in range(stealth_count):
        cust = fc.iloc[k]
        day = int(rng.integers(0, 90))
        hr = int(rng.integers(8, 22))
        ts = start_ts + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hr, unit="h") + pd.to_timedelta(int(rng.integers(0, 3600)), unit="s")
        fraud_rows.append(
            {
                "customer_id": cust["customer_id"],
                "timestamp": ts,
                "amount_pkr": round(float(cust["customer_avg_amount"] * rng.uniform(0.9, 2.2)), 2),
                "customer_avg_amount": cust["customer_avg_amount"],
                "transaction_type": str(rng.choice(["p2p_transfer", "merchant_pay", "bill_payment"])),
                "channel": str(rng.choice(["android_app", "ios_app"])),
                "device_type": "android_phone",
                "city": str(cust["home_city"]),
                "customer_segment": cust["customer_segment"],
                "account_age_days": int(cust["account_age_days"]),
                "tx_count_10m": int(rng.choice([1, 2], p=[0.75, 0.25])),
                "failed_pin_attempts": int(rng.choice([0, 1], p=[0.85, 0.15])),
                "is_new_device": bool(rng.random() < 0.15),
                "is_new_recipient": bool(rng.random() < 0.50),
                "is_international": False,
                "fraud_pattern": "stealthy_fraud",
                "is_fraud": 1,
            }
        )

    fraud_df = pd.DataFrame(fraud_rows)
    df = pd.concat([legit_df, fraud_df], ignore_index=True)

    # Sort chronologically and assign unique transaction IDs
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN_{i:06d}" for i in range(1, len(df) + 1)])
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    # Sanity checks
    assert len(df) == num_transactions, f"Expected {num_transactions} rows, got {len(df)}"
    fraud_rate = df["is_fraud"].mean()
    assert 0.01 <= fraud_rate <= 0.03, f"Fraud rate {fraud_rate:.4f} outside [0.01, 0.03]"

    return df


def save_datasets(
    df: pd.DataFrame,
    full_path: Path = FULL_DATASET_PATH,
    sample_path: Path = SAMPLE_DATASET_PATH,
    sample_size: int = SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
) -> Tuple[Path, Path]:
    """Save full synthetic dataset and a smaller stratified sample for Git/ZIP."""
    full_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(full_path, index=False)

    sample_df = df.sample(n=min(sample_size, len(df)), random_state=seed).sort_values("timestamp")
    sample_df.to_csv(sample_path, index=False)
    return full_path, sample_path


def main() -> None:
    """Run synthetic data generation and print summary statistics."""
    df = generate_transactions()
    full_path, sample_path = save_datasets(df)
    fraud_count = int(df["is_fraud"].sum())
    fraud_rate = df["is_fraud"].mean() * 100

    print(f"Generated {len(df):,} transactions across {df['customer_id'].nunique()} customers.")
    print(f"Fraud cases: {fraud_count:,} ({fraud_rate:.2f}%)")
    print("Fraud pattern breakdown:")
    print(df["fraud_pattern"].value_counts().to_string())
    print(f"\nSaved full dataset to: {full_path}")
    print(f"Saved sample dataset to: {sample_path}")


if __name__ == "__main__":
    main()
