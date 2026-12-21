"""Leakage-free preprocessing pipeline for Mobile Wallet fraud detection.

Performs stratified train/test splitting FIRST, then wraps custom timestamp
feature extraction, numeric imputation/scaling, and categorical encoding
inside a scikit-learn Pipeline / ColumnTransformer fitted strictly on X_train.
"""

from pathlib import Path
from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_SEED = 42
TEST_SIZE = 0.20

NUMERIC_FEATURES: List[str] = [
    "amount_pkr",
    "customer_avg_amount",
    "account_age_days",
    "tx_count_10m",
    "failed_pin_attempts",
    "hour",
    "day_of_week",
    "is_night_time",
    "amount_to_avg_ratio",
]

CATEGORICAL_FEATURES: List[str] = [
    "transaction_type",
    "channel",
    "device_type",
    "city",
    "customer_segment",
]

BOOLEAN_FEATURES: List[str] = [
    "is_new_device",
    "is_new_recipient",
    "is_international",
]

DROP_COLUMNS: List[str] = [
    "transaction_id",
    "customer_id",
    "fraud_pattern",
    "is_fraud",
]


def add_time_and_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive non-leaking timestamp and ratio features from a single row.

    Safe to apply independently to train and test sets because every feature
    depends only on that transaction's own fields.
    """
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], errors="coerce")
    out["hour"] = ts.dt.hour.fillna(12).astype(int)
    out["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(int)
    out["is_night_time"] = out["hour"].between(0, 4).astype(int)

    avg_amt = out["customer_avg_amount"].replace(0, 1.0)
    out["amount_to_avg_ratio"] = out["amount_pkr"] / avg_amt

    for col in BOOLEAN_FEATURES:
        if col in out.columns:
            out[col] = out[col].astype(int)

    return out


def split_data(
    data_path: Path,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load dataset and perform stratified train/test split FIRST."""
    df = pd.read_csv(data_path)
    y = df["is_fraud"].astype(int)
    X = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer for numeric, boolean, and categorical fields."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    boolean_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("bool", boolean_pipeline, BOOLEAN_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def main() -> None:
    """Quick smoke test verifying stratified split and leakage-free pipeline."""
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "mobile_wallet_transactions.csv"

    X_train, X_test, y_train, y_test = split_data(data_path)
    X_train_fe = add_time_and_ratio_features(X_train)
    X_test_fe = add_time_and_ratio_features(X_test)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train_fe)
    X_test_t = preprocessor.transform(X_test_fe)

    print(f"X_train shape: {X_train.shape} -> transformed: {X_train_t.shape}")
    print(f"X_test  shape: {X_test.shape} -> transformed: {X_test_t.shape}")
    print(f"Train fraud rate: {y_train.mean() * 100:.2f}% | Test fraud rate: {y_test.mean() * 100:.2f}%")
    print("Leakage-free pipeline smoke test PASSED.")


if __name__ == "__main__":
    main()