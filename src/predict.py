"""CLI inference script for scoring new Mobile Wallet transactions.

Loads the trained scikit-learn pipeline from models/best_fraud_model.joblib,
predicts fraud probability scores, combines them with the 7 business rules
from src/rules.py, and writes a CSV containing fraud_score, decision
(Approve / Review / Block), and human-readable reason.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.pipeline import add_time_and_ratio_features
from src.rules import make_decision


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_fraud_model.joblib"
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "sample_transactions.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "scored_transactions.csv"


def score_transactions(
    input_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Score a CSV of transactions and save predictions with decisions & reasons."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run `python -m src.train` first."
        )
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found at {input_path}.")

    model = joblib.load(model_path)
    df_raw = pd.read_csv(input_path)
    df_features = add_time_and_ratio_features(df_raw)

    # Predict fraud probability (positive class = 1)
    fraud_scores = model.predict_proba(df_features)[:, 1]

    decisions = []
    reasons = []
    for idx, row in df_features.iterrows():
        score = float(fraud_scores[idx])
        decision, reason = make_decision(score, row.to_dict())
        decisions.append(decision)
        reasons.append(reason)

    df_out = df_raw.copy()
    df_out["fraud_score"] = fraud_scores.round(4)
    df_out["decision"] = decisions
    df_out["reason"] = reasons

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_path, index=False)
    return df_out


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for input CSV, output CSV, and model path."""
    parser = argparse.ArgumentParser(
        description="Score Mobile Wallet transactions with ML model + business rules."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to input CSV of transactions.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to save scored CSV output.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved joblib model pipeline.",
    )
    return parser.parse_args()


def main() -> None:
    """Run batch transaction scoring from the command line."""
    args = parse_args()
    scored_df = score_transactions(
        input_path=args.input,
        model_path=args.model,
        output_path=args.output,
    )

    print(f"Scored {len(scored_df):,} transactions successfully.")
    print("\nDecision Breakdown:")
    print(scored_df["decision"].value_counts().to_string())
    print(f"\nSaved scored output to: {args.output}")


if __name__ == "__main__":
    main()