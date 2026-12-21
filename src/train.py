"""Model training, imbalance-handling comparison, and evaluation script.

Trains a baseline DummyClassifier, Logistic Regression (default vs. balanced
class weights), Random Forest (balanced), and Isolation Forest on the
synthetic Mobile Wallet dataset using the leakage-free preprocessing pipeline.
Evaluates strictly on the held-out test set using Precision, Recall, F1,
PR-AUC, and Confusion Matrix.
"""

from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.pipeline import (
    RANDOM_SEED,
    add_time_and_ratio_features,
    build_preprocessor,
    split_data,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "mobile_wallet_transactions.csv"
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_fraud_model.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_CSV_PATH = REPORTS_DIR / "model_comparison.csv"

# 60-30-10 Palette: Obsidian + Teal + Coral
BG_OBSIDIAN = "#121417"
SURFACE_DARK = "#1B1F24"
TEAL_MAIN = "#0E7C7B"
CORAL_ACCENT = "#FF5A5F"
AMBER_ACCENT = "#F2A900"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
GRID_COLOR = "#2A3038"


def apply_dark_theme() -> None:
    """Apply the Obsidian + Teal + Coral matplotlib styling."""
    sns.set_theme(style="darkgrid")
    plt.rcParams.update(
        {
            "figure.facecolor": BG_OBSIDIAN,
            "axes.facecolor": SURFACE_DARK,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "text.color": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "grid.color": GRID_COLOR,
            "savefig.facecolor": BG_OBSIDIAN,
            "savefig.edgecolor": BG_OBSIDIAN,
        }
    )


def evaluate_predictions(
    model_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> Dict[str, object]:
    """Compute imbalanced-friendly metrics for the fraud (positive) class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "model": model_name,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_fraud": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def save_evaluation_plots(
    results_df: pd.DataFrame,
    best_name: str,
    best_cm: np.ndarray,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Save dark-theme model comparison and best confusion matrix plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    apply_dark_theme()

    # Plot 5: Model Comparison Bar Chart (F1 & PR-AUC)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results_df))
    width = 0.36
    ax.bar(x - width / 2, results_df["f1_fraud"], width, label="F1 (Fraud)", color=TEAL_MAIN)
    ax.bar(x + width / 2, results_df["pr_auc"], width, label="PR-AUC", color=CORAL_ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["model"], rotation=18, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Figure 5: Model Comparison on Held-Out Test Set (F1 vs PR-AUC)", fontweight="bold")
    ax.legend(facecolor=SURFACE_DARK, edgecolor=GRID_COLOR)
    plt.tight_layout()
    fig.savefig(output_dir / "05_model_comparison_pr_auc.png", dpi=200)
    plt.close(fig)

    # Plot 6: Confusion Matrix for Best Model
    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.heatmap(
        best_cm,
        annot=True,
        fmt="d",
        cmap=sns.light_palette(TEAL_MAIN, as_cmap=True),
        xticklabels=["Pred Legit", "Pred Fraud"],
        yticklabels=["Actual Legit", "Actual Fraud"],
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Figure 6: Confusion Matrix — {best_name}", fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(output_dir / "06_confusion_matrix_best.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Run full training, comparison, persistence, and plotting workflow."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset missing at {DATA_PATH}. Run src/generator.py first.")

    X_train_raw, X_test_raw, y_train, y_test = split_data(DATA_PATH)
    X_train = add_time_and_ratio_features(X_train_raw)
    X_test = add_time_and_ratio_features(X_test_raw)

    supervised_models: Dict[str, object] = {
        "Baseline (Dummy)": DummyClassifier(strategy="most_frequent"),
        "LogReg (Default)": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "LogReg (Balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    results: List[Dict[str, object]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    confusion_matrices: Dict[str, np.ndarray] = {}

    for name, clf in supervised_models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        if hasattr(pipe, "predict_proba"):
            y_score = pipe.predict_proba(X_test)[:, 1]
        else:
            y_score = y_pred.astype(float)

        metrics = evaluate_predictions(name, y_test, y_pred, y_score)
        results.append(metrics)
        fitted_pipelines[name] = pipe
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)

    # Anomaly Detector: Isolation Forest (fitted strictly on preprocessed X_train)
    iso_prep = build_preprocessor()
    X_train_t = iso_prep.fit_transform(X_train)
    X_test_t = iso_prep.transform(X_test)
    contamination = float(y_train.mean())
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso.fit(X_train_t)
    # IsolationForest returns -1 for anomaly (fraud), 1 for normal
    iso_pred = (iso.predict(X_test_t) == -1).astype(int)
    iso_score = -iso.decision_function(X_test_t)
    results.append(evaluate_predictions("Isolation Forest", y_test, iso_pred, iso_score))

    results_df = pd.DataFrame(results).sort_values(by="pr_auc", ascending=False).reset_index(drop=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_CSV_PATH, index=False)

    # Pick best supervised model by PR-AUC
    best_supervised = results_df[results_df["model"].isin(fitted_pipelines.keys())].iloc[0]
    best_name = str(best_supervised["model"])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_pipelines[best_name], BEST_MODEL_PATH)

    save_evaluation_plots(results_df, best_name, confusion_matrices[best_name])

    print("\n=== Held-Out Test Set Model Comparison ===")
    print(results_df.to_string(index=False))
    print(f"\nBest supervised model saved: {best_name} -> {BEST_MODEL_PATH}")
    print(f"Results CSV saved: {RESULTS_CSV_PATH}")
    print(f"Evaluation plots saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()