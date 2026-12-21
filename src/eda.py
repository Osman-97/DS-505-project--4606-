
"""Styled Exploratory Data Analysis (EDA) for Mobile Wallet transactions.

Performs automated data-quality checks using Python assert statements, saves
4 high-resolution plots styled with the Obsidian + Teal + Coral (60-30-10)
palette, and exports an interactive dark-theme HTML summary report.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "mobile_wallet_transactions.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
HTML_REPORT_PATH = PROJECT_ROOT / "reports" / "eda_summary.html"

# 60-30-10 Color Palette: Obsidian + Teal + Coral (Dark Theme)
BG_OBSIDIAN = "#121417"
SURFACE_DARK = "#1B1F24"
TEAL_MAIN = "#0E7C7B"
CORAL_ACCENT = "#FF5A5F"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
GRID_COLOR = "#2A3038"


def apply_dark_theme() -> None:
    """Configure matplotlib/seaborn with the 60-30-10 dark theme."""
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
            "grid.alpha": 0.6,
            "savefig.facecolor": BG_OBSIDIAN,
            "savefig.edgecolor": BG_OBSIDIAN,
        }
    )


def run_data_assertions(df: pd.DataFrame) -> None:
    """Validate dataset schema, completeness, and project constraints."""
    assert len(df) >= 20_000, f"Expected >= 20,000 rows, got {len(df)}"
    assert df["customer_id"].nunique() >= 100, "Expected >= 100 unique customers"
    assert df.isnull().sum().sum() == 0, "Unexpected missing values found!"
    assert (df["amount_pkr"] > 0).all(), "All transaction amounts must be positive"
    assert df["is_fraud"].isin([0, 1]).all(), "is_fraud must be binary (0/1)"

    fraud_rate = df["is_fraud"].mean()
    assert 0.01 <= fraud_rate <= 0.03, (
        f"Fraud rate {fraud_rate:.4f} is outside the required [0.01, 0.03] range"
    )
    print("All EDA data-quality assertions PASSED.")


def generate_eda_plots(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> None:
    """Create and save 4 captioned EDA figures in Obsidian + Teal + Coral."""
    output_dir.mkdir(parents=True, exist_ok=True)
    apply_dark_theme()

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["label"] = df["is_fraud"].map({0: "Legitimate", 1: "Fraud"})

    # Plot 1: Class Distribution
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    counts = df["label"].value_counts()
    colors = [TEAL_MAIN, CORAL_ACCENT]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.52, edgecolor="none")
    for bar, val in zip(bars, counts.values):
        pct = (val / len(df)) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + len(df) * 0.02,
            f"{val:,} ({pct:.2f}%)",
            ha="center",
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
    ax.set_title("Figure 1: Class Distribution (Legitimate vs Fraud)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Transactions")
    ax.set_xlabel("Transaction Class")
    ax.set_ylim(0, len(df) * 1.15)
    plt.tight_layout()
    fig.savefig(output_dir / "01_class_distribution.png", dpi=200)
    plt.close(fig)

    # Plot 2: Transaction Amount Boxplot (Log Scale)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sns.boxplot(
        data=df,
        x="label",
        y="amount_pkr",
        hue="label",
        palette={"Legitimate": TEAL_MAIN, "Fraud": CORAL_ACCENT},
        legend=False,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_title("Figure 2: Transaction Amount (PKR, Log Scale) by Class", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Transaction Class")
    ax.set_ylabel("Amount (PKR, log scale)")
    plt.tight_layout()
    fig.savefig(output_dir / "02_amount_boxplot.png", dpi=200)
    plt.close(fig)

    # Plot 3: Fraud Rate by Hour of Day
    hourly = df.groupby("hour")["is_fraud"].mean() * 100
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.plot(hourly.index, hourly.values, marker="o", color=CORAL_ACCENT, linewidth=2.5, markersize=6)
    ax.fill_between(hourly.index, hourly.values, color=CORAL_ACCENT, alpha=0.14)
    ax.axvspan(0, 4, color=TEAL_MAIN, alpha=0.22, label="Night Window (00:00–04:59)")
    ax.set_xticks(range(0, 24))
    ax.set_title("Figure 3: Fraud Rate (%) by Hour of Day", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Hour of Day (24h)")
    ax.set_ylabel("Fraud Rate (%)")
    ax.legend(facecolor=SURFACE_DARK, edgecolor=GRID_COLOR)
    plt.tight_layout()
    fig.savefig(output_dir / "03_fraud_by_hour.png", dpi=200)
    plt.close(fig)

    # Plot 4: Fraud Rate by Channel & New-Device Flag
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    channel_rate = df.groupby("channel")["is_fraud"].mean().sort_values(ascending=False) * 100
    axes[0].bar(channel_rate.index, channel_rate.values, color=TEAL_MAIN, width=0.55)
    axes[0].set_title("Figure 4a: Fraud Rate (%) by Channel", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Fraud Rate (%)")
    axes[0].tick_params(axis="x", rotation=18)

    device_rate = df.groupby("is_new_device")["is_fraud"].mean() * 100
    axes[1].bar(
        ["Existing Device", "New Device"],
        device_rate.values,
        color=[TEAL_MAIN, CORAL_ACCENT],
        width=0.5,
    )
    axes[1].set_title("Figure 4b: Fraud Rate (%) by New-Device Flag", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Fraud Rate (%)")

    plt.suptitle("Figure 4: Fraud Rate Breakdown by Channel & Device Status", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / "04_fraud_by_channel_device.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved 4 styled EDA plots to: {output_dir}")


def export_html_report(df: pd.DataFrame, output_path: Path = HTML_REPORT_PATH) -> None:
    """Generate a modern Obsidian + Teal + Coral HTML EDA summary page."""
    total_rows = len(df)
    total_customers = df["customer_id"].nunique()
    fraud_count = int(df["is_fraud"].sum())
    fraud_rate = df["is_fraud"].mean() * 100
    missing_count = int(df.isnull().sum().sum())

    pattern_rows = "".join(
        f"<tr><td>{pat}</td><td>{cnt:,}</td><td>{(cnt / total_rows) * 100:.2f}%</td></tr>"
        for pat, cnt in df["fraud_pattern"].value_counts().items()
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="description" content="DS-505 Mobile Wallet Fraud Detection EDA Summary Report">
  <title>DS-505 | EDA Summary Report</title>
  <style>
    :root {{
      --bg: {BG_OBSIDIAN};
      --surface: {SURFACE_DARK};
      --teal: {TEAL_MAIN};
      --coral: {CORAL_ACCENT};
      --text: {TEXT_PRIMARY};
      --muted: {TEXT_MUTED};
      --border: {GRID_COLOR};
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 2rem 1.25rem;
      line-height: 1.5;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; }}
    header {{
      border-left: 5px solid var(--coral);
      padding-left: 1rem;
      margin-bottom: 2rem;
    }}
    header h1 {{ font-size: 1.8rem; margin-bottom: 0.25rem; }}
    header p {{ color: var(--muted); font-size: 0.95rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 1rem;
      margin-bottom: 2rem;
    }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 3px solid var(--teal);
      border-radius: 10px;
      padding: 1.15rem;
      transition: transform 0.2s ease, border-color 0.2s ease;
    }}
    .kpi:hover {{ transform: translateY(-3px); border-top-color: var(--coral); }}
    .kpi.alert {{ border-top-color: var(--coral); }}
    .kpi .label {{ color: var(--muted); font-size: 0.85rem; text-transform: uppercase; }}
    .kpi .value {{ font-size: 1.6rem; font-weight: 700; margin-top: 0.35rem; }}
    .plots-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 1.25rem;
      margin-bottom: 2rem;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem;
    }}
    .card img {{ width: 100%; border-radius: 8px; display: block; }}
    .card figcaption {{ color: var(--muted); font-size: 0.85rem; margin-top: 0.6rem; text-align: center; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
    th, td {{ padding: 0.7rem 0.9rem; text-align: left; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--teal); font-size: 0.85rem; text-transform: uppercase; }}
    @media (max-width: 600px) {{
      .plots-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Mobile Wallet Fraud Detection — EDA Summary</h1>
      <p>DS-505 Data Mining | MNS University of Agriculture, Multan | Theme: Obsidian + Teal + Coral</p>
    </header>
    <section class="kpi-grid">
      <div class="kpi"><div class="label">Total Transactions</div><div class="value">{total_rows:,}</div></div>
      <div class="kpi"><div class="label">Unique Customers</div><div class="value">{total_customers:,}</div></div>
      <div class="kpi alert"><div class="label">Fraud Cases</div><div class="value">{fraud_count:,} ({fraud_rate:.2f}%)</div></div>
      <div class="kpi"><div class="label">Missing Values</div><div class="value">{missing_count}</div></div>
    </section>
    <section class="plots-grid">
      <figure class="card">
        <img src="figures/01_class_distribution.png" alt="Class distribution bar chart comparing legitimate and fraud transactions">
        <figcaption>Class balance confirming fraud rate strictly between 1% and 3%.</figcaption>
      </figure>
      <figure class="card">
        <img src="figures/02_amount_boxplot.png" alt="Transaction amount boxplot on log scale by fraud status">
        <figcaption>Fraudulent transfers exhibit higher median amounts and extreme outliers.</figcaption>
      </figure>
      <figure class="card">
        <img src="figures/03_fraud_by_hour.png" alt="Line chart of fraud rate percentage by hour of day">
        <figcaption>Night-time hours (00:00–04:59) show an elevated fraud spike.</figcaption>
      </figure>
      <figure class="card">
        <img src="figures/04_fraud_by_channel_device.png" alt="Fraud rate breakdown by channel and new device flag">
        <figcaption>New-device logins carry a significantly higher fraud risk.</figcaption>
      </figure>
    </section>
    <section class="card">
      <h2 style="font-size: 1.15rem; margin-bottom: 0.5rem;">Fraud Pattern Breakdown</h2>
      <table>
        <thead><tr><th>Pattern</th><th>Count</th><th>Share</th></tr></thead>
        <tbody>{pattern_rows}</tbody>
      </table>
    </section>
  </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    print(f"Saved styled HTML EDA report to: {output_path}")


def main() -> None:
    """Load synthetic dataset, run assertions, save dark-theme plots & HTML report."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run src/generator.py first."
        )
    df = pd.read_csv(DATA_PATH)
    run_data_assertions(df)
    generate_eda_plots(df)
    export_html_report(df)


if __name__ == "__main__":
    main()
