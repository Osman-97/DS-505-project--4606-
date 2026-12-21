"""Interactive Streamlit Dashboard for Mobile Wallet Fraud Detection.

Level 2 Option A deliverable for DS-505 Data Mining (MNSUA Multan).
Styled with the Obsidian + Teal + Coral (60-30-10) palette, smooth CSS
micro-interactions, multi-page navigation, batch CSV scoring, single
transaction evaluation, analytics charts, and ethics/privacy documentation.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.pipeline import add_time_and_ratio_features
from src.rules import RULES_TABLE, make_decision


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_fraud_model.joblib"
SAMPLE_DATA_PATH = PROJECT_ROOT / "data" / "sample_transactions.csv"
MODEL_RESULTS_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# 60-30-10 Palette
BG_OBSIDIAN = "#121417"
SURFACE_DARK = "#1B1F24"
TEAL_MAIN = "#0E7C7B"
CORAL_ACCENT = "#FF5A5F"
AMBER_WARN = "#F2A900"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
BORDER_COLOR = "#2A3038"

st.set_page_config(
    page_title="DS-505 | Mobile Wallet Fraud Shield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Inject Obsidian + Teal + Coral theme with micro-interactions."""
    st.markdown(
        f"""
        <style>
        @keyframes pageSilk {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        .stApp {{
            background-color: {BG_OBSIDIAN};
            color: {TEXT_PRIMARY};
            animation: pageSilk 0.45s ease-out;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #0D1013;
            border-right: 1px solid {BORDER_COLOR};
        }}
        .hero-box {{
            background: linear-gradient(135deg, {SURFACE_DARK} 0%, #102A2E 100%);
            border: 1px solid {TEAL_MAIN};
            border-left: 5px solid {CORAL_ACCENT};
            border-radius: 14px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.5rem;
        }}
        .kpi-card {{
            background-color: {SURFACE_DARK};
            border: 1px solid {BORDER_COLOR};
            border-top: 3px solid {TEAL_MAIN};
            border-radius: 12px;
            padding: 1rem 1.2rem;
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        }}
        .kpi-card:hover {{
            transform: translateY(-4px);
            border-top-color: {CORAL_ACCENT};
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.4);
        }}
        .kpi-label {{
            color: {TEXT_MUTED};
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .kpi-value {{
            color: {TEXT_PRIMARY};
            font-size: 1.65rem;
            font-weight: 700;
            margin-top: 0.25rem;
        }}
        .badge-approve {{
            background: rgba(14, 124, 123, 0.22);
            color: #4FD1C5;
            border: 1px solid {TEAL_MAIN};
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            display: inline-block;
        }}
        .badge-review {{
            background: rgba(242, 169, 0, 0.18);
            color: {AMBER_WARN};
            border: 1px solid {AMBER_WARN};
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            display: inline-block;
        }}
        .badge-block {{
            background: rgba(255, 90, 95, 0.20);
            color: {CORAL_ACCENT};
            border: 1px solid {CORAL_ACCENT};
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            display: inline-block;
        }}
        div.stButton > button {{
            background-color: {TEAL_MAIN};
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            padding: 0.55rem 1.2rem;
            font-weight: 600;
            transition: transform 0.18s ease, background-color 0.2s ease;
        }}
        div.stButton > button:hover {{
            background-color: {CORAL_ACCENT};
            transform: scale(1.03);
        }}
        .footer-note {{
            color: {TEXT_MUTED};
            font-size: 0.8rem;
            text-align: center;
            margin-top: 2.5rem;
            padding-top: 1rem;
            border-top: 1px solid {BORDER_COLOR};
        }}
        @media (max-width: 768px) {{
            .kpi-value {{ font-size: 1.3rem; }}
            .hero-box {{ padding: 1rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model() -> Any:
    """Load the trained scikit-learn pipeline once and cache it."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def score_single_row(model: Any, tx_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Score a single transaction dictionary and return score, decision, reason."""
    df_row = pd.DataFrame([tx_dict])
    df_fe = add_time_and_ratio_features(df_row)
    prob = float(model.predict_proba(df_fe)[:, 1][0])
    decision, reason = make_decision(prob, df_fe.iloc[0].to_dict())
    return {"fraud_score": prob, "decision": decision, "reason": reason}


def render_decision_badge(decision: str) -> str:
    """Return HTML pill badge styled for Approve, Review, or Block."""
    cls_map = {
        "Approve": "badge-approve",
        "Review": "badge-review",
        "Block": "badge-block",
    }
    return f'<span class="{cls_map.get(decision, "badge-review")}">{decision.upper()}</span>'


def main() -> None:
    """Render the multi-page Mobile Wallet Fraud Detection dashboard."""
    inject_custom_css()
    model = load_model()

    st.sidebar.markdown("## 🛡️ Fraud Shield")
    st.sidebar.caption("DS-505 Data Mining | MNSUA Multan")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Single Transaction Scorer",
            "Batch CSV Analytics",
            "Model & Rules Hub",
            "Ethics, Privacy & Terms",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.info("100% Synthetic Mobile Wallet Data. Zero real PII or card records.")

    if model is None:
        st.error(
            f"Trained model not found at `{MODEL_PATH}`. Please run `python -m src.train` first."
        )
        return

    # ------------------------------------------------------------------
    # PAGE 1: Single Transaction Scorer (Above-the-fold CTA)
    # ------------------------------------------------------------------
    if page == "Single Transaction Scorer":
        st.markdown(
            """
            <div class="hero-box">
                <h1 style="margin:0; font-size:1.85rem;">Mobile Wallet Fraud & Risk Scoring</h1>
                <p style="margin:0.4rem 0 0; color:#94A3B8;">
                    Real-time ML probability scoring combined with 7 domain business rules for
                    <strong>Approve / Review / Block</strong> decisions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            amount_pkr = st.number_input("Amount (PKR)", min_value=1.0, value=18500.0, step=500.0)
            customer_avg = st.number_input("Customer Avg Amount (PKR)", min_value=1.0, value=3500.0, step=250.0)
            tx_count_10m = st.slider("Transactions in Last 10 Min", 1, 15, 2)
            hour = st.slider("Hour of Day (0–23)", 0, 23, 2)
        with col2:
            failed_pins = st.slider("Failed PIN Attempts", 0, 5, 0)
            account_age_days = st.number_input("Account Age (Days)", min_value=1, value=180)
            tx_type = st.selectbox("Transaction Type", ["P2P", "Merchant", "Bill Payment", "Cash Out"])
            channel = st.selectbox("Channel", ["Android App", "iOS App", "USSD", "Web Portal"])
        with col3:
            device_type = st.selectbox("Device Type", ["Android", "iOS", "Web"])
            city = st.selectbox("City", ["Multan", "Lahore", "Karachi", "Islamabad", "Faisalabad"])
            segment = st.selectbox("Customer Segment", ["Retail", "Student", "Merchant", "Salaried"])
            is_new_device = st.checkbox("New Device Login", value=True)
            is_new_recipient = st.checkbox("New Recipient", value=True)
            is_international = st.checkbox("International Transfer", value=False)

        if st.button("⚡ Evaluate Transaction Risk", use_container_width=True):
            with st.spinner("Running ML pipeline & 7 business rules..."):
                tx_dict = {
                    "timestamp": f"2026-06-15 {hour:02d}:15:00",
                    "amount_pkr": amount_pkr,
                    "customer_avg_amount": customer_avg,
                    "account_age_days": account_age_days,
                    "tx_count_10m": tx_count_10m,
                    "failed_pin_attempts": failed_pins,
                    "transaction_type": tx_type,
                    "channel": channel,
                    "device_type": device_type,
                    "city": city,
                    "customer_segment": segment,
                    "is_new_device": is_new_device,
                    "is_new_recipient": is_new_recipient,
                    "is_international": is_international,
                }
                result = score_single_row(model, tx_dict)

            st.markdown("---")
            m1, m2, m3 = st.columns([1, 1, 2])
            with m1:
                st.markdown(
                    f"""<div class="kpi-card">
                        <div class="kpi-label">ML Fraud Score</div>
                        <div class="kpi-value">{result['fraud_score']:.4f}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    f"""<div class="kpi-card">
                        <div class="kpi-label">Final Decision</div>
                        <div style="margin-top:0.55rem;">{render_decision_badge(result['decision'])}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    f"""<div class="kpi-card">
                        <div class="kpi-label">Decision Explanation</div>
                        <div style="margin-top:0.4rem; color:{TEXT_PRIMARY}; font-size:0.95rem;">
                            {result['reason']}
                        </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

    # ------------------------------------------------------------------
    # PAGE 2: Batch CSV Upload & Analytics
    # ------------------------------------------------------------------
    elif page == "Batch CSV Analytics":
        st.title("Batch CSV Scoring & Analytics")
        st.caption("Upload a CSV matching the synthetic schema or preview the sample dataset.")

        uploaded = st.file_uploader("Upload Transactions CSV", type=["csv"])
        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
        elif SAMPLE_DATA_PATH.exists():
            df_in = pd.read_csv(SAMPLE_DATA_PATH)
            st.info(f"Loaded sample dataset: `{SAMPLE_DATA_PATH.name}` ({len(df_in):,} rows)")
        else:
            st.warning("No CSV uploaded and sample dataset not found.")
            return

        with st.spinner("Scoring transactions..."):
            df_fe = add_time_and_ratio_features(df_in)
            scores = model.predict_proba(df_fe)[:, 1]
            decisions, reasons = [], []
            for idx, row in df_fe.iterrows():
                dec, rsn = make_decision(float(scores[idx]), row.to_dict())
                decisions.append(dec)
                reasons.append(rsn)
            df_out = df_in.copy()
            df_out["fraud_score"] = scores.round(4)
            df_out["decision"] = decisions
            df_out["reason"] = reasons

        k1, k2, k3, k4 = st.columns(4)
        for col, label, val in [
            (k1, "Total Scored", f"{len(df_out):,}"),
            (k2, "Approved", f"{(df_out['decision'] == 'Approve').sum():,}"),
            (k3, "Review", f"{(df_out['decision'] == 'Review').sum():,}"),
            (k4, "Blocked", f"{(df_out['decision'] == 'Block').sum():,}"),
        ]:
            col.markdown(
                f"""<div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{val}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("### Visual Breakdown")
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            fig.patch.set_facecolor(BG_OBSIDIAN)
            ax.set_facecolor(SURFACE_DARK)
            counts = df_out["decision"].value_counts()
            color_map = {"Approve": TEAL_MAIN, "Review": AMBER_WARN, "Block": CORAL_ACCENT}
            ax.bar(counts.index, counts.values, color=[color_map.get(i, TEAL_MAIN) for i in counts.index])
            ax.set_title("Decision Distribution", color=TEXT_PRIMARY, fontweight="bold")
            ax.tick_params(colors=TEXT_MUTED)
            st.pyplot(fig)
            plt.close(fig)

        with c2:
            df_plot = df_out.copy()
            df_plot["hour"] = pd.to_datetime(df_plot["timestamp"], errors="coerce").dt.hour.fillna(12)
            flagged_hourly = df_plot.groupby("hour").apply(
                lambda g: (g["decision"].isin(["Review", "Block"]).mean() * 100)
            )
            fig, ax = plt.subplots(figsize=(6, 4))
            fig.patch.set_facecolor(BG_OBSIDIAN)
            ax.set_facecolor(SURFACE_DARK)
            ax.plot(flagged_hourly.index, flagged_hourly.values, color=CORAL_ACCENT, marker="o", linewidth=2)
            ax.set_title("Flagged Rate (%) by Hour of Day", color=TEXT_PRIMARY, fontweight="bold")
            ax.set_xlabel("Hour (0–23)", color=TEXT_MUTED)
            ax.tick_params(colors=TEXT_MUTED)
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("### Scored Transactions Preview")
        st.dataframe(df_out.head(50), use_container_width=True)
        st.download_button(
            "⬇️ Download Scored CSV",
            data=df_out.to_csv(index=False).encode("utf-8"),
            file_name="scored_transactions.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # PAGE 3: Model & Rules Hub
    # ------------------------------------------------------------------
    elif page == "Model & Rules Hub":
        st.title("Model Performance & Business Rules Hub")
        if MODEL_RESULTS_PATH.exists():
            st.subheader("Held-Out Test Set Metrics")
            st.dataframe(pd.read_csv(MODEL_RESULTS_PATH), use_container_width=True)
        st.subheader("7 Coded Business Rules")
        st.dataframe(pd.DataFrame(RULES_TABLE), use_container_width=True)

        cm_path = FIGURES_DIR / "06_confusion_matrix_best.png"
        if cm_path.exists():
            st.subheader("Best Model Confusion Matrix")
            st.image(str(cm_path), caption="Confusion Matrix on Held-Out Test Set", use_container_width=True)

    # ------------------------------------------------------------------
    # PAGE 4: Ethics, Privacy & Terms
    # ------------------------------------------------------------------
    else:
        st.title("Ethics, Privacy Policy & Project Terms")
        st.markdown(
            """
            **1. Synthetic Data & Privacy Policy**
            - All Mobile Wallet transactions used in this project are **100% synthetically generated** (`src/generator.py`, `seed=42`).
            - Zero real customer, bank account, CNIC, or card information is collected or stored.

            **2. Harm of False Positives & Fairness**
            - Blocking legitimate customers (*False Positives*) causes inconvenience, trust loss, and missed urgent payments.
            - To reduce unnecessary blocking, transactions with moderate risk are routed to **Review** instead of immediate **Block**, and every flag includes a human-readable explanation.

            **3. Limitations**
            - Synthetic patterns approximate real-world fraud but cannot capture every evolving adversary tactic.
            - Real-world deployment requires continuous drift monitoring and periodic retraining.

            **4. Academic Contact & Attribution**
            - Course: **DS-505 Data Mining** | MNS University of Agriculture, Multan.
            """
        )

    st.markdown(
        '<div class="footer-note">DS-505 Fraud Detection System • Obsidian + Teal + Coral Theme • 100% Synthetic Data</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()