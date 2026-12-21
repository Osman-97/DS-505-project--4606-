# DS-505 Mobile Wallet Fraud & Suspicious Transaction Detection System

![Python](https://img.shields.io/badge/Python-3.12%2B-0E7C7B?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-FF5A5F?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-121417?style=flat-square)
![Tests](https://img.shields.io/badge/pytest-7%20Passed-0E7C7B?style=flat-square)

An end-to-end, reproducible, and leakage-free **Fraud and Suspicious Transaction Detection System** built for **Scenario 1: Mobile Wallet App** (**Level 2 Option A: Interactive Streamlit Dashboard**) as part of **DS-505 Data Mining** at **MNS University of Agriculture, Multan**.

- **Git Repository:** `https://github.com/Osman-97/DS-505-project-4606-`
- **Final Commit Hash:** `6eb23fe`
- **Course:** DS-505 Data Mining (Semester Project)
- **Student:** Osman (Roll No: 4606)
- **Design Palette (60-30-10):** Obsidian (`#121417`) • Deep Teal (`#0E7C7B`) • Coral Red (`#FF5A5F`)

---

## Project Structure

```text
DS-505-project-4606-/
├── app/
│   └── streamlit_app.py          # Level 2 Option A multi-page Streamlit dashboard
├── data/
│   └── sample_transactions.csv   # Small sample (500 rows) for testing & demo
├── models/
│   └── best_fraud_model.joblib   # Saved Random Forest (Balanced) pipeline
├── notebooks/
│   └── 01_ds505_walkthrough.ipynb # Reproducible walkthrough (Restart & Run All)
├── reports/
│   ├── eda_summary.html          # Dark-theme HTML EDA summary report
│   ├── model_comparison.csv      # Held-out test metrics across 5 models
│   ├── scored_transactions.csv   # Sample batch CLI output
│   └── figures/                  # 6 high-resolution dark-theme plots
├── src/
│   ├── generator.py              # Seeded synthetic dataset generator (25,000 rows)
│   ├── eda.py                    # Data assertions, styled plots & HTML summary
│   ├── pipeline.py               # Leakage-free scikit-learn ColumnTransformer
│   ├── train.py                  # Model training, imbalance handling & evaluation
│   ├── rules.py                  # 7 business rules & cost-based decision engine
│   └── predict.py                # CLI batch transaction scoring script
├── tests/
│   └── test_system.py            # 7 pytest unit tests
├── .gitignore
├── requirements.txt
└── README.md