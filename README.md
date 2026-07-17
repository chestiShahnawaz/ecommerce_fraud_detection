# 🛡️ End-to-End E-Commerce Fraud Detection Engine

An enterprise-grade, production-quality Machine Learning and Data Engineering pipeline built to detect fraudulent purchase anomalies in high-throughput transactional ledgers. 

## 📊 Business Performance Summary
Instead of relying on misleading baseline accuracy, this system optimizes for the **F1-Score** using a stratified validation framework to balance financial loss against customer checkout friction.

* **Data Volume:** 25,000 simulated production transactions
* **Class Imbalance:** Extreme 98% Legitimate / 2% Fraudulent split
* **Champion Model:** Hyperparameter-tuned XGBoost (Optimized via Stratified 3-Fold CV)
* **Key Visualizations:** Diagnostic plots tracking transaction deviation ratios and velocity metrics are automatically exported to `reports/feature_distributions.png`.

---

## 🏗️ Architecture & Directory Layout
The project isolates analytical data layers, modular transformation configurations, and model tracking hooks into a professional package structure:

```text
ecommerce_fraud_detection/
│
├── data/               # Hidden from version control. Stores local DuckDB instances.
├── notebooks/          # For exploratory data analysis (EDA) and prototyping ONLY.
├── sql/                # Pure analytical SQL scripts for features & aggregations.
├── src/                # Production-grade Python modules (Preprocessing, Training, Tuning).
├── models/             # Serialized model artifacts, payloads, and feature schemas.
├── reports/            # Exported performance summary matrices and diagnostic plots.
└── README.md           # Engineering overview and setup instructions.
