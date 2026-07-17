# End-to-End E-Commerce Fraud Detection Engine

An enterprise-grade Machine Learning and Data Engineering pipeline built to detect fraudulent purchase anomalies in high-throughput transactional ledgers.

## 🏗️ Architecture & Directory Layout
The project isolates analytical data layers, modular transformation configurations, and model tracking hooks into a professional package structure:
* `data/` - Embedded analytical database files (Untracked by version control).
* `sql/` - Bounded analytical window aggregates and extraction queries.
* `src/` - Production-ready preprocessing, pipeline, and modeling modules.
* `models/` - Serialized predictive model artifacts and feature schemas.
* `reports/` - Performance matrix logs and statistical visuals.

## 🚀 Execution Instructions
1. Initialize the relational mock database schemas:
   ```bash
   python src/initialize_db.py
