# Target File: src/train_baseline.py
import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

def train_and_evaluate_baseline():
    """
    Ingests preprocessed features, trains a baseline Logistic Regression model,
    and runs a production-standard performance analysis.
    """
    # 1. Pipeline Ingestion using our package structure
    from src.build_dataset import execute_extraction_pipeline
    from src.preprocess import prepare_data_pipeline
    
    df_raw = execute_extraction_pipeline(db_path="data/production.db", sql_script_path="sql/extract_features.sql")
    X_train, X_test, y_train, y_test = prepare_data_pipeline(df_raw)
    
    print("\n--- TRAINING BASELINE MODEL ---")
    
    # Initialize Logistic Regression with balanced weights to handle the 2% fraud imbalance
    model = LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)
    
    # Fit the linear model parameters on the training slice
    model.fit(X_train, y_train)
    
    # Generate point predictions and probability vectors
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # 2. Production Evaluation Suite
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n================ BASELINE PERFORMANCE REPORT ================")
    print(f"Accuracy:  {accuracy:.4f} (Caution: Misleading on imbalanced sets)")
    print(f"Precision: {precision:.4f} (When we flag fraud, how often are we right?)")
    print(f"Recall:    {recall:.4f} (What percentage of actual fraud did we catch?)")
    print(f"F1-Score:  {f1:.4f} (Harmonic mean of Precision and Recall)")
    print(f"ROC-AUC:   {roc_auc:.4f} (Model's overall discriminative power)")
    print("=============================================================")
    print(f"Confusion Matrix:\n{cm}")
    
    # 3. Artifact Serialization
    os.makedirs("models", exist_ok=True)
    model_output_path = "models/baseline_logistic_regression.joblib"
    joblib.dump(model, model_output_path)
    print(f"\nSerialized baseline model artifact successfully saved to: {model_output_path}")

if __name__ == "__main__":
    train_and_evaluate_baseline()