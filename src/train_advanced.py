# Target File: src/train_advanced.py
import os
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

def evaluate_model_suite():
    """
    Ingests preprocessed features and executes a parallel training loop across
    Decision Tree, Random Forest, and XGBoost architectures, computing a standardized comparison matrix.
    """
    from src.build_dataset import execute_extraction_pipeline
    from src.preprocess import prepare_data_pipeline
    
    # Ingest data splits cleanly via central pipeline
    df_raw = execute_extraction_pipeline(db_path="data/production.db", sql_script_path="sql/extract_features.sql")
    X_train, X_test, y_train, y_test = prepare_data_pipeline(df_raw)
    
    # Define our algorithmic candidates
    # To handle class imbalance: Sklearn uses class_weight, XGBoost uses scale_pos_weight
    # Baseline fraud distribution is roughly 1:49, so we scale minority penalty by ~49x
    models = {
        "Decision_Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42, max_depth=6),
        "Random_Forest": RandomForestClassifier(class_weight="balanced", random_state=42, n_estimators=100, max_depth=8, n_jobs=-1),
        "XGBoost": XGBClassifier(scale_pos_weight=49, random_state=42, eval_metric="logloss", n_estimators=100, max_depth=5, learning_rate=0.1)
    }
    
    performance_records = []
    
    print("\n--- INITIATING ADVANCED TREE EVALUATION SUITE ---")
    for name, model in models.items():
        print(f"Training model archetype: {name}...")
        
        # Fit model architectures strictly on training arrays
        model.fit(X_train, y_train)
        
        # Generate prediction metrics
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Capture metrics
        metrics = {
            "Model": name,
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob)
        }
        performance_records.append(metrics)
        
    # Convert array dictionaries into a structured analytical dataframe matrix
    df_results = pd.DataFrame(performance_records)
    print("\n=================== ADVANCED MODEL RUN COMPARISON MATRIX ===================")
    print(df_results.to_string(index=False))
    print("============================================================================")
    
    # Export results manifest to disk
    os.makedirs("reports", exist_ok=True)
    df_results.to_csv("reports/model_comparison_matrix.csv", index=False)
    print("Metrics comparison matrix cleanly exported to: reports/model_comparison_matrix.csv")

if __name__ == "__main__":
    evaluate_model_suite()