# Target File: src/tune_champion.py
import os
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, f1_score

def optimize_and_serialize_champion():
    """
    Executes a stratified cross-validated grid search over the XGBoost architecture
    to isolate optimal parameters, evaluates on the test partition, and serializes the final artifact.
    """
    from src.build_dataset import execute_extraction_pipeline
    from src.preprocess import prepare_data_pipeline
    
    # 1. Pipeline Data Preparation
    df_raw = execute_extraction_pipeline(db_path="data/production.db", sql_script_path="sql/extract_features.sql")
    X_train, X_test, y_train, y_test = prepare_data_pipeline(df_raw)
    
    print("\n--- INITIATING STRATIFIED HYPERPARAMETER OPTIMIZATION ---")
    
    # Initialize the base estimator skeleton with our calculated class weight rule
    base_xgb = XGBClassifier(scale_pos_weight=49, random_state=42, eval_metric="logloss")
    
    # Define the parameter search space grid
    param_grid = {
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1],
        'n_estimators': [50, 100]
    }
    
    # Configure a 3-Fold Stratified CV engine to maintain class distribution sanity
    cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    # Initialize the Grid Search worker targeting F1-Score optimization
    grid_search = GridSearchCV(
        estimator=base_xgb,
        param_grid=param_grid,
        cv=cv_strategy,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    print("Executing parameter space traversal sweep across parallel CPU cores...")
    grid_search.fit(X_train, y_train)
    
    print(f"\nOptimization search complete. Best parameters found: {grid_search.best_params_}")
    print(f"Best Training CV F1-Score: {grid_search.best_score_:.4f}")
    
    # Extract the optimal fitted champion model object
    champion_model = grid_search.best_estimator_
    
    # 2. Final Evaluation on Holdout Set
    y_pred = champion_model.predict(X_test)
    final_f1 = f1_score(y_test, y_pred)
    
    print("\n================ FINAL PRODUCTION CHAMPION EVALUATION ================")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraudulent"]))
    print("======================================================================")
    
    # 3. Secure Production Serialization
    os.makedirs("models", exist_ok=True)
    output_path = "models/production_fraud_model.joblib"
    
    # Save the standalone model along with the feature column alignment schema names
    model_payload = {
        "model_object": champion_model,
        "feature_names": list(X_train.columns)
    }
    
    joblib.dump(model_payload, output_path)
    print(f"Production model artifact package safely serialized to: {output_path}")

if __name__ == "__main__":
    optimize_and_serialize_champion()