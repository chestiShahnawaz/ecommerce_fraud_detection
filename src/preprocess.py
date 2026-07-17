# Target File: src/preprocess.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def prepare_data_pipeline(df, target_column='is_fraud', random_state=42):
    """
    Executes a production-safe data split and transformation pipeline.
    Guarantees zero data leakage from test partition into training space.
    """
    print("Initiating data preprocessing pipeline...")
    
    # Drop raw database identifiers that have no generalizable predictive value
    features_to_drop = ['transaction_id', 'user_id', 'timestamp', target_column]
    X = df.drop(columns=[col for col in features_to_drop if col in df.columns])
    y = df[target_column]
    
    # 1. Handle Categorical Features via One-Hot Encoding safely
    # In production, we explicitly handle strings to avoid dummy variable traps
    categorical_cols = ['device_type', 'country']
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=int)
    
    print(f"Features structural shape after one-hot encoding: {X.shape}")
    
    # 2. Production Split: Stratified sampling ensures both sets maintain the 2% fraud ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.20, 
        stratify=y, 
        random_state=random_state
    )
    
    print(f"Training partition shape: {X_train.shape} | Test partition shape: {X_test.shape}")
    print(f"Training fraud baseline ratio: {y_train.mean()*100:.2f}%")
    print(f"Testing fraud baseline ratio:  {y_test.mean()*100:.2f}%")
    
    # 3. Scale Continuous Numeric Features safely to prevent data leakage
    # We fit the scaler ONLY on training data, and transform the test data with it
    scaler = StandardScaler()
    
    continuous_cols = ['amount', 'amount_to_historical_ratio', 'seconds_since_last_tx', 'account_age_seconds']
    
    # Transform in-place to preserve dataframe architecture
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[continuous_cols] = scaler.fit_transform(X_train[continuous_cols])
    X_test_scaled[continuous_cols] = scaler.transform(X_test[continuous_cols])
    
    print("Numeric feature arrays scaled using training partition baseline parameters.")
    
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    from src.build_dataset import execute_extraction_pipeline
    # Local pipe integration test
    df_raw = execute_extraction_pipeline(db_path="data/production.db", sql_script_path="sql/extract_features.sql")
    X_train, X_test, y_train, y_test = prepare_data_pipeline(df_raw)