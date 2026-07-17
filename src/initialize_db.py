import os
import duckdb
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_mock_data(db_path="data/production.db"):
    """
    Generates realistic, production-scale relational tables for fraud analysis
    and populates a local DuckDB instance.
    """
    print("Initializing local analytical database engine...")
    
    # Ensure the target directory exists
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    
    # Establish connection to localized embedded DuckDB
    conn = duckdb.connect(db_path)
    
    # Seed for reproducibility
    np.random.seed(42)
    num_users = 1000
    num_transactions = 25000
    
    print("Generating relational table structures...")
    
    # 1. Generate User Dimension Data
    user_ids = [f"USR_{i:04d}" for i in range(1, num_users + 1)]
    signup_dates = [datetime(2025, 1, 1) + timedelta(days=int(np.random.randint(0, 180))) for _ in range(num_users)]
    countries = np.random.choice(['US', 'CA', 'GB', 'DE', 'IN', 'AU'], size=num_users, p=[0.4, 0.1, 0.15, 0.1, 0.15, 0.1])
    
    df_users = pd.DataFrame({
        'user_id': user_ids,
        'signup_date': signup_dates,
        'country': countries,
        'risk_score_historical': np.random.uniform(0.0, 0.3, size=num_users) # baseline risk
    })
    
    # 2. Generate Transaction Fact Data
    tx_ids = [f"TX_{i:06d}" for i in range(1, num_transactions + 1)]
    tx_users = np.random.choice(user_ids, size=num_transactions)
    
    # Create base timeline over a 6-month operation window
    start_date = datetime(2025, 6, 1)
    tx_timestamps = [start_date + timedelta(minutes=int(np.random.randint(0, 262800))) for _ in range(num_transactions)]
    tx_amounts = np.round(np.random.exponential(scale=75.0, size=num_transactions) + 5.0, 2)
    device_types = np.random.choice(['desktop', 'mobile', 'tablet'], size=num_transactions, p=[0.5, 0.4, 0.1])
    
    df_tx = pd.DataFrame({
        'transaction_id': tx_ids,
        'user_id': tx_users,
        'timestamp': tx_timestamps,
        'amount': tx_amounts,
        'device_type': device_types
    })
    
    # Inject synthetic fraud anomalies (velocity and high-amount deviations)
    # Target roughly a ~2% baseline fraud distribution matching real-world conditions
    fraud_labels = np.zeros(num_transactions, dtype=int)
    fraud_indices = np.random.choice(num_transactions, size=int(num_transactions * 0.02), replace=False)
    fraud_labels[fraud_indices] = 1
    
    # Force fraud transactions to exhibit suspicious patterns
    df_tx['is_fraud'] = fraud_labels
    df_tx.loc[df_tx['is_fraud'] == 1, 'amount'] = np.round(df_tx.loc[df_tx['is_fraud'] == 1, 'amount'] * np.random.uniform(3, 8), 2)
    
    # 3. Generate IP/Device Blacklist Table
    # Real companies cross-reference incoming sessions with historical malicious entities
    blacklisted_ips = [f"192.168.1.{np.random.randint(1, 255)}" for _ in range(50)]
    df_blacklist = pd.DataFrame({
        'blacklisted_ip': blacklisted_ips,
        'added_at': [datetime(2025, 1, 1) + timedelta(days=i) for i in range(50)]
    })
    
    # Assign IPs to transactions randomly, mapping blacklisted IPs disproportionately to fraud
    all_ips = [f"192.168.1.{np.random.randint(1, 255)}" for _ in range(500)] + blacklisted_ips
    df_tx['ip_address'] = np.where(
        df_tx['is_fraud'] == 1,
        np.random.choice(blacklisted_ips, size=num_transactions),
        np.random.choice(all_ips, size=num_transactions)
    )
    
    # Register dataframes directly into DuckDB as physical database tables
    conn.execute("CREATE OR REPLACE TABLE users AS SELECT * FROM df_users")
    conn.execute("CREATE OR REPLACE TABLE transactions AS SELECT * FROM df_tx")
    conn.execute("CREATE OR REPLACE TABLE blacklist AS SELECT * FROM df_blacklist")
    
    print(f"Successfully populated database. Metadata summary:")
    print(conn.execute("SHOW TABLES").fetchdf())
    
    conn.close()

if __name__ == "__main__":
    create_mock_data()