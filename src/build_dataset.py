# Target File: src/build_dataset.py
import duckdb
import pandas as pd

def execute_extraction_pipeline(db_path="data/production.db", sql_script_path="sql/extract_features.sql"):
    """
    Connects to the analytical database engine, reads the production feature query,
    and returns an evaluation-ready Pandas DataFrame.
    """
    print(f"Opening connection to database: {db_path}")
    conn = duckdb.connect(db_path)
    
    print(f"Reading SQL script from: {sql_script_path}")
    with open(sql_script_path, 'r') as file:
        sql_query = file.read()
    
    print("Executing query optimization planner inside DuckDB...")
    # Execute query and seamlessly stream results straight into a Arrow-backed Pandas structure
    df_features = conn.execute(sql_query).fetchdf()
    
    print(f"Pipeline executed successfully. Dataset extracted: {df_features.shape[0]} rows, {df_features.shape[1]} features.")
    
    conn.close()
    return df_features

if __name__ == "__main__":
    df = execute_extraction_pipeline()
    # Briefly inspect the top records to confirm data integrity
    print(df.head(3))