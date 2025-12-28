# preprocessing.py
#
# Step 1: Load and overview
# Step 2: Missing-value handling
# Step 3: Outlier detection/treatment
# Step 4: Normalization (Z-score standardization)
#

import os
import pandas as pd
import numpy as np


def get_data_path() -> str:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "..", "data")
    csv_path = os.path.join(data_dir, "product_sales.csv")
    return os.path.normpath(csv_path)


def load_raw_data() -> pd.DataFrame:
    print(f"Loading data from: {get_data_path()}")
    return pd.read_csv(get_data_path())


def basic_overview(df: pd.DataFrame) -> None:
    print("\n=== BASIC DATA OVERVIEW ===")
    print(f"Shape: {df.shape}")

    print("\nColumns and dtypes:")
    print(df.dtypes)

    print("\nMissing values per column:")
    print(df.isna().sum())

    print("\nFirst 5 rows:")
    print(df.head())


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()

    if "product_name" in df_clean.columns:
        missing_before = df_clean["product_name"].isna().sum()
        print(f"\nMissing product_name before fill: {missing_before}")

        df_clean["product_name"] = df_clean["product_name"].fillna("Unknown Product")

        missing_after = df_clean["product_name"].isna().sum()
        print(f"Missing product_name after fill: {missing_after}")

    print("\nMissing values per column AFTER handling:")
    print(df_clean.isna().sum())

    return df_clean


def treat_outliers_iqr(df: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
    df_out = df.copy()

    print("\n=== OUTLIER TREATMENT (IQR Winsorization) ===")

    for col in numeric_cols:
        Q1 = df_out[col].quantile(0.25)
        Q3 = df_out[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        before_outliers = ((df_out[col] < lower) | (df_out[col] > upper)).sum()

        df_out[col] = np.where(df_out[col] < lower, lower, df_out[col])
        df_out[col] = np.where(df_out[col] > upper, upper, df_out[col])

        after_outliers = ((df_out[col] < lower) | (df_out[col] > upper)).sum()

        print(f"\nColumn: {col}")
        print(f"  Outliers before: {before_outliers}")
        print(f"  Outliers after:  {after_outliers}")

    return df_out


def standardize_numeric(df: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
    """
    Applies Z-score standardization.
    Returns a NEW DataFrame with scaled numeric columns.
    """
    df_scaled = df.copy()

    print("\n=== NORMALIZATION (Standardization) ===")
    for col in numeric_cols:
        mean = df_scaled[col].mean()
        std = df_scaled[col].std()

        df_scaled[col] = (df_scaled[col] - mean) / std

        print(f"Column: {col}")
        print(f"  Mean before scale: {mean:.3f}")
        print(f"  Std before scale:  {std:.3f}")

    return df_scaled


if __name__ == "__main__":
    # Step 1: Load
    df_raw = load_raw_data()
    basic_overview(df_raw)

    # Step 2: Missing values
    print("\n=== HANDLING MISSING VALUES ===")
    df_clean = handle_missing_values(df_raw)

    # Step 3: Outlier treatment
    numeric_cols = [
        "price", "cost", "units_sold",
        "promotion_frequency", "profit", "shelf_level"
    ]
    df_no_outliers = treat_outliers_iqr(df_clean, numeric_cols)

    # Step 4: Standardization
    df_scaled = standardize_numeric(df_no_outliers, numeric_cols)

    print("\n=== PREPROCESSING COMPLETE ===")
    print(df_scaled.head())
