# main_analysis.py
# Full pipeline:
#   - Preprocessing
#   - K-means (elbow + final clusters)
#   - Cluster stats
#   - Regression models (profit prediction)
#   - Save results for UI

import os
import numpy as np
import pandas as pd

from preprocessing import (
    load_raw_data,
    handle_missing_values,
    treat_outliers_iqr,
    standardize_numeric
)

from kmeans_from_scratch import kmeans, run_elbow
from regression_models import evaluate_regression_models


def results_dir():
    curr = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(curr, "..", "results")
    os.makedirs(path, exist_ok=True)
    return os.path.normpath(path)


def preprocess_all():
    df = load_raw_data()
    df = handle_missing_values(df)

    numeric = [
        "price", "cost", "units_sold",
        "promotion_frequency", "profit", "shelf_level"
    ]

    df = treat_outliers_iqr(df, numeric)
    df_scaled = standardize_numeric(df, numeric)
    X = df_scaled[numeric].to_numpy(float)

    return df, df_scaled, X, numeric


def compute_cluster_summary(df_clean, labels, numeric_cols):
    df_out = df_clean.copy()
    df_out["cluster"] = labels

    stats = df_out.groupby("cluster")[numeric_cols].mean()
    counts = df_out["cluster"].value_counts().sort_index()
    return df_out, stats, counts


def main():
    print("=== Running Analysis ===")
    out = results_dir()

    # --------------------------------------------------
    # Preprocessing
    # --------------------------------------------------
    df_clean, df_scaled, X_all, numeric_cols = preprocess_all()

    # --------------------------------------------------
    # K-means + Elbow
    # --------------------------------------------------
    print("\n=== Elbow Curve (K=2..8) ===")
    ks = list(range(2, 9))
    elbow = run_elbow(X_all, ks, random_state=0)

    for k, w in elbow:
        print(f"K={k}, WCSS={w:.3f}")

    pd.DataFrame(elbow, columns=["k", "wcss"]).to_csv(
        os.path.join(out, "elbow_wcss.csv"), index=False
    )

    chosen_k = 3
    print(f"\nUsing K={chosen_k}...")

    labels, centroids, _ = kmeans(X_all, k=chosen_k, random_state=0)
    df_labeled, stats, counts = compute_cluster_summary(df_clean, labels, numeric_cols)

    print("\nCluster counts:")
    print(counts)
    print("\nCluster means:")
    print(stats)

    df_labeled.to_csv(os.path.join(out, "clustered_data.csv"), index=False)
    stats.to_csv(os.path.join(out, "cluster_stats.csv"))
    pd.DataFrame(centroids).to_csv(
        os.path.join(out, "cluster_centroids.csv"), index=False
    )

    # --------------------------------------------------
    # Regression
    # --------------------------------------------------
    print("\n=== Regression (Predict Profit) ===")

    reg_features = ["price", "cost", "units_sold", "promotion_frequency", "shelf_level"]

    X_reg = df_scaled[reg_features].to_numpy(float)
    y_reg = df_clean["profit"].to_numpy(float)

    reg = evaluate_regression_models(X_reg, y_reg)

    print("\nLinear:")
    print(f"  MSE = {reg['linear']['mse']:.3f}")
    print(f"  MAE = {reg['linear']['mae']:.3f}")

    print("\nPolynomial (deg 2):")
    print(f"  MSE = {reg['polynomial_deg2']['mse']:.3f}")
    print(f"  MAE = {reg['polynomial_deg2']['mae']:.3f}")

    print("\nBest model:", reg["best_model_name"])

    pd.DataFrame({
        "actual_profit": reg["y_test"],
        "predicted_profit": reg["y_pred_best"]
    }).to_csv(
        os.path.join(out, "profit_predictions_best_model.csv"),
        index=False
    )

    print("\n=== Complete. Files saved in /results/. ===")


if __name__ == "__main__":
    main()
