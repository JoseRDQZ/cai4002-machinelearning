# ui_app.py
# Simple UI / visualization script for Machine Learning homework.
# Reads outputs from /results and provides basic views.

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def get_results_path():
    curr = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(curr, "..", "results"))


def get_data_path():
    curr = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(curr, "..", "data"))


def load_results():
    base = get_results_path()

    data = {}

    elbow_path = os.path.join(base, "elbow_wcss.csv")
    cluster_stats_path = os.path.join(base, "cluster_stats.csv")
    clustered_data_path = os.path.join(base, "clustered_data.csv")
    centroids_path = os.path.join(base, "cluster_centroids.csv")
    preds_path = os.path.join(base, "profit_predictions_best_model.csv")

    if os.path.exists(elbow_path):
        data["elbow"] = pd.read_csv(elbow_path)
    if os.path.exists(cluster_stats_path):
        data["cluster_stats"] = pd.read_csv(cluster_stats_path)
    if os.path.exists(clustered_data_path):
        data["clustered_data"] = pd.read_csv(clustered_data_path)
    if os.path.exists(centroids_path):
        data["centroids"] = pd.read_csv(centroids_path)
    if os.path.exists(preds_path):
        data["predictions"] = pd.read_csv(preds_path)

    return data


# ---------------------------------------------------------------------
# Data overview
# ---------------------------------------------------------------------

def show_data_overview():
    data_dir = get_data_path()
    csv_path = os.path.join(data_dir, "product_sales.csv")

    if not os.path.exists(csv_path):
        print("Raw dataset not found at:", csv_path)
        return

    df = pd.read_csv(csv_path)

    print("\n=== DATA OVERVIEW ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")

    print("Columns and dtypes:")
    print(df.dtypes)
    print()

    print("Basic statistics (numeric columns):")
    print(df.describe())
    print()

    print("Missing values per column:")
    print(df.isna().sum())
    print()

    print("Preprocessing summary (implemented in preprocessing.py):")
    print("- Filled missing product_name values with 'Unknown'.")
    print("- Treated numeric outliers using IQR winsorization.")
    print("- Standardized numeric features using z-score.")


# ---------------------------------------------------------------------
# Clustering views
# ---------------------------------------------------------------------

def show_elbow_curve(results):
    elbow = results.get("elbow")
    if elbow is None or elbow.empty:
        print("Elbow data not found.")
        return

    print("\n=== ELBOW DATA (first rows) ===")
    print(elbow.head())

    plt.figure()
    plt.plot(elbow["k"], elbow["wcss"], marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("WCSS")
    plt.title("Elbow Curve")
    plt.grid(True)

    out_path = os.path.join(get_results_path(), "elbow_curve.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Elbow curve saved to: {out_path}")
    plt.show()


def show_cluster_summary(results):
    stats = results.get("cluster_stats")
    if stats is None or stats.empty:
        print("Cluster stats not found.")
        return

    print("\n=== CLUSTER STATISTICS ===")
    print(stats)
    print()

    # Quick bar chart for average profit per cluster (if available)
    if "profit" in stats.columns:
        plt.figure()
        stats["profit"].plot(kind="bar")
        plt.xlabel("Cluster")
        plt.ylabel("Average Profit")
        plt.title("Average Profit per Cluster")
        plt.grid(axis="y")

        out_path = os.path.join(get_results_path(), "cluster_profit_bar.png")
        plt.savefig(out_path, bbox_inches="tight")
        print(f"Cluster profit bar chart saved to: {out_path}")
        plt.show()


def _pick_xy_columns(df):
    # Prefer price vs units_sold; fall back to other numeric columns.
    candidates = df.select_dtypes(include=[np.number]).columns.tolist()
    x_col = None
    y_col = None

    if "price" in df.columns and "units_sold" in df.columns:
        x_col = "price"
        y_col = "units_sold"
    elif len(candidates) >= 2:
        x_col, y_col = candidates[0], candidates[1]

    return x_col, y_col


def show_cluster_scatter(results):
    df = results.get("clustered_data")
    centroids = results.get("centroids")

    if df is None or df.empty:
        print("Clustered data not found.")
        return
    if "cluster" not in df.columns:
        print("No 'cluster' column in clustered_data.")
        return

    x_col, y_col = _pick_xy_columns(df)
    if x_col is None or y_col is None:
        print("Could not find suitable numeric columns for scatter plot.")
        return

    print(f"\n=== CLUSTER SCATTER PLOT ({x_col} vs {y_col}) ===")

    plt.figure()
    # Scatter points by cluster (default color cycle)
    for cluster_id, group in df.groupby("cluster"):
        plt.scatter(group[x_col], group[y_col], label=f"Cluster {cluster_id}", alpha=0.7)

    # Plot centroids if available
    if centroids is not None and not centroids.empty:
        if x_col in centroids.columns and y_col in centroids.columns:
            plt.scatter(
                centroids[x_col],
                centroids[y_col],
                marker="X",
                s=200,
                edgecolors="black",
                label="Centroids",
            )

    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(f"Clusters in {x_col} vs {y_col} space")
    plt.legend()
    plt.grid(True)

    out_path = os.path.join(get_results_path(), "cluster_scatter.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Cluster scatter plot saved to: {out_path}")
    plt.show()


def show_clustered_products(results):
    df = results.get("clustered_data")
    if df is None or df.empty:
        print("Clustered product data not found.")
        return

    print("\n=== CLUSTERED PRODUCTS (first 10 rows) ===")
    cols_to_show = [c for c in df.columns if c in ("product_id", "product_name", "cluster")]
    if cols_to_show:
        print(df[cols_to_show].head(10))
    else:
        print(df.head(10))

    if "cluster" in df.columns:
        print("\nCounts per cluster:")
        print(df["cluster"].value_counts().sort_index())


# ---------------------------------------------------------------------
# Regression views
# ---------------------------------------------------------------------

def show_regression_results(results):
    preds = results.get("predictions")
    if preds is None or preds.empty:
        print("Prediction results not found.")
        return

    print("\n=== REGRESSION RESULTS (first 10 rows) ===")
    print(preds.head(10))
    print()

    # Try to infer column names
    actual_col = None
    pred_col = None

    for name in preds.columns:
        lower = name.lower()
        if actual_col is None and "actual" in lower:
            actual_col = name
        if pred_col is None and ("pred" in lower or "prediction" in lower):
            pred_col = name

    if actual_col is None or pred_col is None:
        print("Could not infer actual/predicted columns for metrics.")
        return

    y_true = preds[actual_col].values
    y_pred = preds[pred_col].values

    mse = np.mean((y_true - y_pred) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))

    print("Evaluation metrics (computed from predictions):")
    print(f"  MSE: {mse:.3f}")
    print(f"  MAE: {mae:.3f}")
    print()

    plt.figure()
    plt.scatter(y_true, y_pred)
    plt.xlabel("Actual Profit")
    plt.ylabel("Predicted Profit")
    plt.title("Actual vs Predicted Profit")

    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    plt.plot([lo, hi], [lo, hi])  # reference diagonal

    plt.grid(True)

    out_path = os.path.join(get_results_path(), "actual_vs_predicted_profit.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Actual vs Predicted plot saved to: {out_path}")
    plt.show()


# ---------------------------------------------------------------------
# Main menu
# ---------------------------------------------------------------------

def main():
    results = load_results()
    if not results:
        print("No result files found in /results. Run main_analysis.py first.")
        return

    while True:
        print("\n=== Machine Learning Results UI ===")
        print("1) Show Data Overview")
        print("2) Show Elbow Curve (k vs WCSS)")
        print("3) Show Cluster Summary")
        print("4) Show Cluster Scatter Plot")
        print("5) Show Clustered Products")
        print("6) Show Regression Results (Metrics + Actual vs Predicted)")
        print("0) Exit")

        choice = input("Select an option: ").strip()

        if choice == "1":
            show_data_overview()
        elif choice == "2":
            show_elbow_curve(results)
        elif choice == "3":
            show_cluster_summary(results)
        elif choice == "4":
            show_cluster_scatter(results)
        elif choice == "5":
            show_clustered_products(results)
        elif choice == "6":
            show_regression_results(results)
        elif choice == "0":
            print("Exiting UI.")
            break
        else:
            print("Invalid option. Try again.")


if __name__ == "__main__":
    main()
