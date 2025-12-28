===============================================================
Machine Learning Pipeline: Clustering and Regression Analysis
===============================================================

----------------------------------------------------
Author Information
----------------------------------------------------
Name: Jose Rodriguez
Student ID: 6492614
Course: CAI 4002 U03 – Artificial Intelligence
Semester: Fall 2025

----------------------------------------------------
System Overview
----------------------------------------------------
This project implements a complete machine learning pipeline for analyzing
product sales data using unsupervised learning (K-means clustering) and
supervised learning (profit prediction via regression). The system loads and
preprocesses the dataset, performs clustering to discover natural product
groups, evaluates the optimal number of clusters using the elbow method, and
trains regression models to estimate product profit.

A simple UI script (ui_app.py) is included to view all analysis outputs,
including:
• Elbow curve (k vs WCSS)
• Cluster summaries and centroids
• Clustered product listings
• Regression results (actual vs predicted profit)
• Model evaluation metrics

----------------------------------------------------
Technical Stack
----------------------------------------------------
Language: Python 3.11  
Key Libraries: pandas, numpy, matplotlib, scikit-learn  
UI Framework: Console-based selection menu (no Flask or HTML required)

----------------------------------------------------
Installation
----------------------------------------------------
Prerequisites:
- Python 3.11
- pandas, numpy, matplotlib, scikit-learn

Setup:
1. Open the “machineLearning/” folder in Visual Studio Code.
2. Ensure Python 3.11 is selected as the interpreter.
3. From VS Code, run main_analysis.py:
     Run and Debug → “Run Analysis”
4. After analysis completes, run ui_app.py to inspect results.

No additional configuration is required.

----------------------------------------------------
Usage
----------------------------------------------------
1. Run Preprocessing + Analysis
   Running main_analysis.py performs the full pipeline:
      • Load the product_sales.csv dataset
      • Handle missing values
      • Detect and treat outliers (IQR winsorization)
      • Standardize numeric features
      • Compute the elbow curve for k = 2…8
      • Run K-means with the selected optimal k (default k = 3)
      • Compute cluster statistics and centroids
      • Train two regression models:
          - Linear Regression
          - Polynomial Regression (degree 2)
      • Evaluate prediction accuracy (MSE and MAE)
      • Save all output files to /results/

2. View Results
   After running main_analysis.py, execute ui_app.py.
   The interface provides options to:
      1) Show Data Overview
      2) View Elbow Curve (k vs WCSS)
      3) Display Cluster Summary
      4) Visualize Cluster Scatter Plot
      5) Show Clustered Product Listings
      6) Show Regression Results (Actual vs Predicted)
      0) Exit

3. Output Files
   The system generates multiple CSV and PNG files:
      • elbow_wcss.csv
      • cluster_stats.csv
      • cluster_centroids.csv
      • clustered_data.csv
      • profit_predictions_best_model.csv
      • elbow_curve.png
      • cluster_scatter.png
      • cluster_profit_bar.png
      • actual_vs_predicted_profit.png

   NOTE: These files must be deleted before submission so the grader can
   regenerate them. Only the empty results/ folder should be included.

----------------------------------------------------
Machine Learning Implementation
----------------------------------------------------
Preprocessing
- Missing product_name values are filled using forward/backward fill.
- Outliers in numeric columns (price, cost, units_sold, promotion_frequency,
  profit, shelf_level) are treated using IQR winsorization.
- Features are standardized (z-score normalization).
- The cleaned dataset is used for clustering and regression.

K-means Clustering
- Implemented from scratch without using sklearn.cluster.
- Random initialization of centroids.
- Euclidean distance assignment step.
- Centroid recomputation until convergence.
- Elbow method (WCSS) used to determine the most appropriate k.
- Final clusters include product counts and cluster means.

Regression Models
- Linear Regression (baseline model).
- Polynomial Regression (degree = 2) using PolynomialFeatures.
- Performance metrics calculated:
      • Mean Squared Error (MSE)
      • Mean Absolute Error (MAE)
- The better-performing model is saved as best_model.

UI Display
- Console-based interface using pandas and matplotlib.
- Loads all generated results from /results/.
- Plots and summaries are presented in a simple and readable format.

----------------------------------------------------
Performance Results
----------------------------------------------------
Sample results using the provided dataset (200 rows):

Clustering:
- Optimal k selected: 3
- Cluster sizes: e.g., [42, 84, 74]
- Features show meaningful groupings in price, cost, units sold, profit, etc.

Regression:
- Linear Regression:
      MSE ≈ 10819.957
      MAE ≈ 79.635
- Polynomial Regression (degree 2):
      MSE ≈ 3068.024
      MAE ≈ 20.547
- Best model identified: polynomial_deg2

Actual results may differ slightly due to centroid initialization.

----------------------------------------------------
Project Structure
----------------------------------------------------
machineLearning/
│
├── data/
│     product_sales.csv
│
├── results/
│     (empty for submission)
│
├── source_code/
│     preprocessing.py          (data cleaning)
│     kmeans_from_scratch.py    (K-means implementation)
│     regression_models.py      (linear & polynomial models)
│     main_analysis.py          (full pipeline)
│     ui_app.py                 (result visualization)
│
└── README_DEV.md              (developer notes for Part A → Part B handoff)

----------------------------------------------------
Data Preprocessing
----------------------------------------------------
Automatic cleaning includes:
- Missing value handling
- Outlier winsorization (IQR method)
- Standardization of numeric columns
- Dataset preparation for clustering and regression

These steps ensure reliable model performance.

----------------------------------------------------
Testing
----------------------------------------------------
Verified:
- CSV loading and path handling
- Preprocessing (missing values, outliers, scaling)
- K-means clustering (distance calculations, centroid updates, convergence)
- Elbow method reliability
- Regression predictions and metrics
- UI display and output loading

Test Scenarios:
1. Running full analysis from a clean project state
2. Viewing results through the UI after regeneration
3. Confirming identical CSV/PNG outputs when re-running analysis

----------------------------------------------------
Known Limitations
----------------------------------------------------
- K-means uses random initialization, which may yield different centroids on
  separate runs.
- Polynomial regression may overfit on unusual datasets, though it performs
  well on the provided data.
- The UI is console-based rather than web-based, but fully satisfies the
  HW4 requirements for a simple visualization layer.

----------------------------------------------------
AI Tool Usage
----------------------------------------------------
ChatGPT was used to assist with structuring documentation, clarifying algorithm
descriptions, and providing debugging help. All algorithms, logic, and code
were written and verified by the authors.

----------------------------------------------------
End of README.txt
----------------------------------------------------
