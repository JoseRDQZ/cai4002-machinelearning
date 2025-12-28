# regression_models.py
#
# Regression models for predicting profit:
#   - Linear Regression
#   - Polynomial Regression (degree 2)
#
# Uses standardized numeric features as inputs (X)
# and original-scale profit as target (y).

from typing import Dict, Any
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error


def train_test_split_xy(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 0
):
    """
    Simple wrapper around train_test_split to keep things tidy.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_linear_model(X_train, X_test, y_train, y_test):
    """
    Trains a standard Linear Regression model and evaluates it.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    return model, y_pred, mse, mae


def train_polynomial_model(X_train, X_test, y_train, y_test, degree: int = 2):
    """
    Trains a Polynomial Regression model of given degree.
    Internally uses PolynomialFeatures + LinearRegression.
    """
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_poly, y_train)

    y_pred = model.predict(X_test_poly)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    return model, poly, y_pred, mse, mae


def evaluate_regression_models(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 0
) -> Dict[str, Any]:
    """
    Trains and evaluates:
      - Linear Regression
      - Polynomial Regression (degree 2)

    Returns a dictionary with:
      - metrics for each model
      - name of best model (lowest MSE)
      - y_test and y_pred for the best model
    """
    X_train, X_test, y_train, y_test = train_test_split_xy(
        X, y, test_size=test_size, random_state=random_state
    )

    # Linear model
    lin_model, y_pred_lin, mse_lin, mae_lin = train_linear_model(
        X_train, X_test, y_train, y_test
    )

    # Polynomial model (degree 2)
    poly_model, poly_transformer, y_pred_poly, mse_poly, mae_poly = (
        train_polynomial_model(X_train, X_test, y_train, y_test, degree=2)
    )

    # Choose best by MSE
    if mse_poly < mse_lin:
        best_name = "polynomial_deg2"
        best_y_pred = y_pred_poly
    else:
        best_name = "linear"
        best_y_pred = y_pred_lin

    results: Dict[str, Any] = {
        "linear": {
            "mse": float(mse_lin),
            "mae": float(mae_lin),
        },
        "polynomial_deg2": {
            "mse": float(mse_poly),
            "mae": float(mae_poly),
        },
        "best_model_name": best_name,
        "y_test": y_test,          # numpy array
        "y_pred_best": best_y_pred # numpy array
    }

    return results
