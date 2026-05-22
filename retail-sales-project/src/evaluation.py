"""
Model evaluation module for sales forecasting.

Computes RMSE, MAE, R² and optional visualization of predictions vs actuals.
"""

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate regression evaluation metrics.

    Parameters
    ----------
    y_true : array-like
        Actual weekly sales values.
    y_pred : array-like
        Model predictions.

    Returns
    -------
    dict
        RMSE, MAE, and R2 score.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    dataset_label: str = "Test",
) -> Dict[str, float]:
    """
    Evaluate predictions and print formatted metrics.

    Parameters
    ----------
    y_true : pd.Series
        Ground truth target values.
    y_pred : np.ndarray
        Model predictions.
    dataset_label : str
        Label for console output (e.g. 'Train' or 'Test').

    Returns
    -------
    dict
        Metric name → value.
    """
    metrics = compute_metrics(y_true.values, y_pred)
    print(f"\n{dataset_label} Set Metrics:")
    print(f"  RMSE : ${metrics['RMSE']:,.2f}")
    print(f"  MAE  : ${metrics['MAE']:,.2f}")
    print(f"  R²   : {metrics['R2']:.4f}")
    return metrics


def plot_predictions_vs_actual(
    y_true: pd.Series,
    y_pred: np.ndarray,
    save_path: Optional[Path] = None,
    max_points: int = 500,
) -> None:
    """
    Scatter plot of predicted vs actual sales (subsampled for clarity).
    """
    n = min(len(y_true), max_points)
    idx = np.random.default_rng(42).choice(len(y_true), size=n, replace=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_true.iloc[idx], y_pred[idx], alpha=0.5, edgecolors="none")
    lims = [
        min(y_true.min(), y_pred.min()),
        max(y_true.max(), y_pred.max()),
    ]
    ax.plot(lims, lims, "r--", linewidth=2, label="Perfect prediction")
    ax.set_xlabel("Actual Weekly Sales ($)")
    ax.set_ylabel("Predicted Weekly Sales ($)")
    ax.set_title("Predicted vs Actual Weekly Sales (Test Set)")
    ax.legend()
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"  Saved prediction plot to {save_path}")
    else:
        plt.show()


def full_evaluation(
    y_train: pd.Series,
    y_test: pd.Series,
    train_pred: np.ndarray,
    test_pred: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate model on both train and test sets.

    Returns
    -------
    dict
        Nested dict with 'train' and 'test' metric dictionaries.
    """
    print("\n" + "=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)

    train_metrics = evaluate_predictions(y_train, train_pred, dataset_label="Train")
    test_metrics = evaluate_predictions(y_test, test_pred, dataset_label="Test")

    return {"train": train_metrics, "test": test_metrics}
