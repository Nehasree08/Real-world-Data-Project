"""
Model training module for weekly sales forecasting.

Trains a RandomForestRegressor with time-based train/test split.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from src.feature_engineering import get_feature_columns, get_target_column


def prepare_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split dataframe into feature matrix X and target vector y.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered dataset.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        X (features) and y (Weekly_Sales).
    """
    feature_cols = get_feature_columns()
    target_col = get_target_column()

    available = [c for c in feature_cols if c in df.columns]
    X = df[available].copy()
    y = df[target_col].copy()
    return X, y


def time_based_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    date_col: str = "Date",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data chronologically so the model is evaluated on future weeks.

    Last `test_size` fraction of unique dates goes to test set.
    """
    df = df.sort_values(date_col)
    unique_dates = df[date_col].drop_duplicates().sort_values()
    split_idx = int(len(unique_dates) * (1 - test_size))
    cutoff_date = unique_dates.iloc[split_idx]

    train_df = df[df[date_col] < cutoff_date].copy()
    test_df = df[df[date_col] >= cutoff_date].copy()
    return train_df, test_df


def build_model(
    n_estimators: int = 100,
    max_depth: Optional[int] = 20,
    random_state: int = 42,
) -> RandomForestRegressor:
    """
    Instantiate RandomForestRegressor with sensible defaults for regression.

    Random Forest handles non-linear relationships and feature interactions
    without extensive hyperparameter tuning.
    """
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1,
    )


def train_model(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict:
    """
    Train RandomForest on time-split data and return artifacts.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered dataset.
    test_size : float
        Fraction of timeline reserved for testing.
    random_state : int
        Reproducibility seed.

    Returns
    -------
    dict
        Keys: model, X_train, X_test, y_train, y_test, feature_names, train_df, test_df
    """
    print("Preparing train/test split (time-based)...")
    train_df, test_df = time_based_split(df, test_size=test_size)

    X_train, y_train = prepare_xy(train_df)
    X_test, y_test = prepare_xy(test_df)

    print(f"  Train samples: {len(X_train):,} | Test samples: {len(X_test):,}")

    print("Training RandomForestRegressor...")
    model = build_model(random_state=random_state)
    model.fit(X_train, y_train)

    # Feature importance for interpretability
    importances = pd.Series(
        model.feature_importances_,
        index=X_train.columns,
    ).sort_values(ascending=False)

    print("\n  Top 5 feature importances:")
    for feat, imp in importances.head(5).items():
        print(f"    {feat}: {imp:.4f}")

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(X_train.columns),
        "train_df": train_df,
        "test_df": test_df,
        "feature_importances": importances,
    }


def save_model(model: RandomForestRegressor, filepath: Path) -> None:
    """Persist trained model to disk using joblib."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)
    print(f"  Model saved to {filepath}")


def load_model(filepath: Path) -> RandomForestRegressor:
    """Load a previously saved model from disk."""
    return joblib.load(filepath)


def predict(model: RandomForestRegressor, X: pd.DataFrame) -> np.ndarray:
    """Generate sales predictions for feature matrix X."""
    return model.predict(X)
