"""
Feature engineering module for retail sales forecasting.

Creates temporal features (month, year, week), holiday indicators,
and lag/rolling statistics per store.
"""

from typing import List, Optional

import pandas as pd


def add_temporal_features(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    """
    Extract year, month, week, day-of-week, and quarter from date.

    These capture seasonality patterns important for retail sales.
    """
    df = df.copy()
    df["Year"] = df[date_col].dt.year
    df["Month"] = df[date_col].dt.month
    df["Week"] = df[date_col].dt.isocalendar().week.astype(int)
    df["DayOfWeek"] = df[date_col].dt.dayofweek
    df["Quarter"] = df[date_col].dt.quarter
    return df


def add_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enhance holiday flag with explicit binary column and month-holiday interaction.

    Holiday_Flag is already in the Walmart dataset (1 = holiday week).
    """
    df = df.copy()
    df["Is_Holiday"] = (df["Holiday_Flag"] == 1).astype(int)
    # Weeks around major retail holidays often show elevated sales
    df["Holiday_Month"] = df["Is_Holiday"] * df["Month"]
    return df


def add_store_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode store as categorical and add store-level historical mean sales."""
    df = df.copy()
    store_means = df.groupby("Store")["Weekly_Sales"].transform("mean")
    df["Store_Avg_Sales"] = store_means
    return df


def add_lag_features(
    df: pd.DataFrame,
    target_col: str = "Weekly_Sales",
    lags: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Create lagged sales features per store (sorted by date).

    Lag features help the model learn short-term momentum.
    """
    if lags is None:
        lags = [1, 4]

    df = df.copy()
    df = df.sort_values(["Store", "Date"])

    for lag in lags:
        col_name = f"Sales_Lag_{lag}"
        df[col_name] = df.groupby("Store")[target_col].shift(lag)

    # Rolling 4-week average per store
    df["Sales_Rolling_Mean_4"] = (
        df.groupby("Store")[target_col]
        .transform(lambda x: x.shift(1).rolling(window=4, min_periods=1).mean())
    )

    return df


def build_features(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """
    Run full feature engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset with Date column as datetime.
    drop_na : bool
        Drop rows with NaN from lag features (first weeks per store).

    Returns
    -------
    pd.DataFrame
        Feature-enriched dataset.
    """
    print("Adding temporal features...")
    df = add_temporal_features(df)

    print("Adding holiday features...")
    df = add_holiday_features(df)

    print("Adding store-level features...")
    df = add_store_features(df)

    print("Adding lag and rolling features...")
    df = add_lag_features(df)

    if drop_na:
        before = len(df)
        df = df.dropna()
        print(f"  Dropped {before - len(df)} rows with incomplete lag features.")

    print(f"  Feature dataset shape: {df.shape}")
    return df


def get_feature_columns() -> List[str]:
    """
    Return column names used as model inputs (excluding target and date).

    Used by training and evaluation modules for consistency.
    """
    return [
        "Store",
        "Holiday_Flag",
        "Temperature",
        "Fuel_Price",
        "CPI",
        "Unemployment",
        "Year",
        "Month",
        "Week",
        "DayOfWeek",
        "Quarter",
        "Is_Holiday",
        "Holiday_Month",
        "Store_Avg_Sales",
        "Sales_Lag_1",
        "Sales_Lag_4",
        "Sales_Rolling_Mean_4",
    ]


def get_target_column() -> str:
    """Return the prediction target column name."""
    return "Weekly_Sales"
