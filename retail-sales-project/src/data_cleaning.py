"""
Data cleaning module for Walmart retail sales dataset.

Handles missing values, duplicate removal, date parsing, and type coercion.
"""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd


# Expected raw column names from Walmart.csv
REQUIRED_COLUMNS = [
    "Store",
    "Date",
    "Weekly_Sales",
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
]


def load_raw_data(filepath: Path) -> pd.DataFrame:
    """
    Load the raw CSV dataset into a pandas DataFrame.

    Parameters
    ----------
    filepath : Path
        Path to the raw Walmart.csv file.

    Returns
    -------
    pd.DataFrame
        Raw dataset with original column names.
    """
    df = pd.read_csv(filepath)
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")
    return df


def parse_dates(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    """
    Parse date column from DD-MM-YYYY format to datetime.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing a date column.
    date_col : str
        Name of the date column.

    Returns
    -------
    pd.DataFrame
        Copy of dataframe with parsed datetime column.
    """
    df = df.copy()
    # Walmart dataset uses day-first format (e.g. 05-02-2010)
    df[date_col] = pd.to_datetime(df[date_col], format="%d-%m-%Y", errors="coerce")
    invalid_dates = df[date_col].isna().sum()
    if invalid_dates > 0:
        df = df.dropna(subset=[date_col])
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute or drop missing values in numeric and categorical columns.

    Strategy:
    - Drop rows where target (Weekly_Sales) is missing
    - Fill numeric feature NaNs with column median
    - Fill Holiday_Flag with mode (0)
    """
    df = df.copy()

    # Target must be present for supervised learning
    df = df.dropna(subset=["Weekly_Sales"])

    numeric_cols = ["Temperature", "Fuel_Price", "CPI", "Unemployment"]
    for col in numeric_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    if "Holiday_Flag" in df.columns and df["Holiday_Flag"].isna().any():
        df["Holiday_Flag"] = df["Holiday_Flag"].fillna(df["Holiday_Flag"].mode()[0])

    if "Store" in df.columns and df["Store"].isna().any():
        df = df.dropna(subset=["Store"])

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate store-date records, keeping the first occurrence.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.

    Returns
    -------
    pd.DataFrame
        Deduplicated dataframe.
    """
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates(subset=["Store", "Date"], keep="first")
    removed = before - len(df)
    if removed > 0:
        print(f"  Removed {removed} duplicate store-date rows.")
    return df


def enforce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Cast columns to appropriate dtypes for modeling."""
    df = df.copy()
    df["Store"] = df["Store"].astype(int)
    df["Holiday_Flag"] = df["Holiday_Flag"].astype(int)
    for col in ["Weekly_Sales", "Temperature", "Fuel_Price", "CPI", "Unemployment"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def clean_data(
    filepath: Path,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Run the full data cleaning pipeline.

    Steps: load → parse dates → handle missing → deduplicate → enforce types.

    Parameters
    ----------
    filepath : Path
        Path to raw CSV.
    save_path : Path, optional
        If provided, save cleaned data to this path.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset ready for feature engineering.
    """
    print("Loading raw data...")
    df = load_raw_data(filepath)

    print("Parsing dates...")
    df = parse_dates(df)

    print("Handling missing values...")
    df = handle_missing_values(df)

    print("Removing duplicates...")
    df = remove_duplicates(df)

    print("Enforcing column types...")
    df = enforce_types(df)
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"  Saved cleaned data to {save_path}")

    print(f"  Cleaned dataset shape: {df.shape}")
    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    raw_path = project_root / "data" / "raw" / "Walmart.csv"
    processed_path = project_root / "data" / "processed" / "cleaned_sales.csv"
    clean_data(raw_path, save_path=processed_path)
