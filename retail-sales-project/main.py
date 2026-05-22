"""
Retail Sales Analysis and Prediction — Main Pipeline

Orchestrates: load → clean → feature engineering → train → evaluate → save artifacts.
Run from project root: python main.py
"""

import sys
from pathlib import Path

# Ensure project root is on path for `src` imports
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_cleaning import clean_data
from src.evaluation import full_evaluation, plot_predictions_vs_actual
from src.feature_engineering import build_features
from src.model_training import predict, save_model, train_model

# Paths
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Walmart.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_sales.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "trained_model.pkl"
VIZ_DIR = PROJECT_ROOT / "visualizations"


def generate_visualizations(df: pd.DataFrame, viz_dir: Path) -> None:
    """
    Create EDA-style plots saved to visualizations/.

    - sales_trend.png: aggregate weekly sales over time
    - category_analysis.png: sales by store (top stores; dataset has no product categories)
    """
    viz_dir.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")

    # --- Sales trend over time ---
    weekly = df.groupby("Date")["Weekly_Sales"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly["Date"], weekly["Weekly_Sales"], color="#2E86AB", linewidth=1.5)
    ax.set_title("Total Weekly Sales Across All Stores Over Time", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Weekly Sales ($)")
    ax.ticklabel_format(style="plain", axis="y")
    plt.xticks(rotation=45)
    plt.tight_layout()
    trend_path = viz_dir / "sales_trend.png"
    fig.savefig(trend_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {trend_path.name}")

    # --- Store-level analysis (proxy for "category" in Walmart data) ---
    store_sales = (
        df.groupby("Store")["Weekly_Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=store_sales, x="Store", y="Weekly_Sales", hue="Store", palette="viridis", legend=False, ax=ax)
    ax.set_title("Top 15 Stores by Total Weekly Sales", fontsize=14)
    ax.set_xlabel("Store ID")
    ax.set_ylabel("Total Sales ($)")
    ax.ticklabel_format(style="plain", axis="y")
    plt.tight_layout()
    cat_path = viz_dir / "category_analysis.png"
    fig.savefig(cat_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {cat_path.name}")


def run_pipeline() -> dict:
    """Execute end-to-end ML pipeline and return evaluation metrics."""
    print("=" * 60)
    print("RETAIL SALES FORECASTING PIPELINE")
    print("=" * 60)

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_DATA_PATH}. "
            "Place Walmart.csv in data/raw/."
        )

    # Step 1: Data cleaning
    print("\n[1/5] DATA CLEANING")
    print("-" * 40)
    df_clean = clean_data(RAW_DATA_PATH, save_path=PROCESSED_DATA_PATH)

    # Step 2: Visualizations on cleaned data
    print("\n[2/5] GENERATING VISUALIZATIONS")
    print("-" * 40)
    generate_visualizations(df_clean, VIZ_DIR)

    # Step 3: Feature engineering
    print("\n[3/5] FEATURE ENGINEERING")
    print("-" * 40)
    df_features = build_features(df_clean)

    # Step 4: Model training
    print("\n[4/5] MODEL TRAINING")
    print("-" * 40)
    artifacts = train_model(df_features, test_size=0.2, random_state=42)
    model = artifacts["model"]

    save_model(model, MODEL_PATH)

    # Step 5: Evaluation
    print("\n[5/5] MODEL EVALUATION")
    print("-" * 40)
    train_pred = predict(model, artifacts["X_train"])
    test_pred = predict(model, artifacts["X_test"])

    metrics = full_evaluation(
        artifacts["y_train"],
        artifacts["y_test"],
        train_pred,
        test_pred,
    )

    plot_predictions_vs_actual(
        artifacts["y_test"],
        test_pred,
        save_path=VIZ_DIR / "predictions_vs_actual.png",
    )

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\nFinal Test Metrics:")
    print(f"  RMSE : ${metrics['test']['RMSE']:,.2f}")
    print(f"  MAE  : ${metrics['test']['MAE']:,.2f}")
    print(f"  R²   : {metrics['test']['R2']:.4f}")

    return metrics


if __name__ == "__main__":
    run_pipeline()
