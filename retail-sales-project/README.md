# Real-world Retail Sales Data Analysis and Prediction

End-to-end data science project for analyzing Walmart store weekly sales and building a machine learning forecasting model.

## Project Overview

This project performs a complete retail analytics workflow:

1. **Exploratory Data Analysis (EDA)** — understand sales patterns, seasonality, and store performance
2. **Data Cleaning** — handle missing values, duplicates, and date parsing
3. **Feature Engineering** — temporal, holiday, and lag features for forecasting
4. **Machine Learning** — Random Forest regression to predict `Weekly_Sales`
5. **Evaluation** — RMSE, MAE, and R² on a time-based holdout set

## Dataset Description

**Source:** [Walmart Store Sales Dataset](https://www.kaggle.com/datasets/yasserh/walmart-dataset) (`Walmart.csv`)

| Column | Description |
|--------|-------------|
| `Store` | Store identifier (1–45) |
| `Date` | Week ending date (DD-MM-YYYY) |
| `Weekly_Sales` | Sales for the given store in that week (**target**) |
| `Holiday_Flag` | 1 if the week contains a US holiday, else 0 |
| `Temperature` | Average temperature in the region (°F) |
| `Fuel_Price` | Regional fuel price |
| `CPI` | Consumer Price Index |
| `Unemployment` | Regional unemployment rate |

- **Rows:** ~6,400 weekly records across 45 stores  
- **Time range:** February 2010 – October 2012  
- **Note:** This dataset is store-level (no product categories). Store-level analysis is used in place of product category charts.

## Project Structure

```
retail-sales-project/
├── data/
│   ├── raw/              # Original Walmart.csv
│   └── processed/        # Cleaned CSV output
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   └── 03_model_building.ipynb
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── evaluation.py
├── visualizations/       # Generated PNG charts
├── models/               # trained_model.pkl
├── reports/
│   └── final_report.md
├── main.py               # Full pipeline entry point
├── requirements.txt
└── README.md
```

## Setup and Installation

```bash
# Navigate to project folder
cd retail-sales-project

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

Ensure `data/raw/Walmart.csv` is present (included when you clone or copy this project).

## How to Run

### Option 1: Full pipeline (recommended)

```bash
python main.py
```

This runs cleaning → features → training → evaluation and saves:

- `data/processed/cleaned_sales.csv`
- `models/trained_model.pkl`
- `visualizations/sales_trend.png`, `category_analysis.png`, `predictions_vs_actual.png`

### Option 2: Jupyter notebooks

```bash
jupyter notebook notebooks/
```

Run notebooks in order: `01` → `02` → `03`.

### Option 3: Individual modules

```bash
python -m src.data_cleaning
```

## Model Explanation

**Algorithm:** `RandomForestRegressor` (scikit-learn)

- Ensemble of decision trees; robust to non-linear effects between temperature, fuel price, CPI, and sales
- **Features:** store ID, macro indicators, holiday flags, month/year/week, lagged sales (1 & 4 weeks), 4-week rolling mean
- **Split:** Time-based 80/20 — test set is the most recent ~20% of weeks (no data leakage from future)
- **Hyperparameters:** 100 trees, max depth 20, min 5 samples per leaf

**Why Random Forest?** Strong baseline for tabular regression, minimal preprocessing, interpretable feature importances, and stable performance on mixed numeric/categorical inputs.

## Results Summary

After running `python main.py`, typical test-set performance:

| Metric | Interpretation |
|--------|----------------|
| **RMSE** | Average prediction error magnitude (in dollars) |
| **MAE** | Mean absolute dollar error per week |
| **R²** | Fraction of variance explained (closer to 1.0 is better) |

**Latest run (test set):** RMSE = $64,299 · MAE = $44,145 · R² = 0.986

Full details in `reports/final_report.md`.

Key findings (see notebooks and report):

- Sales show clear **seasonality** (Q4 holiday peaks)
- **Holiday weeks** tend to have higher aggregate sales
- **Lag features** (prior week sales) are among the strongest predictors
- Top-performing **stores** vary substantially in total revenue

## Author Notes

Built for VS Code / Jupyter workflows. All pipeline logic lives in `src/` for reuse in notebooks and production scripts.
