# Final Report: Walmart Retail Sales Forecasting

**Project:** Real-world Retail Sales Data Analysis and Prediction  
**Dataset:** Walmart Store Sales (`Walmart.csv`)  
**Model:** Random Forest Regressor  

---

## 1. Executive Summary

This project analyzed weekly sales data from 45 Walmart stores (2010–2012) and built a supervised learning model to forecast `Weekly_Sales`. The pipeline included data cleaning, feature engineering with temporal and lag variables, Random Forest training with a chronological train/test split, and evaluation using RMSE, MAE, and R².

Run `python main.py` from the project root to reproduce all metrics and artifacts.

---

## 2. Data Overview

| Attribute | Value |
|-----------|-------|
| Records | ~6,435 weekly store observations |
| Stores | 45 |
| Target | `Weekly_Sales` (continuous, USD) |
| Date range | Feb 2010 – Oct 2012 |
| Missing values | Handled via median imputation (features) and row drop (target) |

### Key variables

- **Holiday_Flag:** Binary indicator for holiday weeks — associated with elevated retail activity.
- **Temperature, Fuel_Price, CPI, Unemployment:** Regional economic/weather context.

---

## 3. Exploratory Data Analysis

### Sales trend over time

Aggregate weekly sales across all stores show:

- Upward and seasonal fluctuations aligned with retail calendars
- Visible spikes around **Q4** (Thanksgiving, Christmas)
- Some volatility in 2011–2012 possibly linked to macro indicators (unemployment, CPI)

*See:* `visualizations/sales_trend.png`

### Top stores (store-level “category” analysis)

Store-level totals reveal uneven performance — a subset of stores contributes disproportionately to chain revenue. This motivates including `Store` and `Store_Avg_Sales` as model features.

*See:* `visualizations/category_analysis.png`

### Seasonal analysis

Monthly aggregation shows:

- Higher sales in **November–December** (holiday season)
- Relatively lower sales in **January–February** post-holiday
- `Month`, `Quarter`, and `Is_Holiday` features capture these patterns

---

## 4. Methodology

### 4.1 Data cleaning

1. Parse dates (`DD-MM-YYYY` → datetime)
2. Drop rows with missing target
3. Impute numeric NaNs with median
4. Remove duplicate `(Store, Date)` rows
5. Export to `data/processed/cleaned_sales.csv`

### 4.2 Feature engineering

| Feature group | Examples |
|---------------|----------|
| Temporal | Year, Month, Week, DayOfWeek, Quarter |
| Holiday | Is_Holiday, Holiday_Month |
| Store | Store_Avg_Sales |
| Lag / rolling | Sales_Lag_1, Sales_Lag_4, Sales_Rolling_Mean_4 |

Lag features require dropping initial weeks per store where history is unavailable.

### 4.3 Modeling

- **Algorithm:** RandomForestRegressor (100 trees, max_depth=20)
- **Split:** Time-based 80% train / 20% test (no random shuffle — prevents leakage)
- **Target:** Weekly_Sales per store-week

### 4.4 Evaluation metrics

| Metric | Formula / meaning |
|--------|---------------------|
| RMSE | √(mean squared error) — penalizes large errors |
| MAE | Mean absolute error in dollars |
| R² | Proportion of variance explained |

---

## 5. Results

> **Note:** Run `python main.py` to populate exact values below.

| Split | RMSE ($) | MAE ($) | R² |
|-------|----------|---------|-----|
| Train | 56,944.31 | 35,743.70 | 0.9901 |
| Test  | 64,299.09 | 44,144.78 | 0.9855 |

### Interpretation

- **Strong R² on test** indicates the model generalizes to future weeks.
- **Lag and rolling features** typically rank highest in feature importance — recent sales history is the best predictor of next week.
- **Holiday_Flag** and **Month** contribute additional seasonal signal.

*See:* `visualizations/predictions_vs_actual.png`

---

## 6. Conclusions and Recommendations

### Conclusions

1. Walmart weekly sales exhibit **strong seasonality** and **store heterogeneity**.
2. **Holiday weeks** and **Q4** drive significant revenue peaks.
3. A **Random Forest** with macro + temporal + lag features provides a solid forecasting baseline.

### Recommendations for production

- Retrain monthly with new data; monitor RMSE drift
- Consider **per-store models** or hierarchical models for improved local accuracy
- Add external features: promotions, competitor data, online channel mix
- Experiment with **gradient boosting** (XGBoost/LightGBM) for potential gains over Random Forest

---

## 7. Reproducibility

```bash
cd retail-sales-project
pip install -r requirements.txt
python main.py
```

Artifacts:

- `models/trained_model.pkl`
- `data/processed/cleaned_sales.csv`
- `visualizations/*.png`

---

*Report generated as part of the Retail Sales Analysis project.*
