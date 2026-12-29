# House Price Prediction using XGBoost Regressor

> **Data Science Masterclass — Project 4**

Predicting residential house sale prices with **XGBoost (`XGBRegressor`)**, domain feature engineering (`house_age`, `years_since_remod`, `total_sqft`, `sqft_per_bedroom`), `RandomizedSearchCV` tuning, early stopping on validation RMSE, and 5-fold cross-validation.

## Dataset Overview
- **File:** `data/house_prices.csv` (2,800 residential properties, 15 features)
- **Target:** `sale_price` ($)
- **Features:** `neighborhood`, `overall_qual`, `gr_liv_area_sqft`, `lot_area_sqft`, `total_bsmt_sqft`, `year_built`, `year_remod`, `bedrooms`, `full_bathrooms`, `garage_cars`, `central_air`, `fireplaces`, `distance_to_cbd_km`, `school_rating`

## Verified Model Results

- **Best Hyperparameters:** `max_depth = 3`, `learning_rate = 0.05`, `subsample = 0.9`, `colsample_bytree = 0.75`, `reg_lambda = 2.0` (`best_iteration = 657` with early stopping)
- **5-Fold Cross-Validation R²:** `0.98391`
- **Top 5 Features (Gain):** `overall_qual`, `gr_liv_area_sqft`, `neighborhood_OldTown`, `neighborhood_Suburbia`, `neighborhood_Waterfront`

| Model | Test RMSE ($) | Test MAE ($) | MAPE (%) | Test R² |
|---|---:|---:|---:|---:|
| Ridge Baseline | 74,269.69 | 56,211.98 | 8.98% | 0.95302 |
| **XGBoost Regressor (Tuned + Early Stopping)** | **40,538.67** | **29,948.40** | **4.14%** | **0.98600** |

## Visualizations

![House Price EDA](outputs/house_price_eda.png)
![XGBoost Learning Curve & Feature Importance](outputs/xgboost_learning_curve_importance.png)
![Actual vs Predicted and Residuals](outputs/actual_vs_predicted_residuals.png)

## Project Structure

```text
├── data/house_prices.csv
├── notebooks/house_price_xgboost.ipynb
├── outputs/
│   ├── metrics.json
│   ├── feature_importance.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
---

## My GitHub Profile

GitHub: https://github.com/diptidas-2004
