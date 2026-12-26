"""House Price Prediction using XGBoost Regressor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

sns.set_theme(style="whitegrid", palette="deep")


def add_engineered_features(df: pd.DataFrame, reference_year: int = 2026) -> pd.DataFrame:
    out = df.copy()
    out["house_age"] = reference_year - out["year_built"]
    out["years_since_remod"] = reference_year - out["year_remod"]
    out["total_sqft"] = out["gr_liv_area_sqft"] + out["total_bsmt_sqft"]
    out["sqft_per_bedroom"] = out["gr_liv_area_sqft"] / np.maximum(out["bedrooms"], 1)
    return out


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
    }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "house_prices.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_feat = add_engineered_features(df)
    X = df_feat.drop(columns=["sale_price"])
    y = df_feat["sale_price"]

    X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.15, random_state=42)

    cat_cols = ["neighborhood"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    xgb_prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    ridge_prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    # 1. Ridge Linear Baseline
    ridge_pipe = Pipeline([("prep", ridge_prep), ("model", Ridge(alpha=10.0))])
    ridge_pipe.fit(X_train_full, y_train_full)
    ridge_metrics = evaluate_regression(y_test.to_numpy(), ridge_pipe.predict(X_test))

    # 2. Hyperparameter Tuning for XGBRegressor
    tune_pipe = Pipeline(
        [
            ("prep", xgb_prep),
            ("xgb", XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=-1)),
        ]
    )
    param_dist = {
        "xgb__n_estimators": [300, 500, 700],
        "xgb__max_depth": [3, 4, 5, 6],
        "xgb__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "xgb__subsample": [0.8, 0.9, 1.0],
        "xgb__colsample_bytree": [0.75, 0.85, 1.0],
        "xgb__reg_lambda": [1.0, 2.0, 5.0],
    }
    search = RandomizedSearchCV(
        tune_pipe,
        param_distributions=param_dist,
        n_iter=12,
        cv=4,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train_full, y_train_full)
    best_params = {k.replace("xgb__", ""): v for k, v in search.best_params_.items()}

    # 3. Fit final XGBoost with early stopping for learning curve diagnostics
    prep_es = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    X_tr_enc = prep_es.fit_transform(X_train)
    X_val_enc = prep_es.transform(X_val)
    X_te_enc = prep_es.transform(X_test)

    xgb_es = XGBRegressor(
        **{**best_params, "n_estimators": 1000},
        objective="reg:squarederror",
        eval_metric="rmse",
        early_stopping_rounds=40,
        random_state=42,
        n_jobs=-1,
    )
    xgb_es.fit(X_tr_enc, y_train, eval_set=[(X_tr_enc, y_train), (X_val_enc, y_val)], verbose=False)
    evals_result = xgb_es.evals_result()

    xgb_pred = xgb_es.predict(X_te_enc)
    xgb_metrics = evaluate_regression(y_test.to_numpy(), xgb_pred)

    # 5-fold CV on full training split using best tuned model
    cv_scores = cross_val_score(
        search.best_estimator_,
        X_train_full,
        y_train_full,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring="r2",
        n_jobs=-1,
    )

    feature_names = [n.replace("num__", "").replace("cat__", "") for n in prep_es.get_feature_names_out()]
    imp_df = pd.DataFrame({"feature": feature_names, "importance": xgb_es.feature_importances_}).sort_values(
        "importance", ascending=False
    )
    imp_df.to_csv(out_dir / "feature_importance.csv", index=False)

    # Plot 1: EDA Price by Neighborhood and Overall Quality
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    nb_order = df.groupby("neighborhood")["sale_price"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="neighborhood", y="sale_price", order=nb_order, hue="neighborhood", legend=False, palette="coolwarm", ax=axes[0])
    axes[0].set_title("House Sale Price by Neighborhood")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("Sale Price ($)")

    sns.boxplot(data=df, x="overall_qual", y="sale_price", hue="overall_qual", legend=False, palette="viridis", ax=axes[1])
    axes[1].set_title("House Sale Price vs. Overall Quality Score")
    axes[1].set_ylabel("Sale Price ($)")
    fig.tight_layout()
    fig.savefig(out_dir / "house_price_eda.png", dpi=150)
    plt.close(fig)

    # Plot 2: XGBoost Learning Curve & Top Features
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    train_rmse = evals_result["validation_0"]["rmse"]
    val_rmse = evals_result["validation_1"]["rmse"]
    axes[0].plot(train_rmse, label="Train RMSE", linewidth=1.8)
    axes[0].plot(val_rmse, label="Validation RMSE", linewidth=1.8)
    axes[0].axvline(xgb_es.best_iteration, color="red", linestyle="--", label=f"Best Iter = {xgb_es.best_iteration}")
    axes[0].set_title("XGBoost Training vs Validation RMSE")
    axes[0].set_xlabel("Boosting Round")
    axes[0].set_ylabel("RMSE ($)")
    axes[0].legend()

    top_imp = imp_df.head(12).iloc[::-1]
    axes[1].barh(top_imp["feature"], top_imp["importance"], color="#1f77b4")
    axes[1].set_title("Top 12 XGBoost Gain Feature Importances")
    axes[1].set_xlabel("Relative Gain Importance")
    fig.tight_layout()
    fig.savefig(out_dir / "xgboost_learning_curve_importance.png", dpi=150)
    plt.close(fig)

    # Plot 3: Actual vs Predicted & Residuals
    residuals = y_test.to_numpy() - xgb_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test, xgb_pred, alpha=0.55, color="#2ca02c", edgecolor="white", linewidth=0.3)
    lims = [min(y_test.min(), xgb_pred.min()), max(y_test.max(), xgb_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.6)
    axes[0].set_title(f"XGBoost Actual vs Predicted (R² = {xgb_metrics['r2']:.4f})")
    axes[0].set_xlabel("Actual Sale Price ($)")
    axes[0].set_ylabel("Predicted Sale Price ($)")

    sns.histplot(residuals, bins=30, kde=True, color="#ff7f0e", ax=axes[1])
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_title("Test Residual Distribution ($)")
    axes[1].set_xlabel("Residual ($)")
    fig.tight_layout()
    fig.savefig(out_dir / "actual_vs_predicted_residuals.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "best_params": best_params,
        "best_iteration_early_stopping": int(xgb_es.best_iteration),
        "cv_5fold_mean_r2": round(float(cv_scores.mean()), 5),
        "ridge_baseline_metrics": ridge_metrics,
        "xgboost_test_metrics": xgb_metrics,
        "top_5_features": imp_df.head(5)["feature"].tolist(),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Summary:")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_pipeline()
