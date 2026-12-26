from pathlib import Path
from src.train import run_pipeline


def test_house_price_xgboost_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    assert results["xgboost_test_metrics"]["r2"] >= 0.93
    assert results["xgboost_test_metrics"]["rmse"] < results["ridge_baseline_metrics"]["rmse"]

    for fname in [
        "metrics.json",
        "feature_importance.csv",
        "house_price_eda.png",
        "xgboost_learning_curve_importance.png",
        "actual_vs_predicted_residuals.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
