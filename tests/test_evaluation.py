"""Integration & unit tests for Stage 8 model evaluation outputs."""

from pathlib import Path
import pandas as pd

from src.evaluation.evaluate_models import save_test_comparison_plot
from src.utils.config import get_project_root


def test_save_test_comparison_plot(tmp_path: Path) -> None:
    dates = pd.date_range("2017-06-01", periods=10, freq="D")
    test_df = pd.DataFrame({"date": dates, "total_sales": [1000.0 + i * 10 for i in range(10)]})
    preds = {
        "ARIMA": pd.DataFrame({"date": dates, "predicted_sales": [990.0 + i * 10 for i in range(10)]}),
        "SARIMA": pd.DataFrame({"date": dates, "predicted_sales": [1005.0 + i * 10 for i in range(10)]}),
        "XGBoost": pd.DataFrame({"date": dates, "predicted_sales": [995.0 + i * 10 for i in range(10)]}),
    }
    out_png = tmp_path / "comparison.png"
    save_test_comparison_plot(test_df, preds, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 0


def test_evaluation_reports_valid_if_generated() -> None:
    reports_dir = get_project_root() / "reports"
    comp_path = reports_dir / "model_comparison.csv"
    fc_path = reports_dir / "future_forecasts_90d.csv"
    if comp_path.exists():
        comp = pd.read_csv(comp_path)
        assert set(comp["model"]) == {"ARIMA", "SARIMA", "XGBoost"}
        assert (comp["mae"] >= 0).all()
        assert (comp["rmse"] >= 0).all()
    if fc_path.exists():
        fc = pd.read_csv(fc_path)
        assert set(fc["model"]) == {"ARIMA", "SARIMA", "XGBoost"}
        assert len(fc) == 270  # 90 days x 3 models
