"""Smoke tests for Stage 9 Streamlit dashboard using Streamlit AppTest."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

from src.utils.config import get_project_root


def test_dashboard_renders_all_pages_without_errors() -> None:
    app_path = get_project_root() / "dashboard" / "app.py"
    assert app_path.is_file()

    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4

    for page_name in ["Sales Analysis", "Forecasting", "Model Comparison", "Business Insights"]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception raised on dashboard page: {page_name}"
