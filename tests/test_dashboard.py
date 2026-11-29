"""Smoke and integration tests for Streamlit dashboard (Kaggle + Generic CSV modes)."""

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


def test_dashboard_generic_upload_mode_and_isolation() -> None:
    app_path = get_project_root() / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not at.exception

    # Switch to generic CSV upload mode
    at.get("segmented_control")[0].select("Upload Your CSV").run()
    assert not at.exception
    assert at.header[0].value == "Upload Your Own Sales CSV"

    # Upload first dataset without optional columns
    csv_a = (
        "date,revenue\n"
        + "\n".join(f"2024-01-{day:02d},{100 + day}" for day in range(1, 21))
    ).encode("utf-8")
    at.file_uploader[0].upload("sales_a.csv", csv_a).run()
    assert not at.exception

    prepare_btns = [b for b in at.button if "Prepare & Analyze" in b.label]
    assert len(prepare_btns) == 1
    prepare_btns[0].click().run()
    assert not at.exception
    assert any("Analytics Summary" in sub.value for sub in at.subheader)

    # Upload a different dataset (with category & store) and ensure isolation resets old results
    csv_b = (
        b"order_date,units,category,store\n"
        b"2024-02-01,25,Books,East\n"
        b"2024-02-02,30,Music,West\n"
        b"2024-02-03,40,Books,East\n"
    )
    at.file_uploader[0].upload("sales_b.csv", csv_b).run()
    assert not at.exception
    assert not any("sales_a.csv" in sub.value for sub in at.subheader)

    prepare_btns_b = [b for b in at.button if "Prepare & Analyze" in b.label]
    prepare_btns_b[0].click().run()
    assert not at.exception
    assert any("sales_b.csv" in sub.value for sub in at.subheader)

    # Switch back to Kaggle Demo mode and verify it still works cleanly
    at.get("segmented_control")[0].select("Kaggle Demo").run()
    assert not at.exception
    assert at.header[0].value == "Executive Overview"
