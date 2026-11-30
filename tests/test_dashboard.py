"""Smoke and integration tests for Streamlit dashboard (Kaggle + Generic CSV modes)."""

import pandas as pd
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


def test_dashboard_generic_forecasting_exports_and_invalidation() -> None:
    app_path = get_project_root() / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45).run()
    assert not at.exception

    at.get("segmented_control")[0].select("Upload Your CSV").run()
    assert not at.exception

    # Upload 35-day series so Naive, Seasonal Naive, ARIMA, SARIMA, XGBoost can run
    lines = ["date,revenue"]
    for idx in range(35):
        day = (pd.Timestamp("2024-01-01") + pd.DateOffset(days=idx)).strftime("%Y-%m-%d")
        val = 200.0 + idx * 4.0 + (idx % 7) * 15.0
        lines.append(f"{day},{val:.2f}")
    csv_fc = "\n".join(lines).encode("utf-8")

    at.file_uploader[0].upload("fc_test.csv", csv_fc).run()
    assert not at.exception

    prepare_btn = [b for b in at.button if "Prepare & Analyze" in b.label][0]
    prepare_btn.click().run()
    assert not at.exception

    fc_btn = [b for b in at.button if "Run Forecasting & Model Comparison" in b.label][0]
    fc_btn.click().run()
    assert not at.exception
    assert any("Selected Model:" in s.value for s in at.success)
    assert any("Forecast Reliability:" in (el.value) for el in [*at.success, *at.warning, *at.error])
    assert any("Mean Residual" in m.label for m in at.metric)

    # Verify all 3 download buttons exist (Forecast CSV, Model Comparison CSV, Report)
    dl_buttons = at.get("download_button")
    assert len(dl_buttons) == 3

    # Changing horizon must invalidate stale forecast results until re-run
    horizon_boxes = [sb for sb in at.selectbox if "Forecast horizon" in sb.label]
    assert len(horizon_boxes) == 1
    horizon_boxes[0].select(14).run()
    assert not at.exception
    assert any("changed" in info.value.lower() for info in at.info)

    # Uploading a new file must wipe previous forecasting results
    csv_new = b"date,revenue\n2024-05-01,10\n2024-05-02,12\n"
    at.file_uploader[0].upload("new_short.csv", csv_new).run()
    assert not at.exception
    assert not any("Selected Model:" in s.value for s in at.success)


def test_dashboard_blocks_house_prices_without_date_and_invalidates_mapping_change() -> None:
    app_path = get_project_root() / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45).run()
    at.get("segmented_control")[0].select("Upload Your CSV").run()

    # 1. CSV with no date column (like House Prices with Maids_Room, Balcony, Location)
    house_csv = (
        b"Maids_Room,Balcony,Location,Price\n"
        b"0,0,CityA,250000\n"
        b"1,1,CityB,310000\n"
        b"2,0,CityA,275000\n"
        b"1,1,CityC,400000\n"
    )
    at.file_uploader[0].upload("house_prices.csv", house_csv).run()
    assert not at.exception
    assert any("No valid date column found" in err.value for err in at.error)
    assert not any("Prepare & Analyze" in b.label for b in at.button)

    # 2. CSV with two targets on different scales: changing target mapping after forecast invalidates & rescales
    lines = ["date,small_qty,big_rev"]
    for idx in range(25):
        day = (pd.Timestamp("2024-01-01") + pd.DateOffset(days=idx)).strftime("%Y-%m-%d")
        lines.append(f"{day},{10 + idx},{100000 + idx * 1000}")
    two_target_csv = "\n".join(lines).encode("utf-8")

    at.file_uploader[0].upload("two_targets.csv", two_target_csv).run()
    assert not at.exception

    target_box = [sb for sb in at.selectbox if "Target / Metric column" in sb.label][0]
    target_box.select("small_qty").run()
    [b for b in at.button if "Prepare & Analyze" in b.label][0].click().run()
    [b for b in at.button if "Run Forecasting & Model Comparison" in b.label][0].click().run()
    assert not at.exception
    assert any("Selected Model:" in s.value for s in at.success)

    # Switch target mapping to big_rev -> stale analytics & forecast must invalidate
    target_box = [sb for sb in at.selectbox if "Target / Metric column" in sb.label][0]
    target_box.select("big_rev").run()
    assert not at.exception
    assert not any("Selected Model:" in s.value for s in at.success)

    [b for b in at.button if "Prepare & Analyze" in b.label][0].click().run()
    [b for b in at.button if "Run Forecasting & Model Comparison" in b.label][0].click().run()
    assert not at.exception
    assert any("Selected Model:" in s.value for s in at.success)
