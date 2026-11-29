# Learning Notes — Milestone 1: Generic CSV Upload & Analytics

---

## 1. What Milestone 1 Adds

Milestone 1 extends the system from a single Kaggle demonstration pipeline into a dual-mode application supporting arbitrary user-uploaded CSV sales datasets without altering Kaggle artifacts:

* `src/data/generic_ingestion.py` — CSV parsing, heuristic column-mapping suggestions, non-destructive validation (`inspect_uploaded_dataset`), explicit user-driven preparation (`prepare_standardized_dataset`), and per-upload context IDs (`context_id`, `file_hash`).
* `src/analysis/generic_analytics.py` — KPI calculation, adaptive frequency trend views, conditional seasonality summaries, unified category/store breakdown (`compute_dimension_breakdown`), and data-backed insight bullets using the user's `metric_label`.
* `dashboard/generic_mode.py` & `dashboard/app.py` — isolated Streamlit upload workflow alongside the existing 5-page Kaggle Demo mode.

---

## 2. Why Validation & Isolation Are Separated from Kaggle Preprocessing

* **No rigid schema assumptions:** User CSVs have arbitrary column names (`order_date`, `gross_revenue`, `dept`, etc.), different frequencies (Daily, Weekly, Monthly, or Irregular), and optional category/store columns.
* **No silent zero-filling:** Unlike Kaggle's known Dec 25 store closures, missing dates in a user upload might represent closed weekends, incomplete exports, or irregular B2B orders. `inspect_uploaded_dataset()` reports gaps explicitly, and `prepare_standardized_dataset()` defaults to `leave_gaps` unless the user chooses `fill_zero`, `forward_fill`, or `linear_interpolate`.
* **Session isolation:** Each file upload is keyed by its SHA-256 `file_hash` inside `st.session_state["generic_upload_state"]`. Uploading a new CSV or changing mapping/options clears previous prepared results so stale charts cannot leak across runs, and nothing is written to `data/raw/` or `data/processed/`.
