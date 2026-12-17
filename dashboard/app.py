"""Interactive Streamlit Dashboard for the Sales Forecasting & Analytics System."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure repository root is on sys.path when launched via `streamlit run dashboard/app.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dashboard.generic_mode import STATE_KEY, render_generic_upload_mode
from src.data.generic_ingestion import MAX_UPLOAD_BYTES


st.set_page_config(
    page_title="Sales Forecasting & Analytics System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_sidebar() -> None:
    """Render workspace status and workflow guide in the sidebar."""
    upload_state = st.session_state.get(STATE_KEY, {})
    active_file = upload_state.get("filename") or "No file uploaded yet"
    prepared = upload_state.get("prepared")

    with st.sidebar:
        st.header("Workspace Status")
        st.caption(f"**Active Dataset:** `{active_file}`")
        if prepared is not None:
            st.caption(
                f"**Prepared Rows:** {len(prepared.detail_df):,} | "
                f"**Periods:** {len(prepared.series_df):,}"
            )
            st.caption(f"**Metric:** `{prepared.mapping.metric_label}`")

        st.markdown("---")
        max_upload_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        st.header("Workflow")
        st.markdown(
            f"1. **Upload & Preview** CSV (up to {max_upload_mb} MB)\n"
            "2. **Map Columns** (Date, Target, optional Category/Location)\n"
            "3. **Validate & Prepare** missing/duplicate handling\n"
            "4. **Explore Analytics** (Trends, Volatility, Seasonality, Breakdowns)\n"
            "5. **Forecast & Export** (Chronological CV, Diagnostics, CSV/MD)"
        )


def main() -> None:
    """Streamlit application entry point."""
    st.title("Sales Forecasting & Analytics System")
    render_generic_upload_mode()
    _render_sidebar()


if __name__ == "__main__":
    main()
