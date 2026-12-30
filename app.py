"""DataSentinel AI — application entry point.

Run locally:
    streamlit run app.py

This file only wires navigation to page modules. All business logic lives in
core/ and ml/, all presentation in frontend/, so each piece can be explained
and tested independently.
"""

import streamlit as st

from frontend import (
    anomaly, cleaning, dashboard, drift_reports, profiling_quality, upload,
)
from frontend.theme import apply_theme
from utils.constants import APP_NAME, APP_TAGLINE

PAGES = {
    "🛡️ Overview Dashboard": dashboard.render,
    "📤 Upload Dataset": upload.render,
    "🔍 Profiling & Quality": profiling_quality.render,
    "🚨 Anomaly Detection": anomaly.render,
    "🧹 Cleaning Studio": cleaning.render,
    "📈 Drift & Reports": drift_reports.render,
}


def main() -> None:
    st.set_page_config(
        page_title=APP_NAME,
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()

    with st.sidebar:
        st.markdown(f"## 🛡️ {APP_NAME}")
        st.caption(APP_TAGLINE)
        st.divider()
        page = st.radio("Navigation", list(PAGES.keys()),
                        label_visibility="collapsed")
        st.divider()
        df = st.session_state.get("df")
        if df is not None:
            st.success(
                f"Dataset loaded: {st.session_state.get('dataset_name')}\n\n"
                f"{len(df):,} rows × {df.shape[1]} columns"
            )
        else:
            st.info("No dataset loaded yet.")

    PAGES[page]()


if __name__ == "__main__":
    main()
