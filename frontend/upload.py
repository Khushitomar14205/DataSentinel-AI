"""Upload Dataset page (Phase 1).

Supports real file upload (CSV / XLSX / XLS / JSON / Parquet) plus the three
built-in synthetic sample datasets. The loaded DataFrame is stored in session
state so navigating between pages never resets it.
"""

import streamlit as st

from core.data_loader import (
    DatasetLoadError,
    list_sample_datasets,
    load_dataset,
    load_sample_dataset,
)
from frontend.state import ensure_audit, log_history, reset_derived
from utils.constants import SUPPORTED_EXTENSIONS
from utils.helpers import format_number, memory_usage_mb


def _store(df, name: str) -> None:
    st.session_state["df"] = df
    st.session_state["dataset_name"] = name
    # A new dataset invalidates every derived result.
    reset_derived()
    log_history(f"Loaded dataset '{name}'")


def render() -> None:
    st.title("📤 Upload Dataset")

    uploaded = st.file_uploader(
        "Drag and drop a dataset (CSV, XLSX, XLS, JSON or Parquet)",
        type=SUPPORTED_EXTENSIONS,
    )
    if uploaded is not None:
        try:
            with st.spinner(f"Reading {uploaded.name} ..."):
                df = load_dataset(uploaded.getvalue(), uploaded.name)
            _store(df, uploaded.name)
            st.success(
                f"Loaded **{uploaded.name}** — {format_number(len(df))} rows × "
                f"{df.shape[1]} columns · {uploaded.size / 1024:.1f} KB on disk · "
                f"{memory_usage_mb(df):.2f} MB in memory."
            )
        except DatasetLoadError as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("Or try a built-in sample dataset")
    st.caption(
        "Synthetic data generated for demonstration, with realistic quality "
        "issues planted on purpose (missing values, duplicates, inconsistent "
        "categories, invalid emails/dates, outliers)."
    )
    samples = list_sample_datasets()
    if not samples:
        st.warning(
            "Sample datasets not generated yet. Run:  python -m utils.sample_data"
        )
    cols = st.columns(max(len(samples), 1))
    for col, (name, path) in zip(cols, samples.items()):
        with col:
            if st.button(name, width="stretch"):
                _store(load_sample_dataset(path), name)
                st.success(f"Loaded {name}. Open the Overview Dashboard.")

    df = st.session_state.get("df")
    if df is not None:
        st.divider()
        st.subheader("Current dataset")
        st.write(
            f"**{st.session_state.get('dataset_name')}** — "
            f"{format_number(len(df))} rows × {df.shape[1]} columns"
        )
        st.write("Columns:", ", ".join(df.columns))
        st.dataframe(df.head(10), width="stretch")
        if st.button("▶ RUN COMPLETE DATA AUDIT", type="primary"):
            reset_derived()
            audit = ensure_audit()
            score = audit["score"]
            st.success(
                f"Audit complete: quality score **{score['overall']}/100 "
                f"({score['classification']})**, "
                f"{len(audit['issues'])} issues found. See the Overview "
                "Dashboard and Profiling & Quality pages."
            )
