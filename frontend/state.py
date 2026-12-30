"""Session-state helpers shared by pages.

Derived results (audit, anomalies, cleaning, drift) are cached in session
state and invalidated whenever a new dataset is loaded.
"""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from core.audit import run_audit
from core.cleaning_engine import CleaningSession

DERIVED_KEYS = [
    "audit_results", "anomaly_results", "cleaning_session",
    "drift_results", "recommendation_decisions",
]


def reset_derived() -> None:
    for key in DERIVED_KEYS:
        st.session_state.pop(key, None)


def log_history(event: str) -> None:
    history = st.session_state.setdefault("analysis_history", [])
    history.append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": st.session_state.get("dataset_name", "—"),
        "event": event,
    })


def ensure_audit() -> dict | None:
    """Return the cached audit, computing it on first use."""
    df = st.session_state.get("df")
    if df is None:
        return None
    if "audit_results" not in st.session_state:
        with st.spinner("Running data audit (profiling + quality checks)..."):
            st.session_state["audit_results"] = run_audit(df)
        log_history("Ran complete data audit")
    return st.session_state["audit_results"]


def get_cleaning_session() -> CleaningSession | None:
    df = st.session_state.get("df")
    if df is None:
        return None
    if "cleaning_session" not in st.session_state:
        st.session_state["cleaning_session"] = CleaningSession(df)
    return st.session_state["cleaning_session"]
