"""Anomaly Detection page (Phase 4).

Isolation Forest vs Local Outlier Factor with configurable parameters,
score distributions, suspicious records with feature-deviation explanations,
and flagged-record downloads.
"""

import numpy as np
import plotly.express as px
import streamlit as st

from core.anomaly_detector import detect_anomalies
from frontend.state import ensure_audit, log_history
from frontend.theme import kpi_card, style_figure
from utils.constants import COLOURS


def render() -> None:
    st.title("🚨 Anomaly Detection")
    df = st.session_state.get("df")
    if df is None:
        st.info("Load a dataset first (Upload Dataset page).")
        return
    audit = ensure_audit()

    st.caption(
        "Unsupervised ML: records are ranked by unusualness. Flagged records "
        "are suspicious, not proven errors. Contamination is your assumed "
        "fraction of anomalies and sets the flagging threshold."
    )
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        contamination = st.slider(
            "Contamination", 0.01, 0.25, 0.05, 0.01,
            help="Assumed fraction of anomalous records.",
        )
    with col2:
        n_estimators = st.slider("Isolation Forest trees", 50, 500, 200, 50)
    with col3:
        n_neighbors = st.slider("LOF neighbours", 5, 50, 20, 1)
    with col4:
        random_state = st.number_input("Random state", value=42, step=1)

    if st.button("▶ Run anomaly detection", type="primary"):
        with st.spinner("Training Isolation Forest and LOF..."):
            try:
                st.session_state["anomaly_results"] = detect_anomalies(
                    df, audit["profile"],
                    contamination=contamination,
                    n_estimators=int(n_estimators),
                    n_neighbors=int(n_neighbors),
                    random_state=int(random_state),
                )
                log_history(
                    f"Ran anomaly detection (contamination={contamination})"
                )
            except ValueError as exc:
                st.error(str(exc))

    result = st.session_state.get("anomaly_results")
    if result is None:
        st.info("Configure the parameters and run detection.")
        return

    comparison = result["comparison"]
    selection = result["selection"]
    st.write(
        f"**Features used:** numeric {selection['numeric'] or '—'} · "
        f"categorical {selection['categorical'] or '—'}"
    )
    if selection["excluded"]:
        st.caption(
            "Excluded: "
            + "; ".join(f"{k} ({v})" for k, v in selection["excluded"].items())
        )

    cols = st.columns(5)
    cards = [
        ("Total Records", f"{result['total_records']:,}", ""),
        ("Isolation Forest", str(comparison["first_count"]), "flagged"),
        ("LOF", str(comparison["second_count"]), "flagged"),
        ("Flagged by Both", str(comparison["both_flagged"]),
         "highest confidence"),
        ("Overlap (Jaccard)", str(comparison["jaccard_overlap"]),
         "agreement"),
    ]
    for col, (label, value, note) in zip(cols, cards):
        with col:
            kpi_card(label, value, note)
    st.write("")

    left, right = st.columns(2)
    for container, key, title in (
        (left, "isolation_forest", "Isolation Forest scores"),
        (right, "lof", "LOF scores"),
    ):
        with container:
            scores = result[key]["scores"]
            mask = result[key]["anomaly_mask"]
            fig = px.histogram(
                x=scores, nbins=40,
                color=np.where(mask, "Anomaly", "Normal"),
                color_discrete_map={
                    "Anomaly": COLOURS["critical"],
                    "Normal": COLOURS["primary"],
                },
                labels={"x": "Anomaly score (higher = stranger)",
                        "count": "Records", "color": ""},
            )
            st.plotly_chart(style_figure(fig, title), width="stretch")

    tab_if, tab_lof = st.tabs(["Isolation Forest flagged", "LOF flagged"])
    for tab, frame_key, filename in (
        (tab_if, "isolation_flagged", "isolation_forest_anomalies.csv"),
        (tab_lof, "lof_flagged", "lof_anomalies.csv"),
    ):
        with tab:
            frame = result[frame_key]
            st.dataframe(frame, width="stretch")
            st.download_button(
                "⬇ Download flagged records (CSV)",
                frame.to_csv(index=False).encode(),
                file_name=filename, mime="text/csv",
                key=f"download_{filename}",
            )
