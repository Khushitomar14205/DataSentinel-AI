"""Overview Dashboard page (Phases 1-4).

Live KPI cards, quality-score gauge with dimension breakdown, severity and
column-quality charts, automated insights from the real audit, and the
anomaly count once detection has been run.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.data_profiler import correlation_matrix
from frontend.profiling_quality import SEVERITY_COLOURS
from frontend.state import ensure_audit
from frontend.theme import kpi_card, style_figure
from utils.constants import COLOURS
from utils.helpers import format_number, format_percent, memory_usage_mb


def _gauge(score: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "/100"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": COLOURS["primary"]},
            "steps": [
                {"range": [0, 40], "color": COLOURS["critical"]},
                {"range": [40, 60], "color": "#F97316"},
                {"range": [60, 75], "color": COLOURS["warning"]},
                {"range": [75, 90], "color": "#84CC16"},
                {"range": [90, 100], "color": COLOURS["success"]},
            ],
        },
    ))
    return style_figure(fig, "Overall Data Quality Score")


def render() -> None:
    st.title("🛡️ Overview Dashboard")
    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        st.info(
            "No dataset loaded yet. Go to **Upload Dataset** to upload a file "
            "or load one of the built-in synthetic sample datasets."
        )
        return

    audit = ensure_audit()
    score = audit["score"]
    anomaly = st.session_state.get("anomaly_results")
    name = st.session_state.get("dataset_name", "Dataset")
    st.caption(
        f"Current dataset: **{name}** · {format_number(len(df))} rows · "
        f"{df.shape[1]} columns · {memory_usage_mb(df):.2f} MB in memory"
    )

    missing_cells = audit["profile"]["missing_cells"]
    total_cells = int(df.shape[0] * df.shape[1])
    duplicate_rows = audit["profile"]["duplicate_rows"]
    if anomaly:
        anomaly_value = str(anomaly["comparison"]["either_flagged"])
        anomaly_note = "flagged by IF or LOF"
    else:
        anomaly_value, anomaly_note = "—", "run Anomaly Detection"

    cols = st.columns(6)
    cards = [
        ("Total Records", format_number(len(df)), ""),
        ("Total Columns", format_number(df.shape[1]), ""),
        ("Missing Values", format_number(missing_cells),
         format_percent(missing_cells, total_cells) + " of cells"),
        ("Duplicate Records", format_number(duplicate_rows),
         format_percent(duplicate_rows, len(df)) + " of rows"),
        ("Data Quality Score", f"{score['overall']}",
         score["classification"]),
        ("Anomalies Detected", anomaly_value, anomaly_note),
    ]
    for col, (label, value, note) in zip(cols, cards):
        with col:
            kpi_card(label, value, note)
    st.write("")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(_gauge(score["overall"]), width="stretch")
    with right:
        dimensions = score["dimensions"]
        fig = px.bar(
            x=list(dimensions.values()),
            y=[d.replace("_", " ").title() for d in dimensions],
            orientation="h", range_x=[0, 100],
            labels={"x": "Score", "y": "Dimension"},
            color_discrete_sequence=[COLOURS["secondary"]],
        )
        st.plotly_chart(style_figure(fig, "Quality by Dimension"),
                        width="stretch")

    left, right = st.columns(2)
    with left:
        counts = audit["severity_counts"]
        fig = px.bar(
            x=list(counts.keys()), y=list(counts.values()),
            labels={"x": "Severity", "y": "Issues"},
            color=list(counts.keys()),
            color_discrete_map=SEVERITY_COLOURS,
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_figure(fig, "Issue Severity Distribution"),
                        width="stretch")
    with right:
        column_scores = score["column_scores"]
        fig = px.bar(
            x=list(column_scores.values()), y=list(column_scores.keys()),
            orientation="h", range_x=[0, 100],
            labels={"x": "Quality score", "y": "Column"},
            color_discrete_sequence=[COLOURS["primary"]],
        )
        st.plotly_chart(style_figure(fig, "Column-wise Quality Scores"),
                        width="stretch")

    left, right = st.columns(2)
    with left:
        missing_by_col = pd.Series({
            name: prof["missing"]
            for name, prof in audit["profile"]["column_profiles"].items()
            if prof["missing"] > 0
        }).sort_values(ascending=False)
        if missing_by_col.empty:
            st.success("No missing values in any column.")
        else:
            fig = px.bar(
                x=missing_by_col.values, y=missing_by_col.index,
                orientation="h",
                labels={"x": "Missing values", "y": "Column"},
                color_discrete_sequence=[COLOURS["warning"]],
            )
            st.plotly_chart(style_figure(fig, "Missing Values by Column"),
                            width="stretch")
    with right:
        type_counts = audit["profile"]["type_counts"]
        fig = px.pie(
            names=list(type_counts.keys()), values=list(type_counts.values()),
            hole=0.45,
            color_discrete_sequence=[
                COLOURS["primary"], COLOURS["secondary"],
                COLOURS["success"], COLOURS["warning"], "#F97316",
            ],
        )
        st.plotly_chart(style_figure(fig, "Column Type Distribution"),
                        width="stretch")

    corr = correlation_matrix(df, audit["profile"])
    if not corr.empty:
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        )
        st.plotly_chart(
            style_figure(fig, "Numerical Correlation Heatmap"),
            width="stretch",
        )

    st.subheader("Automated insights")
    for insight in audit["insights"]:
        st.markdown(f"- {insight}")
    st.caption(score["methodology"])

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), width="stretch")
