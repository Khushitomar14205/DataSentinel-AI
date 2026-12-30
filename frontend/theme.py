"""Dark enterprise theme: CSS injection, KPI cards and Plotly styling."""

import plotly.graph_objects as go
import streamlit as st

from utils.constants import COLOURS


def apply_theme() -> None:
    """Inject the custom CSS once per run."""
    c = COLOURS
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {c['background']}; color: {c['text']}; }}
        section[data-testid="stSidebar"] {{ background-color: {c['sidebar']}; }}
        section[data-testid="stSidebar"] * {{ color: {c['text']}; }}
        h1, h2, h3 {{ color: {c['text']}; font-family: 'Segoe UI', sans-serif; }}
        .kpi-card {{
            background-color: {c['card']};
            border: 1px solid {c['border']};
            border-radius: 14px;
            padding: 18px 16px;
            text-align: center;
            min-height: 118px;
        }}
        .kpi-label {{
            color: {c['muted']}; font-size: 0.82rem; font-weight: 600;
            letter-spacing: 0.06em; text-transform: uppercase;
        }}
        .kpi-value {{
            color: {c['text']}; font-size: 1.9rem; font-weight: 700;
            margin: 6px 0 2px 0;
        }}
        .kpi-note {{ color: {c['muted']}; font-size: 0.8rem; }}
        .panel {{
            background-color: {c['card']};
            border: 1px solid {c['border']};
            border-radius: 14px;
            padding: 20px;
            margin-bottom: 16px;
        }}
        .stButton > button {{
            background-color: {c['primary']}; color: white; border: none;
            border-radius: 10px; font-weight: 600; padding: 0.55rem 1.2rem;
        }}
        .stButton > button:hover {{ background-color: {c['secondary']}; color: #0B1120; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_figure(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply the shared dark styling to any Plotly figure."""
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor=COLOURS["card"],
        plot_bgcolor=COLOURS["card"],
        font=dict(color=COLOURS["text"], family="Segoe UI, sans-serif"),
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig
