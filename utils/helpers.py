"""Small formatting helpers shared across pages."""

import pandas as pd


def format_number(value) -> str:
    """1234567 -> '1,234,567'. Non-numbers pass through as text."""
    if value is None:
        return "—"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def format_percent(part: float, whole: float) -> str:
    if not whole:
        return "0.0%"
    return f"{100.0 * part / whole:.1f}%"


def memory_usage_mb(df: pd.DataFrame) -> float:
    """Deep memory usage of a DataFrame in megabytes."""
    return float(df.memory_usage(deep=True).sum()) / (1024 * 1024)
