"""Field-level validators used by the quality engine (Phase 2).

Pure functions, no Streamlit. Each returns values aligned with the input so
callers can count and sample the failing rows.
"""

from __future__ import annotations

import re

import pandas as pd

# Pragmatic email check: something@something.tld with no spaces. Not a full
# RFC 5322 parser — it catches the mistakes real datasets contain (missing @,
# missing domain, spaces) without rejecting valid addresses.
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")

# Loose international phone: optional +, separators allowed, 7-15 digits.
PHONE_PATTERN = re.compile(r"^\+?[\d\s\-()]{7,20}$")


def is_valid_email(value) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return bool(EMAIL_PATTERN.match(str(value).strip()))


def email_validity(series: pd.Series) -> pd.Series:
    """True where the value looks like an email. Missing counts as invalid;
    callers that treat missing separately should mask NaNs first."""
    return series.map(is_valid_email)


def is_valid_phone(value) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    text = str(value).strip()
    digits = re.sub(r"\D", "", text)
    return bool(PHONE_PATTERN.match(text)) and 7 <= len(digits) <= 15


def parse_dates(series: pd.Series) -> pd.Series:
    """Best-effort date parsing; unparseable values become NaT.

    format='mixed' lets one column contain both 2024-01-05 and 05/01/2024.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    return pd.to_datetime(series.astype("string"), errors="coerce", format="mixed")


def numeric_coercion(series: pd.Series) -> pd.Series:
    """Values converted to numbers; non-numeric entries become NaN."""
    return pd.to_numeric(series, errors="coerce")


def looks_like_email_column(name: str, series: pd.Series) -> bool:
    if "email" in name.lower() or "e-mail" in name.lower():
        return True
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return False
    return float(non_null.str.contains("@", regex=False).mean()) > 0.5


def looks_like_date_column(name: str) -> bool:
    lowered = name.lower()
    return any(
        token in lowered for token in ("date", "time", "timestamp", "_at", "dob")
    )
