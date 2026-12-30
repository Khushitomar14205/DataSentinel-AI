"""Interactive cleaning operations with undo (Phase 5).

Every operation is a pure function: it takes a DataFrame and returns
(new_dataframe, affected_count, description). The original dataset is never
mutated. The CleaningSession wraps operations with an undo stack (copies of
previous states) and a history log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from core.data_profiler import missing_mask
from core.quality_engine import _normalise_category, outlier_masks
from utils.validators import numeric_coercion, parse_dates


@dataclass
class CleaningResult:
    df: pd.DataFrame
    affected: int
    description: str


# --------------------------------------------------------------------------
# Missing values
# --------------------------------------------------------------------------

def impute_missing(df, column, strategy="median", constant=None) -> CleaningResult:
    result = df.copy()
    mask = missing_mask(result[column])
    affected = int(mask.sum())
    if strategy in ("mean", "median"):
        values = numeric_coercion(result[column])
        fill = values.mean() if strategy == "mean" else values.median()
        result[column] = values.fillna(fill)
        label = f"{strategy} ({fill:.4g})"
    elif strategy == "mode":
        mode = result.loc[~mask, column].mode()
        fill = mode.iloc[0] if not mode.empty else "Unknown"
        result.loc[mask, column] = fill
        label = f"mode ('{fill}')"
    elif strategy == "constant":
        fill = constant if constant is not None else "Unknown"
        result.loc[mask, column] = fill
        label = f"constant ('{fill}')"
    elif strategy in ("ffill", "bfill"):
        result[column] = result[column].mask(mask)
        result[column] = getattr(result[column], strategy)()
        # Edge values with nothing to fill from stay missing; count honestly.
        affected = int(mask.sum() - missing_mask(result[column]).sum())
        label = "forward fill" if strategy == "ffill" else "backward fill"
    else:
        raise ValueError(f"Unknown imputation strategy: {strategy}")
    return CleaningResult(
        result, affected,
        f"Imputed {affected} missing values in '{column}' with {label}.",
    )


def drop_missing_rows(df, column=None) -> CleaningResult:
    if column:
        mask = missing_mask(df[column])
        where = f" in '{column}'"
    else:
        mask = df.apply(missing_mask).any(axis=1)
        where = ""
    return CleaningResult(
        df.loc[~mask].reset_index(drop=True), int(mask.sum()),
        f"Dropped {int(mask.sum())} rows with missing values{where}.",
    )


def drop_column(df, column) -> CleaningResult:
    return CleaningResult(
        df.drop(columns=[column]), len(df), f"Dropped column '{column}'."
    )


# --------------------------------------------------------------------------
# Duplicates
# --------------------------------------------------------------------------

def remove_duplicates(df, columns=None, keep="first") -> CleaningResult:
    mask = df.duplicated(subset=columns, keep=keep)
    scope = f" on {columns}" if columns else ""
    return CleaningResult(
        df.loc[~mask].reset_index(drop=True), int(mask.sum()),
        f"Removed {int(mask.sum())} duplicate rows{scope} (kept {keep}).",
    )


# --------------------------------------------------------------------------
# Outliers
# --------------------------------------------------------------------------

def handle_outliers(df, column, strategy="cap") -> CleaningResult:
    result = df.copy()
    values = numeric_coercion(result[column])
    mask = outlier_masks(values)["iqr"]
    affected = int(mask.sum())
    if strategy == "remove":
        return CleaningResult(
            result.loc[~mask].reset_index(drop=True), affected,
            f"Removed {affected} IQR-outlier rows from '{column}'.",
        )
    if strategy == "flag":
        result[f"{column}_outlier_flag"] = mask
        return CleaningResult(
            result, affected,
            f"Flagged {affected} outliers in '{column}' "
            f"(new column '{column}_outlier_flag'); values retained.",
        )
    if strategy in ("cap", "winsorize"):
        if strategy == "cap":
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            label = f"IQR fences [{low:.4g}, {high:.4g}]"
        else:
            low, high = values.quantile([0.01, 0.99])
            label = f"1st/99th percentiles [{low:.4g}, {high:.4g}]"
            affected = int(((values < low) | (values > high)).sum())
        result[column] = values.clip(lower=low, upper=high)
        return CleaningResult(
            result, affected,
            f"Capped {affected} outlier values in '{column}' at {label}.",
        )
    raise ValueError(f"Unknown outlier strategy: {strategy}")


# --------------------------------------------------------------------------
# Standardisation
# --------------------------------------------------------------------------

def strip_whitespace(df, column=None) -> CleaningResult:
    result = df.copy()
    columns = [column] if column else [
        c for c in result.columns
        if pd.api.types.is_string_dtype(result[c]) or result[c].dtype == object
    ]
    affected = 0
    for col in columns:
        text = result[col].astype("string")
        changed = text.str.strip().ne(text).fillna(False)
        affected += int(changed.sum())
        result[col] = text.str.strip()
    scope = f"'{column}'" if column else "all text columns"
    return CleaningResult(
        result, affected, f"Stripped whitespace from {affected} values in {scope}."
    )


def standardise_capitalisation(df, column, style="title") -> CleaningResult:
    result = df.copy()
    text = result[column].astype("string")
    transformed = getattr(text.str, style)()
    affected = int(transformed.ne(text).fillna(False).sum())
    result[column] = transformed
    return CleaningResult(
        result, affected,
        f"Applied {style} case to {affected} values in '{column}'.",
    )


def normalise_categories(df, column) -> CleaningResult:
    """Map every spelling variant to the most frequent spelling of its group
    (case/whitespace/synonym normalisation — see quality_engine)."""
    result = df.copy()
    counts = result[column].astype(str).value_counts()
    groups: dict[str, list[str]] = {}
    for value in result[column].dropna().astype(str).unique():
        groups.setdefault(_normalise_category(value), []).append(value)
    mapping = {}
    for variants in groups.values():
        canonical = max(variants, key=lambda v: counts.get(v, 0)).strip()
        for variant in variants:
            if variant != canonical:
                mapping[variant] = canonical
    mask = result[column].astype(str).isin(mapping)
    result.loc[mask, column] = result.loc[mask, column].astype(str).map(mapping)
    return CleaningResult(
        result, int(mask.sum()),
        f"Normalised {int(mask.sum())} category values in '{column}' "
        f"({len(mapping)} variant spellings mapped to canonical forms).",
    )


def standardise_dates(df, column) -> CleaningResult:
    result = df.copy()
    parsed = parse_dates(result[column])
    invalid = parsed.isna() & ~missing_mask(result[column])
    result[column] = parsed.dt.strftime("%Y-%m-%d")
    return CleaningResult(
        result, int(invalid.sum()),
        f"Standardised '{column}' to YYYY-MM-DD; {int(invalid.sum())} "
        "unparseable dates became missing.",
    )


def convert_type(df, column, target="numeric") -> CleaningResult:
    result = df.copy()
    before_missing = int(missing_mask(result[column]).sum())
    if target == "numeric":
        result[column] = numeric_coercion(result[column])
    elif target == "datetime":
        result[column] = parse_dates(result[column])
    elif target == "string":
        result[column] = result[column].astype("string")
    else:
        raise ValueError(f"Unknown target type: {target}")
    new_missing = int(result[column].isna().sum()) - before_missing
    return CleaningResult(
        result, max(new_missing, 0),
        f"Converted '{column}' to {target}; {max(new_missing, 0)} values "
        "could not be converted and became missing.",
    )


def set_invalid_to_missing(df, column, mask) -> CleaningResult:
    result = df.copy()
    result.loc[mask, column] = pd.NA
    return CleaningResult(
        result, int(mask.sum()),
        f"Set {int(mask.sum())} invalid values in '{column}' to missing.",
    )


# --------------------------------------------------------------------------
# Session: undo stack + history
# --------------------------------------------------------------------------

@dataclass
class CleaningSession:
    """Holds the working copy; the original DataFrame is never mutated."""

    original: pd.DataFrame
    current: pd.DataFrame = field(init=False)
    undo_stack: list = field(default_factory=list)
    history: list = field(default_factory=list)

    def __post_init__(self):
        self.current = self.original.copy()

    def apply(self, result: CleaningResult) -> None:
        self.undo_stack.append(self.current.copy())
        self.current = result.df
        self.history.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "operation": result.description,
            "affected": result.affected,
            "rows_after": len(result.df),
            "columns_after": result.df.shape[1],
        })

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        self.current = self.undo_stack.pop()
        self.history.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "operation": "Undo last operation",
            "affected": 0,
            "rows_after": len(self.current),
            "columns_after": self.current.shape[1],
        })
        return True

    def reset(self) -> None:
        self.undo_stack.append(self.current.copy())
        self.current = self.original.copy()
        self.history.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "operation": "Reset to original dataset",
            "affected": 0,
            "rows_after": len(self.current),
            "columns_after": self.current.shape[1],
        })
