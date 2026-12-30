"""Dataset loading and validation.

Business logic only — no Streamlit code lives here, so every function can be
unit-tested without launching the app (Phase 6 tests rely on this).
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from utils.constants import MAX_UPLOAD_MB, SAMPLE_DIR, SUPPORTED_EXTENSIONS


class DatasetLoadError(Exception):
    """Raised when a file cannot be turned into a usable DataFrame."""


def load_dataset(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse uploaded bytes into a DataFrame based on the file extension.

    Raises DatasetLoadError with a user-readable message for empty files,
    unsupported formats, corrupted content or header-less data.
    """
    if not file_bytes:
        raise DatasetLoadError("The file is empty (0 bytes).")

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise DatasetLoadError(
            f"File is {size_mb:.1f} MB — the limit is {MAX_UPLOAD_MB} MB."
        )

    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in SUPPORTED_EXTENSIONS:
        raise DatasetLoadError(
            f"Unsupported format '.{ext}'. Supported: "
            + ", ".join(SUPPORTED_EXTENSIONS)
            + "."
        )

    buffer = io.BytesIO(file_bytes)
    try:
        if ext == "csv":
            df = _read_csv(buffer)
        elif ext in ("xlsx", "xls"):
            df = pd.read_excel(buffer)
        elif ext == "json":
            df = pd.read_json(buffer)
        else:  # parquet
            df = pd.read_parquet(buffer)
    except DatasetLoadError:
        raise
    except Exception as exc:  # corrupted file, wrong format, bad encoding...
        raise DatasetLoadError(f"Could not parse '{filename}': {exc}") from exc

    return _validate(df, filename)


def _read_csv(buffer: io.BytesIO) -> pd.DataFrame:
    """CSV with encoding fallback: UTF-8 first, then latin-1."""
    try:
        return pd.read_csv(buffer, encoding="utf-8")
    except UnicodeDecodeError:
        buffer.seek(0)
        return pd.read_csv(buffer, encoding="latin-1")


def _validate(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    if df is None or df.shape[1] == 0:
        raise DatasetLoadError(f"'{filename}' contains no columns.")
    if df.shape[0] == 0:
        raise DatasetLoadError(f"'{filename}' has headers but no data rows.")
    # Normalise column names to strings so every later step can rely on it.
    df.columns = [str(c).strip() for c in df.columns]
    if any(c == "" or c.lower().startswith("unnamed") for c in df.columns):
        raise DatasetLoadError(
            "Some columns have no header. Please add a header row and retry."
        )
    return df


def list_sample_datasets() -> dict[str, Path]:
    """Map of display name -> CSV path for the built-in synthetic samples."""
    samples = {
        "Customer Dataset (synthetic)": SAMPLE_DIR / "customer_dataset.csv",
        "Retail Sales Dataset (synthetic)": SAMPLE_DIR / "retail_sales_dataset.csv",
        "Employee Dataset (synthetic)": SAMPLE_DIR / "employee_dataset.csv",
    }
    return {name: path for name, path in samples.items() if path.exists()}


def load_sample_dataset(path: Path) -> pd.DataFrame:
    return _validate(pd.read_csv(path), path.name)
