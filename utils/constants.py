"""Shared constants for DataSentinel AI: colours, paths and app metadata."""

from pathlib import Path

APP_NAME = "DataSentinel AI"
APP_TAGLINE = "Intelligent Data Quality Auditor & Anomaly Detection Platform"

# Project root = parent of the utils/ folder this file lives in.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Dark enterprise palette (from the project specification).
COLOURS = {
    "background": "#0B1120",
    "sidebar": "#111827",
    "card": "#172033",
    "primary": "#6366F1",
    "secondary": "#38BDF8",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "critical": "#EF4444",
    "text": "#E5E7EB",
    "muted": "#94A3B8",
    "border": "#26314D",
}

SUPPORTED_EXTENSIONS = ["csv", "xlsx", "xls", "json", "parquet"]
MAX_UPLOAD_MB = 200

# Values that mean "missing" even though the cell is not technically empty.
MISSING_TOKENS = {"", "na", "n/a", "null", "none", "unknown", "-", "--"}
