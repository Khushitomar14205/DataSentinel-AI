"""Phase 6 report-generation tests."""

import io

import pandas as pd

from core.anomaly_detector import detect_anomalies
from core.audit import run_audit
from core.drift_detector import compare_datasets
from core.report_generator import (
    generate_excel_report, generate_issues_csv, generate_pdf_report,
)
from utils.sample_data import make_customer_dataset


def _audit_and_extras():
    df = make_customer_dataset(300)
    audit = run_audit(df)
    anomaly = detect_anomalies(df, audit["profile"])
    drift = compare_datasets(df, df.copy())
    history = [{"time": "10:00:00", "operation": "Removed duplicates",
                "affected": 3, "rows_after": len(df), "columns_after": 8}]
    return df, audit, anomaly, drift, history


def test_excel_report_sheets():
    _, audit, anomaly, drift, history = _audit_and_extras()
    data = generate_excel_report("Customer", audit, anomaly, history, drift)
    sheets = pd.ExcelFile(io.BytesIO(data)).sheet_names
    assert {"Summary", "Profiling", "Issues", "Recommendations",
            "Anomalies_IF", "Anomalies_LOF", "Cleaning_History",
            "Drift"} <= set(sheets)


def test_issues_csv_matches_issue_count():
    _, audit, *_ = _audit_and_extras()
    frame = pd.read_csv(io.BytesIO(generate_issues_csv(audit)))
    assert len(frame) == len(audit["issues"])


def test_pdf_report_is_a_pdf():
    _, audit, anomaly, drift, history = _audit_and_extras()
    data = generate_pdf_report("Customer", audit, anomaly, history, drift)
    assert data[:4] == b"%PDF"
    assert len(data) > 2000
