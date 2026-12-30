"""Audit report generation (Phase 6): Excel, CSV and PDF.

All numbers come from the actual audit/anomaly/cleaning/drift results passed
in — the generator formats, it never invents.
"""

from __future__ import annotations

import io
from datetime import datetime

import pandas as pd

from core.drift_detector import drift_to_dataframe
from core.quality_engine import issues_to_dataframe


def _summary_frame(dataset_name: str, audit: dict,
                   anomaly: dict | None, drift: dict | None) -> pd.DataFrame:
    score = audit["score"]
    rows = [
        ("Dataset", dataset_name),
        ("Generated", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Rows", audit["profile"]["rows"]),
        ("Columns", audit["profile"]["columns"]),
        ("Overall quality score", f"{score['overall']}/100 ({score['classification']})"),
    ]
    for dim, value in score["dimensions"].items():
        rows.append((f"Dimension: {dim.replace('_', ' ')}", value))
    for sev, count in audit["severity_counts"].items():
        rows.append((f"Issues: {sev}", count))
    if anomaly:
        rows.append(("Anomalies (Isolation Forest)",
                     anomaly["comparison"]["first_count"]))
        rows.append(("Anomalies (LOF)", anomaly["comparison"]["second_count"]))
        rows.append(("Flagged by both", anomaly["comparison"]["both_flagged"]))
    if drift:
        rows.append(("Drifted columns", ", ".join(drift["drifted_columns"]) or "none"))
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def _profiling_frame(audit: dict) -> pd.DataFrame:
    rows = []
    for name, prof in audit["profile"]["column_profiles"].items():
        rows.append({
            "Column": name,
            "Type": prof["type"],
            "Dtype": prof["dtype"],
            "Missing": prof["missing"],
            "Missing %": prof["missing_pct"],
            "Unique": prof["unique"],
            "Mean": prof.get("mean"),
            "Median": prof.get("median"),
            "Std": prof.get("std"),
            "Min": prof.get("min", prof.get("min_date")),
            "Max": prof.get("max", prof.get("max_date")),
            "Quality score": audit["score"]["column_scores"].get(name),
        })
    return pd.DataFrame(rows)


def generate_excel_report(dataset_name: str, audit: dict,
                          anomaly: dict | None = None,
                          cleaning_history: list | None = None,
                          drift: dict | None = None) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        _summary_frame(dataset_name, audit, anomaly, drift).to_excel(
            writer, sheet_name="Summary", index=False)
        _profiling_frame(audit).to_excel(
            writer, sheet_name="Profiling", index=False)
        issues_to_dataframe(audit["issues"]).to_excel(
            writer, sheet_name="Issues", index=False)
        pd.DataFrame([r.to_dict() for r in audit["recommendations"]]).to_excel(
            writer, sheet_name="Recommendations", index=False)
        if anomaly:
            anomaly["isolation_flagged"].to_excel(
                writer, sheet_name="Anomalies_IF", index=False)
            anomaly["lof_flagged"].to_excel(
                writer, sheet_name="Anomalies_LOF", index=False)
        if cleaning_history:
            pd.DataFrame(cleaning_history).to_excel(
                writer, sheet_name="Cleaning_History", index=False)
        if drift:
            drift_to_dataframe(drift).to_excel(
                writer, sheet_name="Drift", index=False)
    return buffer.getvalue()


def generate_issues_csv(audit: dict) -> bytes:
    return issues_to_dataframe(audit["issues"]).to_csv(index=False).encode()


def generate_pdf_report(dataset_name: str, audit: dict,
                        anomaly: dict | None = None,
                        cleaning_history: list | None = None,
                        drift: dict | None = None,
                        cleaned_score: dict | None = None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
    )

    styles = getSampleStyleSheet()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=18 * mm, bottomMargin=18 * mm,
        leftMargin=18 * mm, rightMargin=18 * mm,
        title=f"DataSentinel AI Audit — {dataset_name}",
    )
    story = []
    score = audit["score"]

    def heading(text, level=1):
        story.append(Paragraph(text, styles[f"Heading{level}"]))

    def para(text):
        story.append(Paragraph(text, styles["BodyText"]))
        story.append(Spacer(1, 3 * mm))

    def table(data, widths=None):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#6366F1")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F1F5F9")]),
        ]))
        story.append(t)
        story.append(Spacer(1, 5 * mm))

    heading("🛡️ DataSentinel AI — Data Quality Audit Report")
    para(f"<b>Dataset:</b> {dataset_name} &nbsp;|&nbsp; "
         f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp; "
         f"<b>Size:</b> {audit['profile']['rows']:,} rows × "
         f"{audit['profile']['columns']} columns")

    heading("Executive summary", 2)
    for insight in audit["insights"]:
        para(f"• {insight}")

    heading("Data quality score", 2)
    para(f"Overall: <b>{score['overall']}/100 ({score['classification']})</b>. "
         f"{score['methodology']}")
    table(
        [["Dimension", "Score", "Weight"]] +
        [[dim.replace("_", " ").title(), f"{value}",
          f"{score['weights'][dim] * 100:.0f}%"]
         for dim, value in score["dimensions"].items()],
        widths=[70 * mm, 30 * mm, 30 * mm],
    )
    if cleaned_score:
        para(f"After cleaning: <b>{cleaned_score['overall']}/100 "
             f"({cleaned_score['classification']})</b> "
             f"(was {score['overall']}/100).")

    heading("Dataset profiling", 2)
    prof = _profiling_frame(audit)
    table(
        [list(prof.columns[:6])] +
        [[str(v) for v in row] for row in prof.iloc[:, :6].values],
    )

    heading("Quality issues", 2)
    if audit["issues"]:
        table(
            [["Severity", "Issue", "Column", "Affected", "%"]] +
            [[i.severity, i.name, i.column or "(dataset)",
              str(i.affected_count), str(i.affected_pct)]
             for i in audit["issues"]],
            widths=[25 * mm, 55 * mm, 40 * mm, 25 * mm, 20 * mm],
        )
    else:
        para("No issues detected by the rule engine.")

    heading("Cleaning recommendations (rule-based)", 2)
    for rec in audit["recommendations"][:10]:
        para(f"<b>{rec.issue_name}</b>"
             f"{f' — {rec.column}' if rec.column else ''}: "
             f"{rec.recommended_correction} <i>Confidence: {rec.confidence}. "
             f"Risk: {rec.risks}</i>")

    if anomaly:
        heading("ML anomaly detection", 2)
        comp = anomaly["comparison"]
        para(
            f"Isolation Forest flagged {comp['first_count']} records; "
            f"Local Outlier Factor flagged {comp['second_count']}; "
            f"{comp['both_flagged']} were flagged by both "
            f"(Jaccard overlap {comp['jaccard_overlap']}). "
            f"Contamination assumption: {anomaly['contamination']}. "
            "Flagged records are unusual, not proven errors."
        )

    if cleaning_history:
        heading("Cleaning operations applied", 2)
        table(
            [["Time", "Operation", "Affected", "Rows after"]] +
            [[h["time"], h["operation"], str(h["affected"]),
              str(h["rows_after"])] for h in cleaning_history],
            widths=[20 * mm, 95 * mm, 25 * mm, 25 * mm],
        )

    if drift:
        heading("Data drift analysis", 2)
        para(drift["summary"])
        frame = drift_to_dataframe(drift)
        table(
            [list(frame.columns)] +
            [[str(v) for v in row] for row in frame.values],
        )

    heading("Final audit summary", 2)
    para(
        f"The dataset scores {score['overall']}/100 "
        f"({score['classification']}) on internal quality. "
        f"{len(audit['issues'])} issues were detected; address Critical and "
        "High severity items first, verify statistical outliers against the "
        "source before removing them, and re-run the audit after cleaning "
        "to measure the improvement. Accuracy against the real world cannot "
        "be verified without trusted reference data."
    )
    doc.build(story)
    return buffer.getvalue()
