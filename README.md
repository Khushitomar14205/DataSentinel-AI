# 🛡️ DataSentinel AI

**Intelligent Data Quality Auditor & Automated Anomaly Detection Platform**

DataSentinel AI automatically analyses uploaded datasets, identifies data
quality issues, detects anomalies with machine learning, recommends corrective
actions, performs guided data cleaning, monitors data drift, and generates
professional audit reports — all running locally as a Streamlit dashboard.
Every number it shows is computed from your data: no dummy metrics, no fake
predictions, no decorative charts.

## Problem statement

Analysts spend most of their time cleaning data before any modelling can
start, and quality problems (missing values, duplicates, inconsistent
categories, invalid entries, silent distribution drift) quietly corrupt
downstream decisions. DataSentinel AI automates the audit: profile the data,
score its quality across five dimensions, flag anomalous records with ML,
clean with a confirm-before-apply workflow, and export an audit report.

## Features

| Page | What it does |
|---|---|
| 🛡️ Overview Dashboard | KPI cards, quality-score gauge, dimension breakdown, severity + column-quality charts, correlation heatmap, automated insights |
| 📤 Upload Dataset | CSV / XLSX / XLS / JSON / Parquet with validation (empty, corrupted, unsupported, header-less files fail with clear messages); 3 synthetic sample datasets; one-click complete audit |
| 🔍 Profiling & Quality | Automatic column classification (numerical / categorical / boolean / datetime / identifier), per-column statistics and charts, rule-based issue detection with severity levels, sample affected records, rule-based recommendations with approve/reject |
| 🚨 Anomaly Detection | Isolation Forest vs Local Outlier Factor, configurable contamination/trees/neighbours, score distributions, agreement (Jaccard) comparison, suspicious records with plain-language feature-deviation explanations, CSV download |
| 🧹 Cleaning Studio | Imputation (mean/median/mode/constant/ffill/bfill/drop), deduplication, outlier cap/winsorize/remove/flag, whitespace/capitalisation/category/date standardisation, type conversion — preview → confirm → apply, undo stack, history log, score before vs after, CSV/Excel download. Original never overwritten |
| 📈 Drift & Reports | Reference vs current comparison (KS test + PSI numerical, chi-square + PSI categorical, missing-value and schema drift), distribution charts, Excel/CSV/PDF audit reports, analysis history |

## Technology stack

Python 3.11+ · Streamlit · Plotly · Pandas · NumPy · SciPy · scikit-learn ·
OpenPyXL · PyArrow · ReportLab · Pytest

Deliberately lightweight: drift statistics (KS/PSI/chi-square) and anomaly
explanations (feature deviations) are implemented directly with
SciPy/scikit-learn instead of heavier frameworks (no Evidently, SHAP or
XGBoost) — fewer fragile dependencies, and every method is explainable.

## Architecture

```mermaid
flowchart TD
    A[app.py - navigation only] --> B[frontend/ - Streamlit pages]
    B --> C[core/ - profiler, quality, scoring, recommendations,<br/>anomaly orchestration, cleaning, drift, reports]
    B --> D[ml/ - preprocessing, Isolation Forest / LOF, explainability]
    C --> E[utils/ - constants, helpers, validators, sample data]
    D --> E
    C --> F[core/audit.py - one pipeline:<br/>profile → issues → score → recommendations]
```

Business logic (`core/`, `ml/`) has **no Streamlit imports** and is kept
separate from presentation (`frontend/`), so every engine is unit-tested
without launching the app. The dataset and all derived results live in
Streamlit session state; loading a new dataset invalidates derived results.

## Methodology

**Profiling.** Columns are classified by documented heuristics (dtype,
name patterns, parse rates, uniqueness). Numerical columns get mean/median/
mode/std/variance/quartiles/IQR/skewness/kurtosis; categorical columns get
cardinality, frequencies and rare categories; datetime columns get range,
invalid count and largest gap.

**Quality engine.** Transparent rules detect: missing values including
tokens (`N/A`, `NULL`, `UNKNOWN`, empty/whitespace), duplicate rows and
duplicate identifiers, statistical outliers (IQR, z-score, modified
z-score — labelled unusual, never automatically errors), numeric-as-text,
mixed types, constant columns, whitespace and category-spelling variants
(case/whitespace/synonym normalisation), invalid emails, invalid dates, and
impossible values from name-based range rules (age 0–120, percentages
0–100, ratings 0–5, non-negative quantities/prices...). Each issue carries
severity (Critical/High/Medium/Low), affected count and %, description,
suggested correction and sample records.

**Quality score (0–100).** Weighted average of completeness (30%),
uniqueness (20%), validity (25%), consistency (15%) and schema conformity
(10%); weights are configurable. This measures *internal* quality only —
accuracy against the real world cannot be verified without trusted
reference data, and the app says so.

**Anomaly detection.** Features are prepared with an sklearn
`ColumnTransformer`: identifiers/datetimes/constants/high-cardinality
categoricals excluded (with reasons shown), median imputation + scaling for
numerics, mode imputation + one-hot for low-cardinality categoricals.
Isolation Forest and LOF rank records by unusualness; `contamination` is
the assumed anomaly fraction and is reported with results. Explanations use
robust (MAD-based) feature deviations — honest for unsupervised models,
unlike SHAP attributions that would imply ground truth.

**Drift.** KS two-sample test + PSI for numerical columns, chi-square + PSI
for categorical (PSI < 0.1 no shift, 0.1–0.25 moderate, > 0.25 major),
plus missing-value and schema drift. This is *data* drift; *concept* drift
needs labelled outcomes and is out of scope by design.

## Example outputs (measured on the built-in synthetic samples)

| Dataset | Size | Quality score | Issues (C/H/M/L) | Anomalies IF / LOF / both |
|---|---|---|---|---|
| Customer | 1,020 × 8 | **87.6 Good** (consistency 33.8 — city/segment spelling variants) | 12 (0/6/4/2) | 51 / 51 / 20 (Jaccard 0.244) |
| Retail Sales | 1,530 × 9 | **89.7 Good** | 12 (0/5/2/5) | 77 / 77 / 34 (Jaccard 0.283) |
| Employee | 815 × 8 | **93.0 Excellent** | 10 (0/4/2/4) | 41 / 41 / 18 (Jaccard 0.281) |

Full workflow on the Customer sample: deduplicate → strip whitespace →
normalise city/segment → median-impute income/age takes the score
**87.6 → 98.7** (1,020 → 1,000 rows, issues 12 → 6). Drift of original vs
cleaned correctly flags city/segment as major drift (PSI 3.36 / 2.00)
because cleaning changed those distributions, and income as moderate
(PSI 0.145) from imputation — a reminder that drift detection sees change,
not whether the change was good.

## Installation & execution (Windows PowerShell)

```powershell
cd DataSentinel-AI
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at http://localhost:8501

If PowerShell blocks the activation script, run once per terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Sample datasets

Three **synthetic** datasets with deliberately planted quality issues
(missing values, duplicate IDs/rows, inconsistent categories, invalid
emails/dates, impossible values, outliers) live in `data/sample/` and load
from the Upload page. Regenerate them any time:

```powershell
python -m utils.sample_data
```

## Tests

39 pytest tests cover profiling, quality detection, scoring, anomaly
detection, cleaning (including undo and original-data safety), drift and
report generation, with edge cases: empty/entirely-missing columns,
constant columns, mixed types, high cardinality, invalid dates,
zero-IQR distributions.

```powershell
python -m pytest tests/ -v
```

## Project structure

```
DataSentinel-AI/
├── app.py                  # navigation only
├── frontend/               # Streamlit pages + theme + session-state helpers
├── core/                   # profiler, quality, scoring, recommendations,
│                           # anomaly orchestration, cleaning, drift, reports
├── ml/                     # preprocessing, anomaly models, explainability
├── utils/                  # constants, helpers, validators, sample data
├── data/sample/            # 3 synthetic datasets
├── tests/                  # 39 pytest tests
├── STUDY_GUIDE.md          # interview study guide
├── requirements.txt
└── README.md
```

## Future improvements

- Schema validation against user-defined expected columns/types
- Scheduled drift monitoring with alerts on new data arrivals
- Additional anomaly models (autoencoders) once the core is explainable
- Per-operation diff preview in the Cleaning Studio
