# 🛡️ DataSentinel AI

**Intelligent Data Quality Auditor & Automated Anomaly Detection Platform**

🚀 **Live demo:** https://datasentinel-ai-73rtti3ymk34kjlld9wbkf.streamlit.app/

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
    U([User]) --> UI[Interactive Dashboard]
    UI --> ING[Data Ingestion<br/>upload · validation · sample datasets]
    ING --> PROF[Profiling Engine<br/>column classification · statistics]
    PROF --> QE[Quality Engine<br/>rule-based issue detection · severity]
    QE --> SCORE[Quality Scoring<br/>5 dimensions · 0–100]
    QE --> REC[Recommendation Engine<br/>corrections with reasons & risks]
    PROF --> AD[Anomaly Detection<br/>Isolation Forest · Local Outlier Factor]
    AD --> EXP[Explainability<br/>feature-deviation reasons]
    REC --> CLEAN[Cleaning Studio<br/>preview · confirm · undo]
    CLEAN --> SCORE
    ING --> DRIFT[Drift Monitoring<br/>KS test · PSI · chi-square]
    SCORE --> REP[Audit Reports<br/>Excel · CSV · PDF]
    AD --> REP
    DRIFT --> REP
    REP --> U

    style UI fill:#6366F1,color:#fff,stroke:none
    style ING fill:#172033,color:#E5E7EB,stroke:#38BDF8
    style PROF fill:#172033,color:#E5E7EB,stroke:#38BDF8
    style QE fill:#172033,color:#E5E7EB,stroke:#F59E0B
    style SCORE fill:#172033,color:#E5E7EB,stroke:#22C55E
    style REC fill:#172033,color:#E5E7EB,stroke:#F59E0B
    style AD fill:#172033,color:#E5E7EB,stroke:#EF4444
    style EXP fill:#172033,color:#E5E7EB,stroke:#EF4444
    style CLEAN fill:#172033,color:#E5E7EB,stroke:#22C55E
    style DRIFT fill:#172033,color:#E5E7EB,stroke:#38BDF8
    style REP fill:#6366F1,color:#fff,stroke:none
```

The system follows a layered design. The presentation layer (dashboard)
is fully separated from the analytical engines, so every engine can be
tested independently of the interface. A single audit pipeline —
profile → detect issues → score → recommend — feeds the dashboard, the
cleaning workflow and all generated reports, which guarantees that every
number shown anywhere in the system comes from the same computation.
Session state holds the active dataset and its derived results; loading a
new dataset invalidates previous results so stale numbers are never shown.

## Methodology

The audit follows one pipeline end to end: **ingest → profile → detect →
score → recommend → clean → re-score → monitor drift → report.** Every
stage consumes the previous stage's output, and no stage invents numbers:
each metric is computed from the data actually loaded.

### 1. Ingestion and validation

CSV, Excel, JSON and Parquet files are parsed by format with encoding
fallback (UTF-8 → latin-1 for CSV). Empty files, corrupted content,
unsupported formats, missing headers and oversize uploads are rejected with
explicit error messages instead of partial or silent loads. Column names
are normalised to strings so downstream stages have a stable contract.

### 2. Automated profiling

Each column is classified as numerical, categorical, boolean, datetime or
identifier-like by an ordered heuristic chain — boolean values first, then
datetime parse rate, identifier name patterns, numeric dtype, uniqueness
ratio, and finally categorical. Order matters: numeric-as-text is detected
before identifier classification so a column of numbers stored as strings is
reported as a type problem, not mistaken for an ID. Numerical columns are
summarised with mean, median, mode, standard deviation, variance,
quartiles, IQR, skewness and kurtosis; categorical columns with cardinality,
frequencies and rare categories; datetime columns with range, invalid-entry
count and largest temporal gap. Missingness counts both true nulls and
missing tokens (`N/A`, `NULL`, `UNKNOWN`, empty or whitespace-only strings),
because real-world exports rarely use a single convention.

### 3. Rule-based quality detection

Transparent, inspectable rules — not a black box — detect: missing values,
fully duplicated rows, duplicated identifiers, numeric-as-text and mixed
types, constant columns, leading/trailing whitespace, inconsistent category
representations (case, whitespace and synonym variants normalised to a
canonical form), invalid emails, invalid dates, and impossible values from
name-based plausible-range rules (age 0–120, percentages 0–100, ratings
0–5, non-negative quantities, prices and salaries). Statistical outliers are
flagged three ways and cross-checked:

- **IQR fences:** values outside `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`
- **Z-score:** `|x − μ| / σ > 3`
- **Modified z-score:** `0.6745 · (x − median) / MAD > 3.5`, robust when
  extreme values would inflate the mean and standard deviation themselves

Outliers are labelled *unusual*, never automatically *wrong* — a genuine
high-income customer is not a data error. Every issue is reported with
severity (Critical / High / Medium / Low, driven by affected share and
issue type), affected record count and percentage, a plain-language
description, a suggested correction and sample affected records, so a human
can verify each finding before acting on it.

### 4. Quality scoring

The overall score (0–100) is a configurable weighted average of five
dimensions: **completeness** (30%), **validity** (25%), **uniqueness**
(20%), **consistency** (15%) and **schema conformity** (10%). Deductions
within a dimension take the largest issue per column rather than summing
overlapping checks, so one root cause is never counted twice. Scores map
to bands (Excellent / Good / Fair / Poor) and are also computed per column
to localise problems. The score measures *internal* quality only: accuracy
against the real world cannot be verified without trusted reference data,
and the interface states this explicitly.

### 5. Recommendations

Each detected issue generates a rule-based recommendation stating the
problem, why it matters, the suggested correction, the reasoning behind it
(for example, median over mean imputation when a distribution is skewed),
expected impact, confidence and the risk of applying it (for example,
imputation bias when values are not missing at random). Recommendations
are clearly labelled rule-based and can be approved or rejected; nothing is
applied without user confirmation.

### 6. ML anomaly detection

Two unsupervised algorithms with complementary inductive biases are run and
compared. **Isolation Forest** isolates records by random partitioning —
anomalies need fewer splits to separate, so short average path length means
unusual. **Local Outlier Factor** compares each record's local density with
its neighbours' — records in sparse regions relative to their neighbourhood
are flagged. Features are prepared through a scikit-learn pipeline:
identifiers, datetimes, constant and high-cardinality columns are excluded
(with the reason shown to the user), numerical features are median-imputed
and scaled, and low-cardinality categoricals are mode-imputed and one-hot
encoded. The `contamination` parameter — the assumed anomaly fraction — is
user-configurable and always reported alongside results, because in
unsupervised detection it is an assumption, not a learned quantity.
Agreement between the two models is quantified with the Jaccard index.
Flagged records are explained by robust feature deviations (MAD-based
scores showing which attributes are most unusual for that record) rather
than attribution methods that would imply labelled ground truth.

### 7. Guided cleaning

Cleaning operations — imputation (mean / median / mode / constant /
forward-fill / backward-fill / drop), deduplication, outlier removal,
IQR capping, winsorization, flagging, whitespace and capitalisation
standardisation, category normalisation, date-format standardisation and
type conversion — are implemented as pure functions that return a new
dataset plus the affected-record count. The workflow is preview →
confirm → apply, with an undo stack and a full operation history. The
original dataset is never mutated, and the quality score is recomputed
after cleaning so improvement is measured, not assumed.

### 8. Drift monitoring

A reference dataset is compared with a current dataset column by column.
Numerical drift uses the two-sample **Kolmogorov–Smirnov test** (maximum
distance between empirical distributions) together with the **Population
Stability Index**, `PSI = Σ (actual% − expected%) · ln(actual% / expected%)`,
interpreted as < 0.1 no significant shift, 0.1–0.25 moderate, > 0.25 major.
Categorical drift uses a **chi-square test** with PSI. Missing-value drift
and schema drift (added, removed or type-changed columns) are reported
separately. A column is declared drifted on effect size (PSI), not on
p-value alone, because with large samples trivial differences become
statistically significant. This is *data* drift; *concept* drift requires
labelled outcomes and is out of scope by design.

### 9. Validation

The analytical engines are covered by 39 automated tests, including edge
cases chosen to break naive implementations: entirely-missing columns,
constant columns, mixed types, high-cardinality categoricals, invalid
dates and zero-IQR distributions. The three built-in synthetic datasets
contain deliberately planted issues with known counts, which makes
detection behaviour measurable end to end (see Example outputs).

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

**Live demo:** https://datasentinel-ai-73rtti3ymk34kjlld9wbkf.streamlit.app/

Running locally, the app opens in your browser at the address Streamlit
prints in the terminal.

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
├── requirements.txt
└── README.md
```

## Future improvements

- Schema validation against user-defined expected columns/types
- Scheduled drift monitoring with alerts on new data arrivals
- Additional anomaly models (autoencoders) once the core is explainable
- Per-operation diff preview in the Cleaning Studio
