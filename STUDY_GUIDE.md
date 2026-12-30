# 📚 DataSentinel AI — Study Guide

How to use this guide: read one section, then answer its checkpoint questions
out loud in your own words before moving on. If you can explain every
checkpoint without looking, you can defend this project in an interview.
All numbers below were measured by actually running the app on the built-in
synthetic sample datasets.

---

## 1. The 60-second project pitch

> "DataSentinel AI is a local Streamlit platform that audits dataset quality
> end to end. You upload a CSV or Excel file; it profiles every column,
> runs a transparent rule engine that finds missing values, duplicates,
> inconsistent categories, invalid emails and dates, impossible values and
> statistical outliers — each with a severity level and sample records. It
> scores quality 0–100 across five dimensions, detects anomalous records
> with Isolation Forest and Local Outlier Factor, explains why each flagged
> record is unusual, lets you clean the data with a preview-confirm-undo
> workflow, monitors drift between two datasets with KS tests and PSI, and
> exports Excel, CSV and PDF audit reports. Business logic is completely
> separate from the Streamlit UI, and 39 pytest tests cover the engines."

Memorise the shape, not the words: **upload → profile → issues → score →
anomalies → clean → drift → report.**

---

## 2. Architecture walkthrough

```
app.py            navigation only — maps sidebar labels to page functions
frontend/         Streamlit pages (presentation) + theme + state helpers
core/             engines: profiler, quality, scoring, recommendations,
                  anomaly orchestration, cleaning, drift, reports, audit
ml/               preprocessing, anomaly models, explainability
utils/            constants, helpers, validators, synthetic sample data
tests/            39 pytest tests
```

**The one design decision to defend:** `core/` and `ml/` contain **zero
Streamlit imports**. Why it matters:

1. Every engine is a pure function of a DataFrame, so it is unit-testable
   without launching the app (that's how the 39 tests run in ~6 seconds).
2. The same `run_audit()` pipeline feeds the dashboard, the profiling page
   and all three report formats — one source of truth, no divergent numbers.
3. If you ever wanted a CLI or API, you'd reuse the engines unchanged.

**State:** the dataset lives in `st.session_state["df"]`; derived results
(audit, anomalies, cleaning session, drift) are cached alongside it and
invalidated when a new dataset loads (`frontend/state.py::reset_derived`).
That is why switching pages never loses your work.

**Checkpoint 1**
1. Why is business logic kept out of the Streamlit pages? (Three reasons.)
2. What happens to cached audit/anomaly results when you load a new dataset, and why?
3. Where would you add a seventh page, and how many lines would it take?

---

## 3. Profiling engine (`core/data_profiler.py`)

Each column is classified by heuristics checked **in order**:

1. **Boolean** — bool dtype, or ≤2 distinct values from {true/false/yes/no/y/n}
2. **Datetime** — datetime dtype, or a date-like name with ≥50% parseable
   values, or ≥90% of values parse as dates *and* look date-shaped
3. **Identifier** — name matches ID patterns (`_id`, `_code`, `uuid`...)
4. **Numerical** — numeric dtype, or ≥90% of values parse as numbers
5. **Identifier** — ≥98% unique strings that aren't email/name-like
6. **Categorical** — everything else

Order matters and is a great interview detail: numeric-as-text is checked
*before* the uniqueness rule, otherwise a text column of unique numbers
("0".."99") would be misclassified as an identifier. Email/name columns are
explicitly never identifiers — they're text with high cardinality.

Statistics per type: numerical gets mean/median/mode/std/variance/quartiles/
IQR/skewness/kurtosis; categorical gets cardinality, most/least frequent,
rare categories (<1%); datetime gets range, invalid count, largest gap.
Missing includes **tokens** — `N/A`, `NULL`, `UNKNOWN`, empty and
whitespace-only strings count as missing even though the cell isn't empty
(`missing_mask`). That one function is reused by profiling, quality,
cleaning and drift, so "missing" means the same thing everywhere.

**Checkpoint 2**
1. A column `amount` contains "100", "250", "75" as text. What type is it classified as, and what issue is raised?
2. Why is `customer_name` not an identifier even though it's ~100% unique?
3. What counts as missing in this app beyond NaN?

---

## 4. Quality engine (`core/quality_engine.py`)

Every check returns structured `Issue` records: name, category, column,
affected count, % affected, severity, description, suggested correction,
sample records, details. Severity combines category weight with % of rows
affected (e.g. missing/validity/duplicates: ≥20% Critical, ≥5% High,
≥1% Medium; outliers are capped lower because unusual ≠ wrong).

Checks: missing (incl. entirely-missing columns), duplicate rows, duplicate
IDs, outliers (three methods, §5), numeric-as-text, mixed Python types,
constant columns, leading/trailing whitespace, category spelling variants
(grouped by case/whitespace/synonym normalisation — `bangalore→bengaluru`,
`human resources→hr`), invalid emails (regex), invalid dates, and
**impossible values** from name-based range rules: age 0–120, percentages
0–100, ratings 0–5, experience 0–60, years 1900–2100, quantities/prices/
salaries/income non-negative.

On the Customer sample (1,020×8) it finds **12 issues: 6 High, 4 Medium,
2 Low** — city spelling variants hit 433 rows (42.5%), income is 15.6%
missing, 45 duplicate customer IDs, 20 duplicate rows, 20 invalid emails,
12 impossible ages, 11 invalid signup dates.

**Checkpoint 3**
1. How is severity decided? Why are outliers never Critical?
2. How does the engine know "Bangalore" and "Bengaluru " are the same category?
3. The rating rule assumes 0–5. What if a dataset uses 0–10? (Answer: the recommendation itself tells you to adjust the rule, not the data.)

---

## 5. Outlier formulas (know these cold)

**IQR method.** Q1 = 25th percentile, Q3 = 75th, IQR = Q3 − Q1.
Fences: `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`. Outside = outlier.
Edge case we handle: if IQR = 0 (near-constant column), fences collapse to a
point, so anything ≠ median is flagged. A test caught this bug.

**Z-score.** `z = |x − mean| / std`, flag if z > 3. Weakness: the outliers
themselves inflate mean and std, masking each other.

**Modified z-score (robust).** `0.6745 · |x − median| / MAD`, flag if > 3.5,
where MAD = median absolute deviation from the median. The 0.6745 constant
makes MAD comparable to a standard deviation for normal data. Median/MAD
barely move when extremes are added — that's the whole point.

The issue record reports all three counts, so you can say whether robust
and classical methods agree. And the golden rule, stated in the UI:
**outliers are unusual observations, not automatically errors** — verify
before removing.

**Checkpoint 4**
1. Compute IQR fences for [10, 12, 11, 13, 12, 11, 100] roughly. Is 100 an outlier?
2. Why is modified z-score more trustworthy than z-score when outliers exist?
3. What happens in this app when IQR = 0, and why?

---

## 6. Quality score (`core/scoring_engine.py`)

Five dimensions, weighted: **completeness 30%, uniqueness 20%, validity
25%, consistency 15%, schema conformity 10%** (configurable, normalised).

- Completeness = 100 × (1 − missing cells / total cells)
- Uniqueness = average of row uniqueness and identifier uniqueness
- Validity = 100 − summed "% rows affected" of validity issues, largest
  issue per column only (no double-counting overlapping checks)
- Consistency = same deduction method over consistency issues
- Schema = 100 − 10 per schema/type issue (constant, numeric-as-text, mixed)

Bands: ≥90 Excellent, ≥75 Good, ≥60 Fair, ≥40 Poor, else Critical.

Customer sample: **87.6 Good** — completeness 97.4, uniqueness 96.8,
validity 95.8, **consistency 33.8** (the spelling variants), schema 100.
That one weak dimension tells the whole story of the dataset, which is
exactly what a good score should do.

**Honest limit (say this before the interviewer asks):** the score measures
*internal* quality. Without trusted reference data, no tool can verify
values are *accurate* — a clean-looking dataset can still be wrong. The app
states this in the methodology note.

**Recommendations** (`core/recommendation_engine.py`) are rule-based and
labelled as such: problem, why it matters, correction, reason, expected
impact, confidence, risks. Example: income is 15.6% missing with skewness
> 1, so the rule recommends **median** imputation and warns that if
missingness is systematic, imputation biases results. You approve/reject
each; decisions persist in session state.

**Checkpoint 5**
1. Why does validity take only the largest issue per column?
2. Customer scores 87.6 despite 42% of city values being variant spellings. Which dimension absorbs that, and is the overall number fair?
3. Why median rather than mean for imputing income here?

---

## 7. Anomaly detection (`ml/` + `core/anomaly_detector.py`)

**Preprocessing** (`ml/preprocessing.py`): an sklearn `ColumnTransformer`.
Identifiers, datetimes, constants and categoricals with >10 categories are
excluded — and the UI shows the reason for each exclusion. Numerics: median
imputation (robust to the outliers we're hunting) + standard scaling.
Low-cardinality categoricals: mode imputation + one-hot. On the Customer
sample, features are age + income + segment; city is excluded because its
spelling variants inflate it to 11 categories — cleaning first would fix
that, which is a nice honest talking point.

**Isolation Forest intuition:** build random trees that split features at
random values. Normal points hide in dense crowds and need many splits to
isolate; anomalies are few and different, so they isolate in **few splits**
(short average path length). 200 trees, contamination 0.05.

**LOF intuition:** compare each point's local density with its 20
neighbours' density. A point in a sparse region surrounded by dense
neighbourhoods gets a high Local Outlier Factor.

**Contamination** is the assumed anomaly fraction — it sets the threshold.
It is a user choice, reported with results, never hidden. At 0.05 on
1,020 rows, each algorithm flags 51 records; 20 are flagged by both
(Jaccard overlap 0.244). Records flagged by both are your highest-confidence
suspicious set; disagreement is expected because the algorithms define
"unusual" differently (global isolation vs local density).

**Explainability without SHAP:** unsupervised models have no ground truth,
so SHAP attributions would fake precision. Instead each flagged record gets
a **feature-deviation explanation**: robust z-scores vs column median/MAD
("age=999 is 81.0 robust SDs above the median (38)") and rare-category
notes. It answers "what is unusual about this row?" honestly.

**Checkpoint 6**
1. Explain Isolation Forest to a non-technical manager in two sentences.
2. What does contamination=0.05 actually control, and what goes wrong if you set it to 0.25?
3. Why no SHAP? What do you show instead?
4. IF and LOF agree on only 20 of 82 flagged records. Is one of them broken?

---

## 8. Cleaning studio (`core/cleaning_engine.py`)

Every operation is a **pure function**: DataFrame in → (new DataFrame,
affected count, description) out. The original is never mutated — a test
asserts this. `CleaningSession` wraps operations with an **undo stack**
(copies of previous states) and a history log. The UI enforces
**preview → confirm → apply**: you see affected records and before/after
rows/columns/missing/duplicates before anything changes.

Operations: impute (mean/median/mode/constant/ffill/bfill), drop rows/
columns, deduplicate (all columns or subset, keep first/last), outliers
(cap at IQR fences / winsorize 1–99th percentile / remove / flag-and-keep),
strip whitespace, capitalisation, category normalisation (variant →
most-frequent spelling), date standardisation to ISO, type conversion.

Measured workflow on Customer: deduplicate (−20 rows) → strip whitespace
(182 values) → normalise city (254) and segment (237) → median-impute
income (155) and age (51): **score 87.6 → 98.7, issues 12 → 6.** The
remaining issues are the ones cleaning shouldn't silently fix: invalid
emails, impossible ages, invalid dates, duplicate IDs, income outliers —
those need source verification, and the recommendations say so.

**Checkpoint 7**
1. Why pure functions + an undo stack instead of editing in place?
2. Cap vs winsorize vs remove vs flag: when is each right?
3. After cleaning, 6 issues remain. Why is that a feature, not a failure?

---

## 9. Drift monitoring (`core/drift_detector.py`)

Reference vs current dataset:

- **Numerical:** Kolmogorov–Smirnov two-sample test (statistic = maximum
  gap between the two empirical CDFs; p < 0.05 ⇒ distributions differ) +
  **PSI**.
- **Categorical:** chi-square test on category proportions + PSI.
- **Missing-value drift:** ≥5 percentage-point change in missing %.
- **Schema drift:** added/removed/type-changed columns.

**PSI formula:** bin the reference into deciles; for each bin,
`(actual% − expected%) × ln(actual% / expected%)`, summed over bins.
Convention: <0.1 no significant shift, 0.1–0.25 moderate, >0.25 major.

**Data drift ≠ concept drift.** Data drift = input distributions changed
(what we measure). Concept drift = the input→target relationship changed,
which needs labelled outcomes. Say this distinction unprompted; interviewers
love it.

Measured example: original vs cleaned Customer data flags city (PSI 3.36)
and segment (PSI 2.00) as **major drift** and income (PSI 0.145) moderate —
because *cleaning itself* changed those distributions. Lesson: drift
detection sees change, not whether change was good. Context decides.

**Checkpoint 8**
1. What does the KS statistic actually measure?
2. PSI = 0.18: what do you conclude and do?
3. Your cleaned data shows major drift vs the original. Panic?

---

## 10. Reports (`core/report_generator.py`)

Excel (Summary, Profiling, Issues, Recommendations, Anomalies_IF/LOF,
Cleaning_History, Drift sheets), issues CSV, and a ReportLab PDF with
executive summary, score + dimension table, profiling, issues,
recommendations, anomaly summary, cleaning log, drift table and final
summary. Sections appear only if that step was run — the generator formats
real results, it never invents content.

**Checkpoint 9**
1. Why do report sections appear conditionally?
2. Which single pipeline feeds the dashboard and all reports, and why does that matter?

---

## 11. Honest limitations (own these)

- **Heuristics can misfire.** Name-based range rules assume age 0–120,
  ratings 0–5, etc. A 0–10 rating column gets flagged; the recommendation
  tells you to adjust the rule. Classification heuristics are documented
  and ordered, but a weird dataset can still fool them.
- **Contamination is an assumption.** Anomaly counts scale with it; there
  is no ground truth to validate against. Agreement between two algorithms
  is our only confidence signal.
- **Score weights are judgement calls.** 30/20/25/15/10 is defensible and
  configurable, not derived from data.
- **Category synonyms are a small hand-written map** (Bangalore→Bengaluru
  etc.), not fuzzy matching. "Banglore" (typo) would not be grouped.
- **In-memory, single-user.** Very large files (hundreds of MB+) will be
  slow; upload cap is 200 MB. No persistence between sessions.
- **Drift p-values shrink with sample size** — huge datasets flag trivial
  shifts as "significant", which is why PSI (effect size) gates the
  drifted verdict, not the p-value alone.
- **Imputation is simple** (median/mode/ffill). No model-based imputation;
  the recommendations warn about systematic missingness.

---

## 12. Twenty likely interview questions

1. **Walk me through the architecture.** → §2: navigation-only app.py,
   frontend/core/ml separation, zero Streamlit in engines, session state.
2. **How do you classify a column as identifier vs categorical?** → §3
   ordered heuristics; email/name exclusion; numeric-before-uniqueness.
3. **What counts as missing?** → NaN + empty/whitespace + tokens (N/A,
   NULL, UNKNOWN...), one shared `missing_mask`.
4. **IQR vs z-score vs modified z-score?** → §5 formulas + robustness.
5. **Why is modified z-score robust?** → median/MAD resist extremes;
   0.6745 scaling constant.
6. **How is the quality score computed?** → §6 five dimensions, weights,
   per-column max deduction, bands.
7. **Can your score tell if data is accurate?** → No — internal quality
   only; needs reference data. (Say it first.)
8. **How does Isolation Forest work?** → random splits, short path length
   for anomalies, ensemble of trees.
9. **How does LOF differ?** → local density ratio vs neighbours; catches
   anomalies in sparse regions near dense clusters that IF may miss.
10. **What is contamination and how did you choose 0.05?** → assumed
    anomaly fraction setting the threshold; user-configurable, reported;
    sensitivity is a limitation.
11. **Why exclude identifiers and high-cardinality categoricals from ML?**
    → IDs carry no behavioural signal; one-hot explosion drowns numerics;
    exclusions shown with reasons.
12. **Why median imputation before anomaly detection?** → mean is dragged
    by the very outliers being hunted.
13. **Why no SHAP?** → unsupervised, no ground truth; feature-deviation
    explanations are honest. §7.
14. **IF and LOF disagree — which do you trust?** → both-flagged set is
    highest confidence; disagreement reflects different definitions of
    unusual; Jaccard quantifies agreement (0.244 on Customer).
15. **How does undo work?** → stack of DataFrame copies; pure-function
    operations; original never mutated (tested).
16. **Cap, winsorize, remove or flag outliers?** → §8 trade-offs; verify
    source first; flag-and-keep for genuine extremes.
17. **What is PSI and its thresholds?** → §9 formula; 0.1/0.25 convention.
18. **KS test vs PSI — why both?** → KS gives significance, PSI gives
    effect size; p-values alone mislead at large n.
19. **Data drift vs concept drift?** → §9; concept drift needs labels.
20. **How did you test it?** → 39 pytest tests, edge cases (entirely-missing,
    constant, mixed types, high cardinality, invalid dates, zero-IQR),
    planted-issue synthetic datasets with known ground truth, AppTest page
    rendering, original-data-safety assertion.

Bonus: **What would you build next?** → user-defined schema validation,
scheduled drift monitoring, model-based imputation, fuzzy category matching.

---

## 13. Final explain-back checklist

You own this project when you can, without notes:

- [ ] Give the 60-second pitch (§1)
- [ ] Draw the architecture and justify the core/frontend split (§2)
- [ ] List classification heuristics in order, with the amount-as-text example (§3)
- [ ] Explain severity and give Customer-sample issue numbers (§4)
- [ ] Write IQR fences, z-score and modified z-score from memory (§5)
- [ ] Reproduce the score formula and Customer's 87.6 breakdown (§6)
- [ ] Explain IF and LOF intuition, contamination, and no-SHAP (§7)
- [ ] Explain pure functions, undo, and 87.6 → 98.7 cleaning (§8)
- [ ] Write the PSI formula, thresholds, KS meaning, drift types (§9)
- [ ] State three honest limitations before being asked (§11)
