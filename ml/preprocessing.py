"""Feature preparation for anomaly models (Phase 4).

Decisions, all documented so they can be defended:
- Identifier, datetime and constant columns are excluded: IDs carry no
  behavioural signal, and a constant cannot make a record unusual.
- Numerical columns: median imputation (robust to the very outliers we are
  hunting), then standard scaling so no feature dominates by units alone.
- Categorical columns with <=10 categories: mode imputation + one-hot.
  Higher-cardinality categoricals are excluded — one-hot would explode the
  feature space and drown the numeric signal.
- Everything is an sklearn Pipeline/ColumnTransformer, fitted on the data
  being scored (unsupervised: there is no train/test label to leak).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.data_profiler import profile_dataset
from utils.validators import numeric_coercion

MAX_CATEGORIES = 10


def select_features(df: pd.DataFrame, profile: dict | None = None) -> dict:
    """Which columns feed the models, and why the rest do not."""
    if profile is None:
        profile = profile_dataset(df)
    numeric, categorical, excluded = [], [], {}
    for name, prof in profile["column_profiles"].items():
        if prof["unique"] <= 1:
            excluded[name] = "constant column"
        elif prof["type"] == "numerical":
            numeric.append(name)
        elif prof["type"] in ("categorical", "boolean"):
            if prof["unique"] <= MAX_CATEGORIES:
                categorical.append(name)
            else:
                excluded[name] = (
                    f"high cardinality ({prof['unique']} categories > "
                    f"{MAX_CATEGORIES})"
                )
        else:
            excluded[name] = f"{prof['type']} column"
    return {"numeric": numeric, "categorical": categorical,
            "excluded": excluded}


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers)


def prepare_features(df: pd.DataFrame, profile: dict | None = None):
    """Returns (feature_matrix, feature_names, selection_info).

    Numeric-as-text columns are coerced to numbers first so the imputer and
    scaler see real numeric dtypes.
    """
    selection = select_features(df, profile)
    if not selection["numeric"] and not selection["categorical"]:
        raise ValueError(
            "No usable features: every column is an identifier, datetime, "
            "constant or high-cardinality categorical."
        )
    working = df.copy()
    for col in selection["numeric"]:
        working[col] = numeric_coercion(working[col])
    for col in selection["categorical"]:
        working[col] = working[col].astype("string")
    preprocessor = build_preprocessor(
        selection["numeric"], selection["categorical"]
    )
    matrix = preprocessor.fit_transform(working)
    names = list(preprocessor.get_feature_names_out())
    return matrix, names, selection
