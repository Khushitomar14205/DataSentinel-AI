"""Synthetic sample datasets with deliberately planted data-quality issues.

These exist so the app can be demonstrated without a real file. Every dataset
is SYNTHETIC (generated here with a fixed random seed) and contains realistic
problems the later phases must detect: missing values, duplicate IDs,
inconsistent category spellings, invalid emails/dates, impossible values
(negative age, discount above 100%) and statistical outliers.

Run directly to (re)generate the CSVs in data/sample/:
    python -m utils.sample_data
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.constants import SAMPLE_DIR

RNG_SEED = 42


def _plant_missing(rng: np.random.Generator, series: pd.Series, frac: float) -> pd.Series:
    mask = rng.random(len(series)) < frac
    series = series.astype(object)
    series[mask] = np.nan
    return series


def make_customer_dataset(n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    cities = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Pune", "Hyderabad"]
    # Same city written several ways on purpose (consistency issue).
    city_variants = cities + ["mumbai", "MUMBAI", " Delhi ", "bangalore", "Bengaluru "]
    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, n + 1)],
            "customer_name": [f"Customer {i}" for i in range(1, n + 1)],
            "email": [f"customer{i}@example.com" for i in range(1, n + 1)],
            "age": rng.normal(38, 12, n).round().clip(18, 85),
            "income": rng.lognormal(mean=13.2, sigma=0.55, size=n).round(0),
            "city": rng.choice(city_variants, n),
            "segment": rng.choice(["Retail", "Premium", "SMB", "retail"], n),
            "signup_date": pd.date_range("2022-01-01", periods=n, freq="h")
            .strftime("%Y-%m-%d"),
        }
    )
    # Planted issues -------------------------------------------------------
    df.loc[rng.choice(n, 25, replace=False), "customer_id"] = "CUST-00001"  # dup IDs
    df.loc[rng.choice(n, 15, replace=False), "age"] = rng.choice([-5, 0, 150, 999], 15)
    df.loc[rng.choice(n, 20, replace=False), "email"] = "not-an-email"
    df.loc[rng.choice(n, 10, replace=False), "signup_date"] = "31-02-2024"  # invalid
    df["income"] = _plant_missing(rng, df["income"], 0.15)
    df["age"] = _plant_missing(rng, df["age"], 0.05)
    df = pd.concat([df, df.iloc[:20]], ignore_index=True)  # duplicate rows
    return df.sample(frac=1, random_state=RNG_SEED).reset_index(drop=True)


def make_retail_sales_dataset(n: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED + 1)
    categories = ["Electronics", "Clothing", "Groceries", "Furniture"]
    category_variants = categories + ["electronics", "ELECTRONICS", " Clothing"]
    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:06d}" for i in range(1, n + 1)],
            "order_date": pd.date_range("2024-01-01", periods=n, freq="7h")
            .strftime("%Y-%m-%d"),
            "product": rng.choice(
                ["Laptop", "Phone", "Shirt", "Rice 5kg", "Chair", "Headphones"], n
            ),
            "category": rng.choice(category_variants, n),
            "quantity": rng.integers(1, 12, n),
            "unit_price": rng.uniform(99, 75000, n).round(2),
            "discount_pct": rng.uniform(0, 40, n).round(1),
            "region": rng.choice(["North", "South", "East", "West", "north"], n),
            "sales_rep": rng.choice([f"Rep-{i}" for i in range(1, 21)], n),
        }
    )
    df.loc[rng.choice(n, 20, replace=False), "quantity"] = rng.choice([-2, 0, 500], 20)
    df.loc[rng.choice(n, 15, replace=False), "discount_pct"] = rng.choice(
        [110, 150, -10], 15
    )
    df.loc[rng.choice(n, 12, replace=False), "order_date"] = "2024-13-45"  # invalid
    df["sales_rep"] = _plant_missing(rng, df["sales_rep"], 0.08)
    df["unit_price"] = _plant_missing(rng, df["unit_price"], 0.03)
    df = pd.concat([df, df.iloc[:30]], ignore_index=True)
    return df.sample(frac=1, random_state=RNG_SEED).reset_index(drop=True)


def make_employee_dataset(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED + 2)
    departments = ["Engineering", "Sales", "HR", "Finance", "Operations"]
    dept_variants = departments + ["engineering", "ENG", " Human Resources"]
    df = pd.DataFrame(
        {
            "employee_id": [f"EMP-{i:04d}" for i in range(1, n + 1)],
            "employee_name": [f"Employee {i}" for i in range(1, n + 1)],
            "department": rng.choice(dept_variants, n),
            "salary": rng.normal(850000, 300000, n).round(0).clip(250000, 2500000),
            "experience_years": rng.integers(0, 25, n),
            "performance_rating": rng.uniform(2.5, 5.0, n).round(1),
            "joining_date": pd.date_range("2018-01-01", periods=n, freq="3D")
            .strftime("%Y-%m-%d"),
            "email": [f"employee{i}@company.com" for i in range(1, n + 1)],
        }
    )
    df.loc[rng.choice(n, 18, replace=False), "employee_id"] = "EMP-0001"  # dup IDs
    df.loc[rng.choice(n, 12, replace=False), "salary"] = rng.choice(
        [-50000, 0, 99999999], 12
    )
    df.loc[rng.choice(n, 10, replace=False), "performance_rating"] = rng.choice(
        [0, 6.5, 10], 10
    )
    df.loc[rng.choice(n, 14, replace=False), "email"] = "missing-at-sign.com"
    df["salary"] = _plant_missing(rng, df["salary"], 0.06)
    df = pd.concat([df, df.iloc[:15]], ignore_index=True)
    return df.sample(frac=1, random_state=RNG_SEED).reset_index(drop=True)


def generate_all() -> dict[str, pd.DataFrame]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {
        "customer_dataset.csv": make_customer_dataset(),
        "retail_sales_dataset.csv": make_retail_sales_dataset(),
        "employee_dataset.csv": make_employee_dataset(),
    }
    for filename, df in datasets.items():
        df.to_csv(SAMPLE_DIR / filename, index=False)
        print(f"Wrote {filename}: {df.shape[0]} rows x {df.shape[1]} columns")
    return datasets


if __name__ == "__main__":
    generate_all()
