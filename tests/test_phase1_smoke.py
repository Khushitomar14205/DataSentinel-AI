"""Phase 1 smoke tests: sample data, loader validation, helpers."""

import io

import pandas as pd
import pytest

from core.data_loader import DatasetLoadError, list_sample_datasets, load_dataset
from utils.helpers import format_number, format_percent
from utils.sample_data import (
    make_customer_dataset,
    make_employee_dataset,
    make_retail_sales_dataset,
)


def test_sample_datasets_have_planted_issues():
    for make in (make_customer_dataset, make_retail_sales_dataset, make_employee_dataset):
        df = make()
        assert len(df) > 500
        assert df.isna().sum().sum() > 0, "expected planted missing values"
        assert df.duplicated().sum() > 0, "expected planted duplicate rows"


def test_sample_files_exist():
    assert len(list_sample_datasets()) == 3


def test_load_csv_bytes():
    csv = b"a,b\n1,2\n3,4\n"
    df = load_dataset(csv, "tiny.csv")
    assert df.shape == (2, 2)


def test_load_rejects_empty_and_unsupported():
    with pytest.raises(DatasetLoadError):
        load_dataset(b"", "empty.csv")
    with pytest.raises(DatasetLoadError):
        load_dataset(b"hello", "notes.txt")


def test_load_rejects_header_only():
    with pytest.raises(DatasetLoadError):
        load_dataset(b"a,b\n", "headers.csv")


def test_helpers():
    assert format_number(1234567) == "1,234,567"
    assert format_percent(25, 200) == "12.5%"
    assert format_percent(1, 0) == "0.0%"
