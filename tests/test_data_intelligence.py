"""Tests for real dataset loading and profiling behavior."""

from io import BytesIO

import pandas as pd
import pytest

from backend.core.exceptions import InvalidRequestError
from backend.engines.data_intelligence import load_dataset, profile_dataset


def test_profiles_csv_quality_counts_and_numeric_statistics() -> None:
    content = b"age,group\n23,A\n,A\n23,A\n"

    profile = profile_dataset(content, "people.csv")

    assert profile.row_count == 3
    assert profile.column_count == 2
    assert profile.duplicate_row_count == 1
    assert profile.total_missing_cells == 1
    age = profile.columns[0]
    assert age.name == "age"
    assert age.missing_count == 1
    assert age.statistics["mean"] == 23
    assert profile.columns[1].statistics["most_frequent_value"] == "A"


def test_loads_json_records() -> None:
    profile = profile_dataset(
        b'[{"score": 5, "label": "good"}, {"score": 7, "label": "bad"}]',
        "scores.json",
    )

    assert profile.row_count == 2
    assert profile.columns[0].statistics["maximum"] == 7
    assert profile.columns[1].unique_count == 2


def test_loads_parquet_without_persisting_the_upload() -> None:
    source = pd.DataFrame({"value": [1, 2], "label": ["a", "b"]})
    buffer = BytesIO()
    source.to_parquet(buffer, index=False)

    loaded = load_dataset(buffer.getvalue(), "sample.parquet")

    assert loaded.equals(source)


def test_loads_excel_xlsx_workbooks() -> None:
    source = pd.DataFrame({"value": [1, 2], "label": ["a", "b"]})
    buffer = BytesIO()
    source.to_excel(buffer, index=False, engine="openpyxl")

    loaded = load_dataset(buffer.getvalue(), "sample.xlsx")

    assert loaded.equals(source)


@pytest.mark.parametrize(
    ("content", "filename"),
    [
        (b"not json", "sample.json"),
        (b"[]", "sample.json"),
        (b"not parquet", "sample.parquet"),
        (b"not excel", "sample.xlsx"),
        (b"data", "sample.exe"),
        (b"", "sample.csv"),
    ],
)
def test_rejects_invalid_or_unsupported_datasets(
    content: bytes,
    filename: str,
) -> None:
    with pytest.raises(InvalidRequestError):
        load_dataset(content, filename)
