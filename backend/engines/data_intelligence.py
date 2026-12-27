"""Dataset loading, validation, and profiling primitives."""

from __future__ import annotations

import json
import math
import zipfile
from io import BytesIO
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from backend.core.exceptions import InvalidRequestError
from backend.schemas.datasets import DatasetColumnProfile, DatasetProfile, Statistic

SUPPORTED_DATASET_FORMATS = {".csv", ".json", ".parquet", ".xlsx"}


def load_dataset(content: bytes, filename: str) -> pd.DataFrame:
    """Load a supported in-memory dataset without writing user data to disk."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_DATASET_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_DATASET_FORMATS))
        raise InvalidRequestError(
            f"Unsupported dataset format. Supported extensions: {supported}."
        )
    if not content:
        raise InvalidRequestError("The uploaded dataset is empty.")

    try:
        if suffix == ".csv":
            frame = pd.read_csv(BytesIO(content))
        elif suffix == ".parquet":
            frame = pd.read_parquet(BytesIO(content))
        elif suffix == ".xlsx":
            frame = pd.read_excel(BytesIO(content), engine="openpyxl")
        else:
            records = json.loads(content.decode("utf-8-sig"))
            if not isinstance(records, list) or any(
                not isinstance(record, dict) for record in records
            ):
                raise InvalidRequestError(
                    "JSON datasets must contain an array of objects."
                )
            frame = pd.DataFrame.from_records(records)
    except InvalidRequestError:
        raise
    except (
        ImportError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        raise InvalidRequestError(
            "The uploaded file could not be parsed as the declared dataset format."
        ) from error

    if frame.columns.has_duplicates:
        raise InvalidRequestError("Dataset column names must be unique.")
    if frame.empty and len(frame.columns) == 0:
        raise InvalidRequestError("The dataset must contain at least one column.")
    return frame


def _clean_statistic(value: Any) -> Statistic:
    """Convert pandas and NumPy scalars to finite JSON-compatible values."""
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def profile_dataframe(frame: pd.DataFrame) -> DatasetProfile:
    """Build a data quality and descriptive profile from a DataFrame."""
    if frame.columns.has_duplicates:
        raise InvalidRequestError("Dataset column names must be unique.")
    if len(frame.columns) == 0:
        raise InvalidRequestError("The dataset must contain at least one column.")

    row_count = len(frame.index)
    column_profiles: list[DatasetColumnProfile] = []

    for name, series in frame.items():
        missing_count = int(series.isna().sum())
        non_null = series.dropna()
        statistics: dict[str, Statistic] = {}

        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            if not non_null.empty:
                statistics = {
                    "minimum": _clean_statistic(non_null.min()),
                    "maximum": _clean_statistic(non_null.max()),
                    "mean": _clean_statistic(non_null.mean()),
                    "standard_deviation": _clean_statistic(non_null.std()),
                }
        elif not non_null.empty:
            frequencies = non_null.value_counts(dropna=True)
            if not frequencies.empty:
                statistics = {
                    "most_frequent_value": _clean_statistic(frequencies.index[0]),
                    "most_frequent_count": int(frequencies.iloc[0]),
                }

        column_profiles.append(
            DatasetColumnProfile(
                name=str(name),
                dtype=str(series.dtype),
                non_null_count=int(series.notna().sum()),
                missing_count=missing_count,
                missing_percentage=(
                    (missing_count / row_count) * 100 if row_count else 0.0
                ),
                unique_count=int(series.nunique(dropna=True)),
                statistics=statistics,
            )
        )

    return DatasetProfile(
        row_count=row_count,
        column_count=len(frame.columns),
        duplicate_row_count=int(frame.duplicated().sum()),
        total_missing_cells=int(frame.isna().sum().sum()),
        memory_usage_bytes=int(frame.memory_usage(index=True, deep=True).sum()),
        columns=column_profiles,
    )


def profile_dataset(content: bytes, filename: str) -> DatasetProfile:
    """Load and profile one dataset in a single call."""
    return profile_dataframe(load_dataset(content, filename))
