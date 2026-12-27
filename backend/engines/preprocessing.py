"""Leakage-safe tabular preprocessing and train/test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from backend.core.exceptions import InvalidRequestError

ScalingMethod = Literal["standard", "minmax", "none"]


@dataclass(frozen=True)
class DatasetSplit:
    """Raw feature and target partitions created before preprocessing."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


@dataclass(frozen=True)
class PreparedSplit:
    """Transformed partitions and the fitted preprocessing pipeline."""

    x_train: Any
    x_test: Any
    y_train: pd.Series
    y_test: pd.Series
    feature_names: tuple[str, ...]
    pipeline: Pipeline


def split_dataset(
    frame: pd.DataFrame,
    target_column: str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> DatasetSplit:
    """Split a supervised dataset before fitting any transformations."""
    if target_column not in frame.columns:
        raise InvalidRequestError(
            "The requested target column does not exist.",
            details={"target_column": target_column},
        )
    if not 0 < test_size < 1:
        raise InvalidRequestError("test_size must be greater than 0 and less than 1.")
    if len(frame.index) < 2:
        raise InvalidRequestError("At least two rows are required for a data split.")
    if frame[target_column].isna().any():
        raise InvalidRequestError("The target column cannot contain missing values.")

    features = frame.drop(columns=[target_column])
    target = frame[target_column]
    if features.shape[1] == 0:
        raise InvalidRequestError("At least one feature column is required.")

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=random_state,
            stratify=target if stratify else None,
        )
    except ValueError as error:
        raise InvalidRequestError(
            "The requested train/test split is not valid for this dataset."
        ) from error

    return DatasetSplit(x_train, x_test, y_train, y_test)


def build_preprocessing_pipeline(
    training_features: pd.DataFrame,
    *,
    scaling: ScalingMethod = "standard",
) -> Pipeline:
    """Create imputing and encoding steps without fitting on held-out rows."""
    if training_features.shape[1] == 0:
        raise InvalidRequestError("At least one feature column is required.")
    if scaling not in {"standard", "minmax", "none"}:
        raise InvalidRequestError(
            "scaling must be 'standard', 'minmax', or 'none'."
        )

    datetime_columns = [
        str(column)
        for column, dtype in training_features.dtypes.items()
        if pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
    ]
    if datetime_columns:
        raise InvalidRequestError(
            "Datetime features must be converted before preprocessing.",
            details={"columns": datetime_columns},
        )

    numeric_columns = training_features.select_dtypes(
        include=["number"]
    ).columns.tolist()
    categorical_columns = [
        column for column in training_features.columns if column not in numeric_columns
    ]
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_columns:
        numeric_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median"))
        ]
        if scaling == "standard":
            numeric_steps.append(("scaler", StandardScaler()))
        elif scaling == "minmax":
            numeric_steps.append(("scaler", MinMaxScaler()))
        transformers.append(("numeric", Pipeline(numeric_steps), numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", transformer)])


def fit_transform_split(
    split: DatasetSplit,
    *,
    scaling: ScalingMethod = "standard",
) -> PreparedSplit:
    """Fit preprocessing on training rows and transform both partitions."""
    pipeline = build_preprocessing_pipeline(split.x_train, scaling=scaling)
    x_train = pipeline.fit_transform(split.x_train)
    x_test = pipeline.transform(split.x_test)
    feature_names = tuple(pipeline.get_feature_names_out().tolist())
    return PreparedSplit(
        x_train=x_train,
        x_test=x_test,
        y_train=split.y_train,
        y_test=split.y_test,
        feature_names=feature_names,
        pipeline=pipeline,
    )
