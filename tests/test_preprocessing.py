"""Tests for split-before-fit tabular preprocessing."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from backend.core.exceptions import InvalidRequestError
from backend.engines.preprocessing import fit_transform_split, split_dataset


def test_preprocessing_fits_imputation_scaling_and_encoding_on_training_rows() -> None:
    frame = pd.DataFrame(
        {
            "score": [10, 20, None, 40, 50, 60, 70, 80, 90, 100, 110, 120],
            "city": ["a", "a", "b", "b", "c", "c"] * 2,
            "target": ["yes", "no"] * 6,
        }
    )

    split = split_dataset(frame, "target", test_size=0.25, stratify=True)
    prepared = fit_transform_split(split)

    assert split.x_train.shape[0] == 9
    assert split.x_test.shape[0] == 3
    assert "target" not in prepared.feature_names
    assert any("city_" in name for name in prepared.feature_names)
    assert prepared.x_train.shape[0] == 9
    assert prepared.x_test.shape[0] == 3

    transformer = prepared.pipeline.named_steps["preprocessor"]
    numeric_pipeline = transformer.named_transformers_["numeric"]
    imputer = numeric_pipeline.named_steps["imputer"]
    scaler = numeric_pipeline.named_steps["scaler"]
    training_median = split.x_train["score"].median()
    expected_training_mean = split.x_train["score"].fillna(training_median).mean()
    assert imputer.statistics_[0] == training_median
    assert scaler.mean_[0] == pytest.approx(expected_training_mean)

    values = prepared.x_train.toarray() if sparse.issparse(prepared.x_train) else prepared.x_train
    assert np.isfinite(values).all()


def test_preprocessing_can_skip_numeric_scaling() -> None:
    frame = pd.DataFrame({"value": [1, 2, 3, 4], "target": [0, 1, 0, 1]})

    prepared = fit_transform_split(
        split_dataset(frame, "target", test_size=0.5),
        scaling="none",
    )

    numeric_pipeline = prepared.pipeline.named_steps["preprocessor"].named_transformers_[
        "numeric"
    ]
    assert "scaler" not in numeric_pipeline.named_steps


@pytest.mark.parametrize(
    ("frame", "target", "test_size"),
    [
        (pd.DataFrame({"value": [1, 2]}), "missing", 0.2),
        (pd.DataFrame({"value": [1], "target": [0]}), "target", 0.2),
        (pd.DataFrame({"value": [1, 2], "target": [0, None]}), "target", 0.5),
        (pd.DataFrame({"value": [1, 2], "target": [0, 1]}), "target", 1.0),
    ],
)
def test_rejects_invalid_supervised_splits(
    frame: pd.DataFrame,
    target: str,
    test_size: float,
) -> None:
    with pytest.raises(InvalidRequestError):
        split_dataset(frame, target, test_size=test_size)
