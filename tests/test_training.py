"""Tests for real supervised model training and evaluation."""

import numpy as np
import pandas as pd
import pytest

from backend.core.exceptions import InvalidRequestError
from backend.engines.training import train_supervised


def test_trains_and_evaluates_a_regression_pipeline() -> None:
    values = np.linspace(-4, 4, 80)
    frame = pd.DataFrame(
        {
            "value": values,
            "region": ["north", "south"] * 40,
            "target": 3 * values + 2,
        }
    )

    result = train_supervised(
        frame,
        "target",
        task="regression",
        algorithm="ridge",
        test_size=0.25,
    )

    assert result.train_rows == 60
    assert result.test_rows == 20
    assert result.metrics["r2"] is not None
    assert result.metrics["r2"] > 0.99
    assert result.confusion is None
    predictions = result.pipeline.predict(frame.drop(columns=["target"]))
    assert len(predictions) == len(frame)


def test_trains_and_evaluates_a_classification_pipeline() -> None:
    values = np.linspace(-3, 3, 90)
    frame = pd.DataFrame(
        {
            "value": values,
            "region": ["north", "south", "west"] * 30,
            "target": np.where(values > 0, "positive", "negative"),
        }
    )

    result = train_supervised(
        frame,
        "target",
        task="classification",
        algorithm="logistic_regression",
        test_size=0.2,
        random_state=4,
    )

    assert result.metrics["accuracy"] == 1.0
    assert result.metrics["f1"] == 1.0
    assert result.metrics["roc_auc"] == 1.0
    assert result.confusion is not None
    assert result.class_labels == ["negative", "positive"]
    assert result.report()["algorithm"] == "logistic_regression"


@pytest.mark.parametrize(
    ("task", "algorithm"),
    [
        ("clustering", "kmeans"),
        ("regression", "logistic_regression"),
    ],
)
def test_rejects_unsupported_training_choices(task: str, algorithm: str) -> None:
    frame = pd.DataFrame({"feature": [0, 1, 2, 3], "target": [0, 1, 2, 3]})

    with pytest.raises(InvalidRequestError):
        train_supervised(
            frame,
            "target",
            task=task,  # type: ignore[arg-type]
            algorithm=algorithm,
        )
