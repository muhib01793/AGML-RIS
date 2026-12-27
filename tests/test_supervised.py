"""Tests for the classical supervised estimator registry."""

import pytest
from sklearn.base import BaseEstimator

from backend.algorithms.supervised import available_algorithms, create_estimator
from backend.core.exceptions import InvalidRequestError


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_every_registered_algorithm_creates_a_fresh_estimator(task: str) -> None:
    algorithms = available_algorithms(task)  # type: ignore[arg-type]

    assert algorithms
    for algorithm in algorithms:
        first = create_estimator(task, algorithm)  # type: ignore[arg-type]
        second = create_estimator(task, algorithm)  # type: ignore[arg-type]

        assert isinstance(first, BaseEstimator)
        assert first is not second


def test_rejects_unknown_task_and_algorithm() -> None:
    with pytest.raises(InvalidRequestError):
        create_estimator("clustering", "kmeans")  # type: ignore[arg-type]

    with pytest.raises(InvalidRequestError):
        create_estimator("regression", "logistic_regression")


def test_ensemble_estimators_use_reproducible_parameters() -> None:
    first = create_estimator("classification", "random_forest", random_state=7)
    second = create_estimator("classification", "random_forest", random_state=7)

    assert first.get_params()["random_state"] == 7
    assert first.get_params() == second.get_params()
