"""Validated classical supervised estimator registry."""

from __future__ import annotations

from typing import Any, Literal

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from backend.core.exceptions import InvalidRequestError

SupervisedTask = Literal["classification", "regression"]

_MODEL_REGISTRY: dict[
    SupervisedTask,
    dict[str, type[BaseEstimator]],
] = {
    "regression": {
        "linear_regression": LinearRegression,
        "ridge": Ridge,
        "lasso": Lasso,
        "elastic_net": ElasticNet,
        "decision_tree": DecisionTreeRegressor,
        "random_forest": RandomForestRegressor,
        "extra_trees": ExtraTreesRegressor,
        "gradient_boosting": GradientBoostingRegressor,
    },
    "classification": {
        "logistic_regression": LogisticRegression,
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
        "extra_trees": ExtraTreesClassifier,
        "gradient_boosting": GradientBoostingClassifier,
        "svm": SVC,
        "knn": KNeighborsClassifier,
        "naive_bayes": GaussianNB,
    },
}


def available_algorithms(task: SupervisedTask) -> tuple[str, ...]:
    """Return algorithm identifiers available for one supervised task."""
    if task not in _MODEL_REGISTRY:
        raise InvalidRequestError("task must be 'classification' or 'regression'.")
    return tuple(_MODEL_REGISTRY[task])


def create_estimator(
    task: SupervisedTask,
    algorithm: str,
    *,
    random_state: int = 42,
) -> BaseEstimator:
    """Create a fresh estimator with practical, reproducible defaults."""
    if task not in _MODEL_REGISTRY:
        raise InvalidRequestError("task must be 'classification' or 'regression'.")
    estimator_class = _MODEL_REGISTRY[task].get(algorithm)
    if estimator_class is None:
        available = ", ".join(_MODEL_REGISTRY[task])
        raise InvalidRequestError(
            f"Unsupported {task} algorithm.",
            details={"algorithm": algorithm, "available_algorithms": available},
        )

    parameters: dict[str, Any] = {}
    if algorithm in {
        "decision_tree",
        "random_forest",
        "extra_trees",
        "gradient_boosting",
        "svm",
    }:
        parameters["random_state"] = random_state
    if algorithm in {"random_forest", "extra_trees"}:
        parameters["n_estimators"] = 100
        parameters["n_jobs"] = -1
    if algorithm == "logistic_regression":
        parameters["max_iter"] = 1000
    if algorithm == "svm":
        parameters["probability"] = True

    return estimator_class(**parameters)
