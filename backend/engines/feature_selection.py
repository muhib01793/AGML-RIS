"""Leakage-safe mutual-information feature ranking utilities."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import sparse
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from backend.core.exceptions import InvalidRequestError

FeatureTask = Literal["classification", "regression"]


def rank_features_by_mutual_information(
    values: object,
    target: object,
    feature_names: tuple[str, ...],
    *,
    task: FeatureTask,
    random_state: int = 42,
) -> tuple[float, ...]:
    """Score transformed columns without densifying a whole sparse matrix.

    Categorical columns produced by the tabular preprocessing pipeline are
    treated as discrete. Numeric columns are treated as continuous. Callers
    should pass training rows only so the ranking cannot inspect holdout data.
    """
    matrix = values
    if not hasattr(matrix, "shape") or len(matrix.shape) != 2:
        raise InvalidRequestError("Feature values must be a two-dimensional matrix.")
    if matrix.shape[1] != len(feature_names):
        raise InvalidRequestError(
            "Feature names must match the transformed feature columns."
        )
    target_values = np.asarray(target)
    if target_values.ndim != 1 or target_values.shape[0] != matrix.shape[0]:
        raise InvalidRequestError("Feature rows and target values must have equal length.")
    if task not in {"classification", "regression"}:
        raise InvalidRequestError("task must be 'classification' or 'regression'.")
    if matrix.shape[0] < 4:
        raise InvalidRequestError(
            "At least four training rows are required for mutual-information ranking."
        )

    score_function = (
        mutual_info_classif if task == "classification" else mutual_info_regression
    )
    scores: list[float] = []
    discrete = [name.startswith("categorical__") for name in feature_names]
    try:
        for index, is_discrete in enumerate(discrete):
            column = matrix[:, index]
            if sparse.issparse(column):
                column = column.toarray()
            column_values = np.asarray(column).reshape(-1, 1)
            score = score_function(
                column_values,
                target_values,
                discrete_features=is_discrete,
                random_state=random_state,
            )[0]
            scores.append(float(score))
    except (TypeError, ValueError) as error:
        raise InvalidRequestError(
            "Mutual-information ranking could not process this target and features."
        ) from error

    return tuple(scores)
