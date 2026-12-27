"""Leakage-safe mutual-information feature ranking utilities."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from backend.core.exceptions import InvalidRequestError

FeatureTask = Literal["classification", "regression"]


class FeatureColumnSelector(BaseEstimator, TransformerMixin):
    """Select a stable set of transformed columns inside an sklearn pipeline."""

    def __init__(self, indices: tuple[int, ...]) -> None:
        self.indices = indices

    def fit(self, values: object, target: object = None) -> FeatureColumnSelector:
        """Validate the selected indices against the training matrix width."""
        del target
        shape = getattr(values, "shape", None)
        if shape is None or len(shape) != 2:
            raise ValueError("Feature values must be a two-dimensional matrix.")
        if not self.indices or min(self.indices) < 0 or max(self.indices) >= shape[1]:
            raise ValueError("Selected feature indices are outside the matrix.")
        self.n_features_in_ = shape[1]
        return self

    def transform(self, values: object) -> object:
        """Return the selected columns while preserving sparse matrices."""
        if not hasattr(self, "n_features_in_"):
            raise ValueError("FeatureColumnSelector must be fitted before transform.")
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Feature values have a different column count than fit data.")
        return values[:, np.asarray(self.indices, dtype=np.intp)]

    def get_feature_names_out(
        self,
        input_features: object = None,
    ) -> np.ndarray:
        """Return the names corresponding to selected input columns."""
        if input_features is None:
            input_names = np.asarray(
                [f"x{index}" for index in range(self.n_features_in_)], dtype=object
            )
        else:
            input_names = np.asarray(input_features, dtype=object)
        return input_names[np.asarray(self.indices, dtype=np.intp)]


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
