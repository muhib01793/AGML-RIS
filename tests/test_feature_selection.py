"""Tests for train-only mutual-information feature ranking."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from backend.core.exceptions import InvalidRequestError
from backend.engines.feature_selection import rank_features_by_mutual_information
from backend.engines.preprocessing import fit_transform_split, split_dataset


@pytest.mark.parametrize("as_sparse", [False, True])
def test_mutual_information_ranks_predictive_features(as_sparse: bool) -> None:
    values = np.arange(80, dtype=float)
    frame = pd.DataFrame(
        {
            "signal": values,
            "noise": np.random.default_rng(17).normal(size=80),
            "group": np.where(values > 39, "high", "low"),
            "target": np.where(values > 39, "positive", "negative"),
        }
    )
    split = split_dataset(
        frame,
        "target",
        test_size=0.25,
        random_state=8,
        stratify=True,
    )
    prepared = fit_transform_split(split)
    matrix = (
        sparse.csr_matrix(prepared.x_train)
        if as_sparse
        else prepared.x_train.toarray()
        if sparse.issparse(prepared.x_train)
        else prepared.x_train
    )

    scores = rank_features_by_mutual_information(
        matrix,
        split.y_train,
        prepared.feature_names,
        task="classification",
        random_state=8,
    )

    signal_score = scores[prepared.feature_names.index("numeric__signal")]
    noise_score = scores[prepared.feature_names.index("numeric__noise")]
    assert signal_score > noise_score
    assert all(np.isfinite(score) and score >= 0 for score in scores)


def test_mutual_information_rejects_incompatible_shapes() -> None:
    with pytest.raises(InvalidRequestError, match="equal length"):
        rank_features_by_mutual_information(
            np.ones((5, 1)),
            np.ones(4),
            ("numeric__value",),
            task="regression",
        )
