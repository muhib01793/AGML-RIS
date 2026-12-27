"""Supervised model training and held-out evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from backend.algorithms.supervised import SupervisedTask, create_estimator
from backend.core.exceptions import InvalidRequestError
from backend.engines.preprocessing import (
    ScalingMethod,
    build_preprocessing_pipeline,
    split_dataset,
)


@dataclass(frozen=True)
class TrainingResult:
    """A fitted in-memory pipeline and metrics from its held-out test set."""

    task: SupervisedTask
    algorithm: str
    target_column: str
    train_rows: int
    test_rows: int
    feature_names: tuple[str, ...]
    metrics: dict[str, float | None]
    confusion: list[list[int]] | None
    class_labels: list[str] | None
    pipeline: Pipeline

    def report(self) -> dict[str, Any]:
        """Return JSON-compatible metadata without the executable model."""
        return {
            "task": self.task,
            "algorithm": self.algorithm,
            "target_column": self.target_column,
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "feature_names": list(self.feature_names),
            "metrics": self.metrics,
            "confusion_matrix": self.confusion,
            "class_labels": self.class_labels,
        }


def _regression_metrics(
    actual: pd.Series,
    predicted: Any,
) -> dict[str, float | None]:
    actual_values = actual.to_numpy()
    mae = float(mean_absolute_error(actual_values, predicted))
    mse = float(mean_squared_error(actual_values, predicted))
    return {
        "mae": mae,
        "mse": mse,
        "rmse": sqrt(mse),
        "r2": float(r2_score(actual_values, predicted)) if len(actual) > 1 else None,
        "mape": (
            float(mean_absolute_percentage_error(actual_values, predicted) * 100)
            if not (actual_values == 0).any()
            else None
        ),
    }


def _classification_metrics(
    estimator: Any,
    actual: pd.Series,
    predicted: Any,
    probabilities: Any | None,
) -> tuple[dict[str, float | None], list[list[int]], list[str]]:
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(
            precision_score(actual, predicted, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(actual, predicted, average="weighted", zero_division=0)
        ),
        "f1": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
    }
    model_classes = estimator.classes_
    labels = [str(label) for label in model_classes]
    matrix = confusion_matrix(actual, predicted, labels=model_classes).tolist()

    metrics["roc_auc"] = None
    metrics["log_loss"] = None
    if probabilities is not None:
        try:
            metrics["log_loss"] = float(
                log_loss(actual, probabilities, labels=model_classes)
            )
        except ValueError:
            metrics["log_loss"] = None
        try:
            if len(model_classes) == 2:
                metrics["roc_auc"] = float(
                    roc_auc_score(actual, probabilities[:, 1])
                )
            else:
                metrics["roc_auc"] = float(
                    roc_auc_score(
                        actual,
                        probabilities,
                        labels=model_classes,
                        multi_class="ovr",
                        average="weighted",
                    )
                )
        except ValueError:
            metrics["roc_auc"] = None

    return metrics, matrix, labels


def train_supervised(
    frame: pd.DataFrame,
    target_column: str,
    *,
    task: SupervisedTask,
    algorithm: str,
    test_size: float = 0.2,
    random_state: int = 42,
    scaling: ScalingMethod = "standard",
    stratify: bool | None = None,
) -> TrainingResult:
    """Train a real estimator and evaluate it on held-out rows.

    Imputation, scaling, and category encoding are fit as part of the model
    pipeline on training rows only. The returned model remains in memory.
    """
    if task not in {"classification", "regression"}:
        raise InvalidRequestError("task must be 'classification' or 'regression'.")
    split = split_dataset(
        frame,
        target_column,
        test_size=test_size,
        random_state=random_state,
        stratify=task == "classification" if stratify is None else stratify,
    )
    estimator = create_estimator(task, algorithm, random_state=random_state)
    preprocessing = build_preprocessing_pipeline(split.x_train, scaling=scaling)
    pipeline = Pipeline(
        steps=[("preprocessor", preprocessing), ("estimator", estimator)]
    )

    try:
        pipeline.fit(split.x_train, split.y_train)
        predictions = pipeline.predict(split.x_test)
    except (TypeError, ValueError) as error:
        raise InvalidRequestError(
            "The model could not train with this dataset and configuration."
        ) from error

    if task == "regression":
        metrics = _regression_metrics(split.y_test, predictions)
        confusion = None
        class_labels = None
    else:
        fitted_estimator = pipeline.named_steps["estimator"]
        probabilities = (
            pipeline.predict_proba(split.x_test)
            if hasattr(pipeline, "predict_proba")
            else None
        )
        metrics, confusion, class_labels = _classification_metrics(
            fitted_estimator,
            split.y_test,
            predictions,
            probabilities,
        )

    feature_names = tuple(
        pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    )
    return TrainingResult(
        task=task,
        algorithm=algorithm,
        target_column=target_column,
        train_rows=len(split.x_train),
        test_rows=len(split.x_test),
        feature_names=feature_names,
        metrics=metrics,
        confusion=confusion,
        class_labels=class_labels,
        pipeline=pipeline,
    )
