"""API response schemas for supervised training."""

from typing import Literal

from pydantic import BaseModel, Field


class AlgorithmCatalog(BaseModel):
    """Supervised algorithms available to a training request."""

    classification: list[str]
    regression: list[str]


class TrainingReport(BaseModel):
    """Held-out evaluation report returned after a training run."""

    task: Literal["classification", "regression"]
    algorithm: str
    target_column: str
    train_rows: int = Field(ge=1)
    test_rows: int = Field(ge=1)
    feature_names: list[str]
    metrics: dict[str, float | None]
    confusion_matrix: list[list[int]] | None = None
    class_labels: list[str] | None = None
