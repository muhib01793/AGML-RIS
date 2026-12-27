"""Request and response models for the model registry."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from backend.schemas.training import TrainingReport


class ModelVersionSummary(BaseModel):
    """Registry metadata and measured metrics for one artifact version."""

    id: UUID
    version_number: int = Field(ge=1)
    created_at: datetime
    artifact_sha256: str | None = None
    metrics: dict[str, float]


class ModelSummary(BaseModel):
    """Owned logical model and its registered versions."""

    id: UUID
    name: str
    task: Literal["classification", "regression"]
    created_at: datetime
    versions: list[ModelVersionSummary]


class ModelRegistrationResponse(BaseModel):
    """New registry version and the training report that produced it."""

    model: ModelSummary
    experiment_id: UUID
    run_id: UUID
    version_id: UUID
    version_number: int
    artifact_sha256: str
    training: TrainingReport


class PredictionRequest(BaseModel):
    """A row batch and an opt-in flag for storing input/output records."""

    rows: list[dict[str, Any]] = Field(min_length=1, max_length=1000)
    log_predictions: bool = False


class PredictionResponse(BaseModel):
    """Predictions from the requested model version."""

    model_id: UUID
    version_id: UUID
    version_number: int
    predictions: list[Any]
    prediction_id: UUID | None = None
