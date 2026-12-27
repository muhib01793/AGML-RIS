"""Response models for tracked experiments and training runs."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel


class ExperimentRunSummary(BaseModel):
    """Parameters and measured results for one completed training run."""

    id: UUID
    task: Literal["classification", "regression"]
    algorithm: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    parameters: dict[str, Any]
    metrics: dict[str, Any] | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class ExperimentSummary(BaseModel):
    """Owned experiment and its tracked runs."""

    id: UUID
    name: str
    description: str | None
    created_at: datetime
    runs: list[ExperimentRunSummary]
