"""Process health endpoints for orchestration and uptime checks."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Minimal health payload that does not expose deployment details."""

    status: Literal["ok"] = "ok"


router = APIRouter(prefix="/health", tags=["Health"])


@router.get("/live", response_model=HealthResponse, summary="Check process liveness")
async def live() -> HealthResponse:
    """Report that the API process is running."""
    return HealthResponse()


@router.get("/ready", response_model=HealthResponse, summary="Check API readiness")
async def ready() -> HealthResponse:
    """Report that the API can accept requests.

    This endpoint will include backing-service checks when database and worker
    integrations are introduced.
    """
    return HealthResponse()
