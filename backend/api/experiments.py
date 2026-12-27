"""Authenticated endpoints for experiment history and measured runs."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.api.auth import get_current_user
from backend.core.exceptions import ResourceNotFoundError
from backend.database.models import Experiment, User
from backend.database.session import get_database_session
from backend.repositories.experiments import ExperimentRepository
from backend.schemas.experiments import ExperimentRunSummary, ExperimentSummary

router = APIRouter(prefix="/experiments", tags=["Experiments"])


def _experiment_summary(experiment: Experiment) -> ExperimentSummary:
    """Build a response from persisted run parameters and metrics."""
    return ExperimentSummary(
        id=experiment.id,
        name=experiment.name,
        description=experiment.description,
        created_at=experiment.created_at,
        runs=[
            ExperimentRunSummary(
                id=run.id,
                task=run.task,
                algorithm=run.algorithm,
                status=run.status,
                parameters=run.parameters,
                metrics=run.metrics,
                created_at=run.created_at,
                started_at=run.started_at,
                finished_at=run.finished_at,
            )
            for run in experiment.runs
        ],
    )


@router.get(
    "",
    response_model=list[ExperimentSummary],
    summary="List owned experiments and training runs",
)
def list_experiments(
    session: Annotated[Session, Depends(get_database_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> list[ExperimentSummary]:
    """Return experiments and successful training runs for the current user."""
    return [
        _experiment_summary(experiment)
        for experiment in ExperimentRepository(session).list_owned(user.id)
    ]


@router.get(
    "/{experiment_id}",
    response_model=ExperimentSummary,
    summary="Get one owned experiment",
)
def get_experiment(
    experiment_id: UUID,
    session: Annotated[Session, Depends(get_database_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> ExperimentSummary:
    """Return one experiment only when owned by the current account."""
    experiment = ExperimentRepository(session).find_owned(experiment_id, user.id)
    if experiment is None:
        raise ResourceNotFoundError("The requested experiment does not exist.")
    return _experiment_summary(experiment)
