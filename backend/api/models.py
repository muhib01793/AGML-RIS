"""Authenticated model training, registry, and prediction routes."""

import hashlib
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from sqlalchemy.orm import Session

from backend.algorithms.supervised import SupervisedTask
from backend.api.auth import get_current_user
from backend.core.config import Settings
from backend.core.exceptions import PayloadTooLargeError
from backend.database.models import Model, User
from backend.database.session import get_database_session
from backend.engines.data_intelligence import load_dataset
from backend.engines.preprocessing import ScalingMethod
from backend.engines.training import train_supervised
from backend.repositories.models import ModelRepository
from backend.schemas.models import (
    ModelRegistrationResponse,
    ModelSummary,
    ModelVersionSummary,
    PredictionRequest,
    PredictionResponse,
)
from backend.schemas.training import TrainingReport
from backend.services.models import (
    predict_with_registered_model,
    register_trained_model,
)

router = APIRouter(prefix="/models", tags=["Models"])


def _model_summary(model: Model) -> ModelSummary:
    """Create a response with version metrics but no artifact path."""
    versions = [
        ModelVersionSummary(
            id=version.id,
            version_number=version.version_number,
            created_at=version.created_at,
            artifact_sha256=version.artifact_sha256,
            metrics={
                metric.metric_name: metric.value for metric in version.metrics
            },
        )
        for version in model.versions
    ]
    return ModelSummary(
        id=model.id,
        name=model.name,
        task=model.task,
        created_at=model.created_at,
        versions=versions,
    )


@router.post(
    "/train",
    response_model=ModelRegistrationResponse,
    status_code=201,
    summary="Train and register a model version",
    description=(
        "Train a supervised model, persist its complete preprocessing pipeline, "
        "and register the artifact under the authenticated account."
    ),
)
async def train_and_register_model(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    model_name: Annotated[str, Form(min_length=1, max_length=200)],
    task: Annotated[SupervisedTask, Form()],
    algorithm: Annotated[str, Form()],
    target_column: Annotated[str, Form()],
    session: Annotated[Session, Depends(get_database_session)],
    user: Annotated[User, Depends(get_current_user)],
    test_size: Annotated[float, Form(gt=0, lt=1)] = 0.2,
    random_state: Annotated[int, Form()] = 42,
    scaling: Annotated[ScalingMethod, Form()] = "standard",
    stratify: Annotated[bool | None, Form()] = None,
    top_k_features: Annotated[int | None, Form(gt=0)] = None,
) -> ModelRegistrationResponse:
    """Train a real estimator and atomically register its saved pipeline."""
    settings: Settings = request.app.state.settings
    try:
        content = await file.read(settings.max_upload_size_bytes + 1)
        if len(content) > settings.max_upload_size_bytes:
            raise PayloadTooLargeError(
                "The uploaded dataset exceeds the configured size limit.",
                details={"max_upload_size_bytes": settings.max_upload_size_bytes},
            )
        started_at = datetime.now(UTC)
        frame = load_dataset(content, file.filename or "")
        training = train_supervised(
            frame,
            target_column,
            task=task,
            algorithm=algorithm,
            test_size=test_size,
            random_state=random_state,
            scaling=scaling,
            stratify=stratify,
            top_k_features=top_k_features,
        )
        registered = register_trained_model(
            session,
            settings,
            user,
            model_name=model_name,
            training=training,
            started_at=started_at,
            run_parameters={
                "dataset_sha256": hashlib.sha256(content).hexdigest(),
                "target_column": target_column,
                "test_size": test_size,
                "random_state": random_state,
                "scaling": scaling,
                "stratify": (
                    task == "classification" if stratify is None else stratify
                ),
                "top_k_features": top_k_features,
            },
        )
        return ModelRegistrationResponse(
            model=_model_summary(registered.model),
            experiment_id=registered.experiment.id,
            run_id=registered.run.id,
            version_id=registered.version.id,
            version_number=registered.version.version_number,
            artifact_sha256=registered.artifact_sha256,
            training=TrainingReport(**training.report()),
        )
    finally:
        await file.close()


@router.get("", response_model=list[ModelSummary], summary="List owned models")
def list_models(
    session: Annotated[Session, Depends(get_database_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> list[ModelSummary]:
    """Return registry metadata for models owned by the current account."""
    return [
        _model_summary(model)
        for model in ModelRepository(session).list_owned(user.id)
    ]


@router.post(
    "/{model_id}/versions/{version_number}/predict",
    response_model=PredictionResponse,
    summary="Predict with a registered model version",
)
def predict(
    model_id: UUID,
    version_number: int,
    payload: PredictionRequest,
    request: Request,
    session: Annotated[Session, Depends(get_database_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> PredictionResponse:
    """Run batch inference with an owned artifact and exact feature columns."""
    result = predict_with_registered_model(
        session,
        request.app.state.settings,
        model_id=model_id,
        version_number=version_number,
        owner_id=user.id,
        rows=payload.rows,
        log_predictions=payload.log_predictions,
    )
    return PredictionResponse(
        model_id=model_id,
        version_id=result.version.id,
        version_number=result.version.version_number,
        predictions=result.predictions,
        prediction_id=result.prediction_id,
    )
