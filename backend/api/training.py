"""Supervised training and algorithm discovery endpoints."""

from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile

from backend.algorithms.supervised import (
    SupervisedTask,
    available_algorithms,
)
from backend.core.exceptions import PayloadTooLargeError
from backend.engines.data_intelligence import load_dataset
from backend.engines.preprocessing import ScalingMethod
from backend.engines.training import train_supervised
from backend.schemas.training import AlgorithmCatalog, TrainingReport

router = APIRouter(prefix="/training", tags=["Training"])


@router.get(
    "/algorithms",
    response_model=AlgorithmCatalog,
    summary="List supported supervised algorithms",
)
def list_algorithms() -> AlgorithmCatalog:
    """Return the algorithms currently available for training."""
    return AlgorithmCatalog(
        classification=list(available_algorithms("classification")),
        regression=list(available_algorithms("regression")),
    )


@router.post(
    "/run",
    response_model=TrainingReport,
    summary="Train and evaluate a supervised model",
    description=(
        "Train on an uploaded CSV, JSON, Parquet, or Excel workbook. "
        "The fitted model and dataset remain in memory for this request only."
    ),
)
async def run_training(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    task: Annotated[SupervisedTask, Form()],
    algorithm: Annotated[str, Form()],
    target_column: Annotated[str, Form()],
    test_size: Annotated[float, Form(gt=0, lt=1)] = 0.2,
    random_state: Annotated[int, Form()] = 42,
    scaling: Annotated[ScalingMethod, Form()] = "standard",
    stratify: Annotated[bool | None, Form()] = None,
    top_k_features: Annotated[int | None, Form(gt=0)] = None,
) -> TrainingReport:
    """Train a requested estimator and return only measured test metrics."""
    max_upload_size = request.app.state.settings.max_upload_size_bytes
    try:
        content = await file.read(max_upload_size + 1)
        if len(content) > max_upload_size:
            raise PayloadTooLargeError(
                "The uploaded dataset exceeds the configured size limit.",
                details={"max_upload_size_bytes": max_upload_size},
            )
        frame = load_dataset(content, file.filename or "")
        result = train_supervised(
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
        return TrainingReport(**result.report())
    finally:
        await file.close()
