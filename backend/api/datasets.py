"""Dataset upload and profiling routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from sqlalchemy.orm import Session

from backend.api.auth import get_current_user
from backend.core.config import Settings
from backend.core.exceptions import PayloadTooLargeError
from backend.database.models import User
from backend.database.session import get_database_session
from backend.engines.data_intelligence import profile_dataset
from backend.schemas.datasets import DatasetIngestionResponse, DatasetProfile
from backend.services.datasets import ingest_dataset

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post(
    "/profile",
    response_model=DatasetProfile,
    summary="Profile an uploaded dataset",
    description=(
        "Analyze a CSV, JSON records, Parquet, or Excel (.xlsx) file in memory. "
        "The uploaded dataset is not persisted."
    ),
)
async def profile_uploaded_dataset(
    request: Request,
    file: Annotated[UploadFile, File(...)],
) -> DatasetProfile:
    """Validate and profile one bounded upload without saving it."""
    max_upload_size = request.app.state.settings.max_upload_size_bytes
    try:
        content = await file.read(max_upload_size + 1)
        if len(content) > max_upload_size:
            raise PayloadTooLargeError(
                "The uploaded dataset exceeds the configured size limit.",
                details={"max_upload_size_bytes": max_upload_size},
            )
        return profile_dataset(content, file.filename or "")
    finally:
        await file.close()


@router.post(
    "",
    response_model=DatasetIngestionResponse,
    status_code=201,
    summary="Store and version an uploaded dataset",
    description=(
        "Persist the uploaded CSV, JSON, Parquet, or Excel file outside the "
        "database and save its profile and version metadata. Requires DATABASE_URL."
    ),
)
async def ingest_uploaded_dataset(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    session: Annotated[Session, Depends(get_database_session)],
    user: Annotated[User, Depends(get_current_user)],
    dataset_name: Annotated[str | None, Form()] = None,
) -> DatasetIngestionResponse:
    """Persist the upload, its version metadata, and its data profile."""
    settings: Settings = request.app.state.settings
    try:
        content = await file.read(settings.max_upload_size_bytes + 1)
        if len(content) > settings.max_upload_size_bytes:
            raise PayloadTooLargeError(
                "The uploaded dataset exceeds the configured size limit.",
                details={"max_upload_size_bytes": settings.max_upload_size_bytes},
            )
        result = ingest_dataset(
            session,
            settings,
            content=content,
            filename=file.filename or "",
            dataset_name=dataset_name,
            owner_id=user.id,
        )
        return DatasetIngestionResponse(
            dataset_id=result.dataset_id,
            dataset_name=result.dataset_name,
            version_id=result.version_id,
            version_number=result.version_number,
            sha256=result.sha256,
            profile=result.profile,
        )
    finally:
        await file.close()
