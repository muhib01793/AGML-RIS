"""Dataset upload and profiling routes."""

from typing import Annotated

from fastapi import APIRouter, File, Request, UploadFile

from backend.core.exceptions import PayloadTooLargeError
from backend.engines.data_intelligence import profile_dataset
from backend.schemas.datasets import DatasetProfile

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
