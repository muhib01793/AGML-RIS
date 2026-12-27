"""Transactional dataset storage, versioning, and profiling service."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.core.exceptions import (
    InvalidRequestError,
    ResourceConflictError,
    ServiceUnavailableError,
)
from backend.database.models import DataProfile, DatasetVersion
from backend.engines.data_intelligence import profile_dataset
from backend.repositories.datasets import DatasetRepository
from backend.schemas.datasets import DatasetProfile


@dataclass(frozen=True)
class DatasetIngestionResult:
    """Persisted dataset and version metadata plus its measured profile."""

    dataset_id: UUID
    dataset_name: str
    version_id: UUID
    version_number: int
    sha256: str
    profile: DatasetProfile


def _normalized_dataset_name(dataset_name: str | None, filename: str) -> str:
    basename = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    candidate = dataset_name if dataset_name is not None else Path(basename).stem
    normalized = " ".join(candidate.strip().split())
    if not normalized:
        raise InvalidRequestError("A dataset name is required.")
    if len(normalized) > 200:
        raise InvalidRequestError("Dataset names must be 200 characters or fewer.")
    return normalized


def _remove_file(path: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)


def ingest_dataset(
    session: Session,
    settings: Settings,
    *,
    content: bytes,
    filename: str,
    dataset_name: str | None = None,
    owner_id: UUID | None = None,
) -> DatasetIngestionResult:
    """Persist file bytes atomically and create a version/profile transaction.

    User-provided filenames are stored as metadata only. Disk paths are built
    from generated identifiers, and a newly written artifact is removed if the
    database transaction fails.
    """
    profile = profile_dataset(content, filename)
    name = _normalized_dataset_name(dataset_name, filename)
    original_filename = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    if len(original_filename) > 255:
        raise InvalidRequestError("Filenames must be 255 characters or fewer.")

    suffix = Path(original_filename).suffix.lower()
    digest = hashlib.sha256(content).hexdigest()
    repository = DatasetRepository(session)
    dataset = repository.find_by_name(name, owner_id=owner_id)
    if dataset is None:
        dataset = repository.create_dataset(name, owner_id=owner_id)
    version_number = repository.next_version_number(dataset.id)

    storage_root = Path(settings.dataset_storage_dir).expanduser().resolve()
    target = (
        storage_root
        / str(dataset.id)
        / f"v{version_number}-{uuid4().hex[:8]}-{digest[:12]}{suffix}"
    )
    temporary: Path | None = None
    stored_file: Path | None = None

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        temporary.write_bytes(content)
        os.replace(temporary, target)
        stored_file = target

        version = repository.add_version(
            DatasetVersion(
                dataset=dataset,
                version_number=version_number,
                original_filename=original_filename,
                file_format=suffix.removeprefix("."),
                storage_uri=stored_file.as_uri(),
                sha256=digest,
                row_count=profile.row_count,
                column_count=profile.column_count,
            )
        )
        session.add(
            DataProfile(
                dataset_version=version,
                profile=profile.model_dump(mode="json"),
            )
        )
        session.commit()
    except IntegrityError as error:
        session.rollback()
        _remove_file(temporary)
        _remove_file(stored_file)
        raise ResourceConflictError(
            "The dataset changed during upload. Retry the request."
        ) from error
    except OSError as error:
        session.rollback()
        _remove_file(temporary)
        _remove_file(stored_file)
        raise ServiceUnavailableError(
            "Dataset storage is temporarily unavailable."
        ) from error
    except Exception:
        session.rollback()
        _remove_file(temporary)
        _remove_file(stored_file)
        raise

    return DatasetIngestionResult(
        dataset_id=dataset.id,
        dataset_name=dataset.name,
        version_id=version.id,
        version_number=version.version_number,
        sha256=digest,
        profile=profile,
    )
