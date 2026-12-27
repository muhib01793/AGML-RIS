"""Database queries and writes for dataset records."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database.models import Dataset, DatasetVersion


class DatasetRepository:
    """Dataset persistence operations within a caller-owned transaction."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def find_by_name(
        self,
        name: str,
        *,
        owner_id: UUID | None = None,
    ) -> Dataset | None:
        """Lock and return a dataset owned by the supplied principal."""
        statement = select(Dataset).where(Dataset.name == name)
        if owner_id is None:
            statement = statement.where(Dataset.owner_id.is_(None))
        else:
            statement = statement.where(Dataset.owner_id == owner_id)
        return self.session.scalar(statement.with_for_update())

    def create_dataset(
        self,
        name: str,
        *,
        owner_id: UUID | None = None,
    ) -> Dataset:
        """Add a logical dataset and flush its generated identifier."""
        dataset = Dataset(name=name, owner_id=owner_id)
        self.session.add(dataset)
        self.session.flush()
        return dataset

    def next_version_number(self, dataset_id: UUID) -> int:
        """Return the next monotonically increasing dataset version number."""
        latest = self.session.scalar(
            select(func.max(DatasetVersion.version_number)).where(
                DatasetVersion.dataset_id == dataset_id
            )
        )
        return (latest or 0) + 1

    def add_version(self, version: DatasetVersion) -> DatasetVersion:
        """Add and flush one immutable dataset version record."""
        self.session.add(version)
        self.session.flush()
        return version
