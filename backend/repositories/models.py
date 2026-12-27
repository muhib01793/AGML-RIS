"""Database access helpers for owned models and their versions."""

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.database.models import Model, ModelVersion


class ModelRepository:
    """Model registry queries scoped to an authenticated owner."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def find_by_name(self, name: str) -> Model | None:
        """Return a globally named model, if present."""
        return self.session.scalar(
            select(Model).where(Model.name == name).with_for_update()
        )

    def find_owned(self, model_id: UUID, owner_id: UUID) -> Model | None:
        """Return a model only when the authenticated account owns it."""
        return self.session.scalar(
            select(Model)
            .where(Model.id == model_id, Model.owner_id == owner_id)
            .options(selectinload(Model.versions).selectinload(ModelVersion.metrics))
        )

    def list_owned(self, owner_id: UUID) -> list[Model]:
        """List model metadata and versions belonging to one account."""
        return list(
            self.session.scalars(
                select(Model)
                .where(Model.owner_id == owner_id)
                .options(selectinload(Model.versions).selectinload(ModelVersion.metrics))
                .order_by(Model.created_at.desc(), Model.name)
            )
        )

    def next_version_number(self, model_id: UUID) -> int:
        """Return the next version number for a logical model."""
        latest = self.session.scalar(
            select(func.max(ModelVersion.version_number)).where(
                ModelVersion.model_id == model_id
            )
        )
        return (latest or 0) + 1
