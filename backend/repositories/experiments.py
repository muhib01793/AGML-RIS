"""Database access helpers for experiment tracking."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.database.models import Experiment, ExperimentRun


class ExperimentRepository:
    """Queries experiments and runs within an authenticated owner's scope."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def find_by_name(self, name: str, owner_id: UUID) -> Experiment | None:
        """Return an owner's experiment with a matching name."""
        return self.session.scalar(
            select(Experiment)
            .where(Experiment.name == name, Experiment.owner_id == owner_id)
            .with_for_update()
        )

    def create(self, name: str, owner_id: UUID) -> Experiment:
        """Add one experiment and flush its generated identifier."""
        experiment = Experiment(name=name, owner_id=owner_id)
        self.session.add(experiment)
        self.session.flush()
        return experiment

    def list_owned(self, owner_id: UUID) -> list[Experiment]:
        """List owned experiments and eager-load their runs."""
        return list(
            self.session.scalars(
                select(Experiment)
                .where(Experiment.owner_id == owner_id)
                .options(selectinload(Experiment.runs))
                .order_by(Experiment.created_at.desc(), Experiment.name)
            )
        )

    def find_owned(self, experiment_id: UUID, owner_id: UUID) -> Experiment | None:
        """Return an experiment only when it belongs to the supplied owner."""
        return self.session.scalar(
            select(Experiment)
            .where(
                Experiment.id == experiment_id,
                Experiment.owner_id == owner_id,
            )
            .options(selectinload(Experiment.runs))
        )

    def add_run(self, run: ExperimentRun) -> ExperimentRun:
        """Add a training run to the caller's current transaction."""
        self.session.add(run)
        self.session.flush()
        return run
