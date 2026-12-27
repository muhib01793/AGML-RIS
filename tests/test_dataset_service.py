"""Tests for durable dataset artifact and version ingestion."""

from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.core.exceptions import InvalidRequestError
from backend.database.base import Base
from backend.database.models import DataProfile, Dataset, DatasetVersion
from backend.database.session import create_database_engine
from backend.services.datasets import ingest_dataset


@pytest.fixture
def database_session():
    engine = create_database_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine, expire_on_commit=False) as session:
        yield session
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_ingestion_persists_artifact_profile_and_monotonic_versions(
    database_session: Session,
    tmp_path: Path,
) -> None:
    settings = Settings(dataset_storage_dir=tmp_path)
    first_content = b"value,label\n1,a\n2,b\n"
    second_content = b"value,label\n3,c\n4,d\n"

    first = ingest_dataset(
        database_session,
        settings,
        content=first_content,
        filename="people.csv",
        dataset_name="  people  ",
    )
    second = ingest_dataset(
        database_session,
        settings,
        content=second_content,
        filename="people-v2.csv",
        dataset_name="people",
    )

    assert first.dataset_id == second.dataset_id
    assert first.dataset_name == "people"
    assert first.version_number == 1
    assert second.version_number == 2
    assert first.sha256 != second.sha256

    stored_files = sorted(tmp_path.rglob("*.csv"))
    assert len(stored_files) == 2
    assert {path.read_bytes() for path in stored_files} == {
        first_content,
        second_content,
    }
    assert all(path.parent.name == str(first.dataset_id) for path in stored_files)

    versions = list(
        database_session.scalars(
            select(DatasetVersion)
            .where(DatasetVersion.dataset_id == first.dataset_id)
            .order_by(DatasetVersion.version_number)
        )
    )
    assert [version.version_number for version in versions] == [1, 2]
    assert all(version.profile is not None for version in versions)
    assert all(
        isinstance(profile.profile, dict)
        for profile in database_session.scalars(select(DataProfile))
    )


def test_invalid_ingestion_writes_no_artifact_or_database_record(
    database_session: Session,
    tmp_path: Path,
) -> None:
    with pytest.raises(InvalidRequestError):
        ingest_dataset(
            database_session,
            Settings(dataset_storage_dir=tmp_path),
            content=b"not valid json",
            filename="broken.json",
        )

    assert not list(tmp_path.rglob("*"))
    assert database_session.scalar(select(Dataset)) is None
