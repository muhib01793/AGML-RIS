"""SQLite integration checks for the portable SQLAlchemy model schema."""

from uuid import uuid4

import pytest
from fastapi import FastAPI
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from starlette.requests import Request

from backend.core.config import Settings
from backend.core.exceptions import ServiceUnavailableError
from backend.database.base import Base
from backend.database.models import (
    AuditLog,
    DataProfile,
    Dataset,
    DatasetVersion,
    Experiment,
    ExperimentRun,
    Model,
    ModelMetric,
    ModelVersion,
    Permission,
    Prediction,
    Role,
    SystemSetting,
    TrainingJob,
    User,
)
from backend.database.session import create_database_engine, get_database_session


@pytest.fixture
def engine():
    test_engine = create_database_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(test_engine)
    try:
        yield test_engine
    finally:
        Base.metadata.drop_all(test_engine)
        test_engine.dispose()


def test_sqlite_engine_enables_foreign_key_checks() -> None:
    test_engine = create_database_engine("sqlite+pysqlite:///:memory:")
    try:
        with test_engine.connect() as connection:
            enabled = connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one()
        assert enabled == 1
    finally:
        test_engine.dispose()


def test_request_dependency_uses_application_database_settings() -> None:
    app = FastAPI()
    app.state.settings = Settings(database_url="sqlite+pysqlite:///:memory:")
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
            "app": app,
        }
    )

    dependency = get_database_session(request)
    session = next(dependency)
    try:
        assert session.execute(text("SELECT 1")).scalar_one() == 1
    finally:
        dependency.close()


def test_request_dependency_reports_an_unconfigured_database() -> None:
    app = FastAPI()
    app.state.settings = Settings(database_url=None)
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
            "app": app,
        }
    )

    with pytest.raises(ServiceUnavailableError):
        next(get_database_session(request))


def test_normalized_models_persist_relationships_and_json(engine) -> None:
    with Session(engine) as session:
        user = User(
            email="researcher@example.test",
            password_hash="argon2id$test-hash",
            display_name="Researcher",
        )
        permission = Permission(code="dataset:read")
        role = Role(name="researcher", permissions=[permission])
        user.roles.append(role)

        dataset = Dataset(name="sample", owner=user)
        version = DatasetVersion(
            dataset=dataset,
            version_number=1,
            original_filename="sample.csv",
            file_format="csv",
            storage_uri="file:///datasets/sample.csv",
            sha256="a" * 64,
            row_count=12,
            column_count=3,
            profile=DataProfile(profile={"missing_cells": 1}),
        )
        experiment = Experiment(name="baseline", owner=user)
        run = ExperimentRun(
            experiment=experiment,
            dataset_version=version,
            task="classification",
            algorithm="logistic_regression",
            status="succeeded",
            parameters={"random_state": 42},
            metrics={"accuracy": 0.9},
        )
        run.training_job = TrainingJob(status="succeeded")
        model_id = uuid4()
        model = Model(
            id=model_id,
            name="baseline-model",
            task="classification",
        )
        model_version = ModelVersion(
            model=model,
            version_number=1,
            artifact_uri="file:///models/baseline.joblib",
            registered_by=user,
            run=run,
        )
        model_version.metrics.append(ModelMetric(metric_name="f1", value=0.88))
        session.add_all(
            [
                user,
                dataset,
                experiment,
                model,
                Prediction(
                    model_version=model_version,
                    input_data={"value": 1},
                    output_data={"label": "yes"},
                ),
                AuditLog(
                    actor=user,
                    action="model.registered",
                    resource_type="model",
                    resource_id=str(model_id),
                    details={"version": 1},
                ),
                SystemSetting(key="monitoring.enabled", value=True),
            ]
        )
        session.commit()

        saved_user = session.scalar(
            select(User).where(User.email == "researcher@example.test")
        )
        assert saved_user is not None
        assert saved_user.roles[0].permissions[0].code == "dataset:read"
        saved_dataset = session.scalar(select(Dataset))
        assert saved_dataset is not None
        assert saved_dataset.versions[0].profile.profile == {"missing_cells": 1}
        saved_run = session.scalar(select(ExperimentRun))
        assert saved_run is not None and saved_run.metrics == {"accuracy": 0.9}
        saved_model = session.scalar(select(Model))
        assert saved_model is not None
        assert saved_model.versions[0].metrics[0].metric_name == "f1"
        assert session.scalar(select(SystemSetting.value)) is True


def test_dataset_version_constraints_reject_duplicate_version_numbers(engine) -> None:
    with Session(engine) as session:
        dataset = Dataset(name="versioned")
        session.add(dataset)
        session.flush()
        base_fields = {
            "dataset_id": dataset.id,
            "version_number": 1,
            "file_format": "csv",
            "storage_uri": "file:///datasets/1.csv",
            "sha256": "b" * 64,
            "row_count": 3,
            "column_count": 1,
        }
        session.add_all(
            [
                DatasetVersion(original_filename="one.csv", **base_fields),
                DatasetVersion(original_filename="two.csv", **base_fields),
            ]
        )

        with pytest.raises(IntegrityError):
            session.commit()
