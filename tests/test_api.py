"""Integration tests for the API application foundation."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.core.exceptions import ApplicationError, ResourceNotFoundError
from backend.database.base import Base
from backend.database.models import Dataset, DatasetVersion
from backend.database.session import create_database_engine, get_database_session
from backend.main import create_app


@pytest.fixture
def client() -> TestClient:
    app: FastAPI = create_app(
        Settings(
            debug=True,
            cors_origins=[],
            max_upload_size_bytes=4096,
        )
    )

    @app.get("/probe/missing")
    def missing_resource() -> None:
        raise ResourceNotFoundError(
            "Dataset does not exist.",
            details={"dataset_id": "dataset-1"},
        )

    @app.get("/probe/failure")
    def application_failure() -> None:
        raise ApplicationError("Internal storage details must stay private.")

    @app.get("/probe/validation")
    def validate_count(count: int) -> dict[str, int]:
        return {"count": count}

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_health_endpoints_report_success(client: TestClient) -> None:
    live = client.get("/api/v1/health/live")
    ready = client.get("/api/v1/health/ready")

    assert live.status_code == 200
    assert live.json() == {"status": "ok"}
    assert ready.status_code == 200
    assert ready.json() == {"status": "ok"}


def test_application_errors_use_the_shared_response_shape(
    client: TestClient,
) -> None:
    response = client.get("/probe/missing")

    assert response.status_code == 404
    assert response.json() == {
        "error": {
            "code": "resource_not_found",
            "message": "Dataset does not exist.",
            "details": {"dataset_id": "dataset-1"},
        }
    }


def test_internal_errors_do_not_expose_exception_messages(
    client: TestClient,
) -> None:
    response = client.get("/probe/failure")

    assert response.status_code == 500
    assert "Internal storage details" not in response.text
    assert response.json()["error"]["code"] == "application_error"


def test_validation_errors_do_not_echo_submitted_values(
    client: TestClient,
) -> None:
    response = client.get("/probe/validation?count=private-input")

    assert response.status_code == 422
    assert "private-input" not in response.text
    assert response.json()["error"]["code"] == "validation_error"


def test_dataset_profile_endpoint_analyzes_uploaded_csv(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/v1/datasets/profile",
        files={"file": ("sample.csv", b"value,label\n1,a\n2,b\n", "text/csv")},
    )

    assert response.status_code == 200
    assert response.json()["row_count"] == 2
    assert response.json()["column_count"] == 2


def test_dataset_profile_endpoint_rejects_oversized_upload(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/v1/datasets/profile",
        files={"file": ("large.csv", b"x" * 4097, "text/csv")},
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_training_endpoints_list_algorithms_and_return_measured_metrics(
    client: TestClient,
) -> None:
    catalog = client.get("/api/v1/training/algorithms")
    assert catalog.status_code == 200
    assert "logistic_regression" in catalog.json()["classification"]

    csv_data = (
        b"value,target\n"
        b"-6,negative\n-5,negative\n-4,negative\n-3,negative\n-2,negative\n-1,negative\n"
        b"1,positive\n2,positive\n3,positive\n4,positive\n5,positive\n6,positive\n"
    )
    response = client.post(
        "/api/v1/training/run",
        data={
            "task": "classification",
            "algorithm": "logistic_regression",
            "target_column": "target",
            "test_size": "0.25",
            "random_state": "2",
            "top_k_features": "1",
        },
        files={"file": ("labels.csv", csv_data, "text/csv")},
    )

    assert response.status_code == 200
    report = response.json()
    assert report["train_rows"] == 9
    assert report["test_rows"] == 3
    assert report["metrics"]["accuracy"] == 1.0
    assert report["feature_selection"][0]["name"] == "numeric__value"


def test_persistent_dataset_endpoint_requires_database_configuration(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/v1/datasets",
        files={"file": ("sample.csv", b"value\n1\n", "text/csv")},
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"


def test_persistent_dataset_endpoint_stores_versions_and_profiles(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "datasets.sqlite"
    database_url = f"sqlite+pysqlite:///{database_path.as_posix()}"
    engine = create_database_engine(database_url)
    Base.metadata.create_all(engine)
    app = create_app(
        Settings(
            database_url=database_url,
            auth_secret_key="dataset-test-secret-with-at-least-32-bytes",
            dataset_storage_dir=tmp_path / "artifacts",
            max_upload_size_bytes=4096,
            cors_origins=[],
        )
    )

    def override_database_session():
        with Session(engine, expire_on_commit=False) as session:
            yield session

    app.dependency_overrides[get_database_session] = override_database_session
    first_data = b"value,label\n1,a\n2,b\n"
    second_data = b"value,label\n3,c\n4,d\n"
    try:
        with TestClient(app) as persistent_client:
            unauthenticated = persistent_client.post(
                "/api/v1/datasets",
                files={"file": ("sample.csv", b"value\n1\n", "text/csv")},
            )
            assert unauthenticated.status_code == 401
            account = persistent_client.post(
                "/api/v1/auth/register",
                json={
                    "email": "dataset-owner@example.test",
                    "password": "a sufficiently long password",
                    "display_name": "Dataset owner",
                },
            )
            assert account.status_code == 201
            headers = {"Authorization": f"Bearer {account.json()['access_token']}"}
            first = persistent_client.post(
                "/api/v1/datasets",
                headers=headers,
                data={"dataset_name": "customers"},
                files={"file": ("customers.csv", first_data, "text/csv")},
            )
            second = persistent_client.post(
                "/api/v1/datasets",
                headers=headers,
                data={"dataset_name": "customers"},
                files={"file": ("customers-v2.csv", second_data, "text/csv")},
            )

        assert first.status_code == 201
        assert first.json()["version_number"] == 1
        assert first.json()["profile"]["row_count"] == 2
        assert second.status_code == 201
        assert second.json()["version_number"] == 2
        assert first.json()["dataset_id"] == second.json()["dataset_id"]
        stored_files = sorted((tmp_path / "artifacts").rglob("*.csv"))
        assert len(stored_files) == 2
        assert {path.read_bytes() for path in stored_files} == {
            first_data,
            second_data,
        }
        with Session(engine) as session:
            saved_dataset = session.scalar(
                select(Dataset).where(Dataset.name == "customers")
            )
            assert saved_dataset is not None
            assert str(saved_dataset.owner_id) == account.json()["user"]["id"]
            versions = list(
                session.scalars(
                    select(DatasetVersion).where(
                        DatasetVersion.dataset_id == saved_dataset.id
                    )
                )
            )
            assert len(versions) == 2
            assert all(version.profile is not None for version in versions)
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()
