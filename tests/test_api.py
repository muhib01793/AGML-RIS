"""Integration tests for the API application foundation."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.core.exceptions import ApplicationError, ResourceNotFoundError
from backend.main import create_app


@pytest.fixture
def client() -> TestClient:
    app: FastAPI = create_app(
        Settings(
            debug=True,
            cors_origins=[],
            max_upload_size_bytes=64,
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
        files={"file": ("large.csv", b"x" * 65, "text/csv")},
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
