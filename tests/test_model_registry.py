"""Integration coverage for model registration and prediction artifacts."""

from collections.abc import Generator
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.database.base import Base
from backend.database.models import Model, Prediction
from backend.database.session import create_database_engine, get_database_session
from backend.main import create_app

_SECRET = "model-registry-test-signing-secret-at-least-32-bytes"
_CSV = (
    b"value,target\n"
    b"-6,no\n-5,no\n-4,no\n-3,no\n-2,no\n-1,no\n"
    b"1,yes\n2,yes\n3,yes\n4,yes\n5,yes\n6,yes\n"
)


def _register(client: TestClient, email: str) -> str:
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "a sufficiently long password",
            "display_name": email.split("@", maxsplit=1)[0],
        },
    )
    assert response.status_code == 201
    return response.json()["access_token"]


def test_authenticated_model_registration_and_prediction(tmp_path: Path) -> None:
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'models.sqlite').as_posix()}"
    storage_root = tmp_path / "model-artifacts"
    engine = create_database_engine(database_url)
    Base.metadata.create_all(engine)
    app: FastAPI = create_app(
        Settings(
            database_url=database_url,
            auth_secret_key=_SECRET,
            model_storage_dir=storage_root,
            max_upload_size_bytes=4096,
            cors_origins=[],
        )
    )

    def override_database_session() -> Generator[Session, None, None]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    app.dependency_overrides[get_database_session] = override_database_session
    try:
        with TestClient(app) as client:
            token = _register(client, "owner@example.test")
            headers = {"Authorization": f"Bearer {token}"}
            trained = client.post(
                "/api/v1/models/train",
                headers=headers,
                data={
                    "model_name": "sentiment-baseline",
                    "task": "classification",
                    "algorithm": "logistic_regression",
                    "target_column": "target",
                    "top_k_features": "1",
                },
                files={"file": ("labels.csv", _CSV, "text/csv")},
            )
            assert trained.status_code == 201, trained.text
            registered = trained.json()
            assert registered["version_number"] == 1
            assert registered["run_id"]
            assert registered["experiment_id"]
            assert registered["training"]["metrics"]["accuracy"] == 1.0
            assert len(registered["artifact_sha256"]) == 64
            model_id = registered["model"]["id"]

            retrained = client.post(
                "/api/v1/models/train",
                headers=headers,
                data={
                    "model_name": "sentiment-baseline",
                    "task": "classification",
                    "algorithm": "logistic_regression",
                    "target_column": "target",
                    "top_k_features": "1",
                },
                files={"file": ("labels.csv", _CSV, "text/csv")},
            )
            assert retrained.status_code == 201, retrained.text
            assert retrained.json()["version_number"] == 2

            listed = client.get("/api/v1/models", headers=headers)
            assert listed.status_code == 200
            assert listed.json()[0]["name"] == "sentiment-baseline"
            assert listed.json()[0]["versions"][0]["metrics"]["accuracy"] == 1.0
            assert len(listed.json()[0]["versions"][0]["artifact_sha256"]) == 64
            assert len(listed.json()[0]["versions"]) == 2

            experiments = client.get("/api/v1/experiments", headers=headers)
            assert experiments.status_code == 200
            assert len(experiments.json()) == 1
            runs = experiments.json()[0]["runs"]
            assert len(runs) == 2
            assert runs[0]["status"] == "succeeded"
            assert runs[0]["metrics"]["accuracy"] == 1.0
            assert runs[0]["parameters"]["top_k_features"] == 1

            predicted = client.post(
                f"/api/v1/models/{model_id}/versions/1/predict",
                headers=headers,
                json={
                    "rows": [{"value": -4.0}, {"value": 4.0}],
                    "log_predictions": True,
                },
            )
            assert predicted.status_code == 200, predicted.text
            assert predicted.json()["predictions"] == ["no", "yes"]
            assert predicted.json()["prediction_id"]

            wrong_features = client.post(
                f"/api/v1/models/{model_id}/versions/1/predict",
                headers=headers,
                json={"rows": [{"wrong": 2}]},
            )
            assert wrong_features.status_code == 400

            artifact_path = next(storage_root.rglob("*.joblib"))
            artifact_path.write_bytes(artifact_path.read_bytes() + b"modified")
            tampered_artifact = client.post(
                f"/api/v1/models/{model_id}/versions/1/predict",
                headers=headers,
                json={"rows": [{"value": 4.0}]},
            )
            assert tampered_artifact.status_code == 503

            other_token = _register(client, "other@example.test")
            other_headers = {"Authorization": f"Bearer {other_token}"}
            forbidden_model = client.post(
                f"/api/v1/models/{model_id}/versions/1/predict",
                headers=other_headers,
                json={"rows": [{"value": 4.0}]},
            )
            assert forbidden_model.status_code == 404

        stored_artifacts = list(storage_root.rglob("*.joblib"))
        assert len(stored_artifacts) == 2
        with Session(engine) as session:
            model = session.scalar(select(Model).where(Model.name == "sentiment-baseline"))
            assert model is not None
            assert model.owner_id is not None
            assert session.scalar(select(func.count(Prediction.id))) == 1
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()
