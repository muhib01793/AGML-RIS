"""Authentication security helpers and API integration tests."""

from collections.abc import Generator
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.core.exceptions import AuthenticationError
from backend.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.database.base import Base
from backend.database.session import create_database_engine, get_database_session
from backend.main import create_app

_SECRET = "test-only-signing-secret-with-more-than-32-bytes"


def test_password_hashing_uses_a_unique_salt_and_verifies_credentials() -> None:
    first_hash = hash_password("a long test password")
    second_hash = hash_password("a long test password")

    assert first_hash != second_hash
    assert verify_password("a long test password", first_hash)
    assert not verify_password("another password", first_hash)
    assert not verify_password("a long test password", "unsupported$hash")


def test_access_tokens_validate_signatures_and_expiration() -> None:
    user_id = uuid4()
    token = create_access_token(user_id, _SECRET, expires_in_seconds=60, now=100)

    assert decode_access_token(token, _SECRET, now=120) == user_id
    with pytest.raises(AuthenticationError):
        decode_access_token(token, _SECRET, now=160)
    with pytest.raises(AuthenticationError):
        decode_access_token(f"{token}x", _SECRET, now=120)


def test_auth_api_registers_logs_in_and_protects_current_user_route(
    tmp_path: Path,
) -> None:
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'auth.sqlite').as_posix()}"
    engine = create_database_engine(database_url)
    Base.metadata.create_all(engine)
    app: FastAPI = create_app(
        Settings(
            database_url=database_url,
            auth_secret_key=_SECRET,
            access_token_ttl_seconds=600,
            cors_origins=[],
        )
    )

    def override_database_session() -> Generator[Session, None, None]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    app.dependency_overrides[get_database_session] = override_database_session
    try:
        with TestClient(app) as client:
            missing_token = client.get("/api/v1/auth/me")
            assert missing_token.status_code == 401

            registration = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "Researcher@Example.test",
                    "password": "a strong password 123",
                    "display_name": "Researcher",
                },
            )
            assert registration.status_code == 201
            registered = registration.json()
            assert registered["user"]["email"] == "researcher@example.test"
            assert registered["expires_in"] == 600
            assert "password_hash" not in registration.text

            headers = {"Authorization": f"Bearer {registered['access_token']}"}
            profile = client.get("/api/v1/auth/me", headers=headers)
            assert profile.status_code == 200
            assert profile.json()["display_name"] == "Researcher"

            login = client.post(
                "/api/v1/auth/login",
                json={
                    "email": "researcher@example.test",
                    "password": "a strong password 123",
                },
            )
            assert login.status_code == 200
            assert login.json()["user"]["id"] == registered["user"]["id"]

            wrong_password = client.post(
                "/api/v1/auth/login",
                json={
                    "email": "researcher@example.test",
                    "password": "incorrect password",
                },
            )
            assert wrong_password.status_code == 401
            duplicate = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "RESEARCHER@example.test",
                    "password": "a different strong password",
                    "display_name": "Duplicate",
                },
            )
            assert duplicate.status_code == 409
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_auth_api_requires_a_signing_secret(tmp_path: Path) -> None:
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'no-secret.sqlite').as_posix()}"
    engine = create_database_engine(database_url)
    Base.metadata.create_all(engine)
    app = create_app(Settings(database_url=database_url, cors_origins=[]))

    def override_database_session() -> Generator[Session, None, None]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    app.dependency_overrides[get_database_session] = override_database_session
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "user@example.test",
                    "password": "a strong password 123",
                    "display_name": "User",
                },
            )
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "service_unavailable"
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()
