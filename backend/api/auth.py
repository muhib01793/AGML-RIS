"""Account registration, login, and current-user routes."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.core.exceptions import AuthenticationError, ServiceUnavailableError
from backend.core.security import decode_access_token
from backend.database.models import User
from backend.database.session import get_database_session
from backend.schemas.auth import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserProfile,
)
from backend.services.auth import authenticate_account, register_account

router = APIRouter(prefix="/auth", tags=["Authentication"])
bearer_scheme = HTTPBearer(auto_error=False)


def _authentication_secret(settings: Settings) -> str:
    secret = settings.auth_secret_key
    if secret is None or not secret.get_secret_value():
        raise ServiceUnavailableError("Authentication signing is not configured.")
    secret_value = secret.get_secret_value()
    if len(secret_value.encode("utf-8")) < 32:
        raise ServiceUnavailableError(
            "Authentication signing requires a secret of at least 32 bytes."
        )
    return secret_value


def get_current_user(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
    session: Annotated[Session, Depends(get_database_session)],
) -> User:
    """Validate a bearer token and load its currently active user."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("A bearer access token is required.")
    user_id: UUID = decode_access_token(
        credentials.credentials,
        _authentication_secret(request.app.state.settings),
    )
    user = session.get(User, user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("The access token is invalid or expired.")
    return user


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=201,
    summary="Create an account",
)
def register(
    request: Request,
    payload: RegisterRequest,
    session: Annotated[Session, Depends(get_database_session)],
) -> TokenResponse:
    """Create an account and return its first bearer token."""
    result = register_account(
        session,
        request.app.state.settings,
        email=payload.email,
        password=payload.password,
        display_name=payload.display_name,
    )
    return TokenResponse(
        access_token=result.access_token,
        expires_in=result.expires_in,
        user=UserProfile.model_validate(result.user),
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Log in to an account",
)
def login(
    request: Request,
    payload: LoginRequest,
    session: Annotated[Session, Depends(get_database_session)],
) -> TokenResponse:
    """Verify account credentials and return an expiring bearer token."""
    result = authenticate_account(
        session,
        request.app.state.settings,
        email=payload.email,
        password=payload.password,
    )
    return TokenResponse(
        access_token=result.access_token,
        expires_in=result.expires_in,
        user=UserProfile.model_validate(result.user),
    )


@router.get(
    "/me",
    response_model=UserProfile,
    summary="Get the current account",
)
def current_account(
    user: Annotated[User, Depends(get_current_user)],
) -> User:
    """Return the profile for a valid bearer token."""
    return user
