"""Account registration and bearer-token authentication services."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.core.exceptions import (
    AuthenticationError,
    InvalidRequestError,
    ResourceConflictError,
    ServiceUnavailableError,
)
from backend.core.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from backend.database.models import User
from backend.repositories.users import UserRepository

_EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_DUMMY_PASSWORD_HASH = hash_password(secrets.token_urlsafe(32))


@dataclass(frozen=True)
class AuthenticatedAccount:
    """User profile and an issued bearer token."""

    user: User
    access_token: str
    expires_in: int


def normalize_email(email: str) -> str:
    """Normalize and minimally validate account email addresses."""
    normalized = email.strip().casefold()
    if len(normalized) > 320 or not _EMAIL_PATTERN.fullmatch(normalized):
        raise InvalidRequestError("A valid email address is required.")
    return normalized


def _signing_secret(settings: Settings) -> str:
    secret = settings.auth_secret_key
    if secret is None or not secret.get_secret_value():
        raise ServiceUnavailableError("Authentication signing is not configured.")
    secret_value = secret.get_secret_value()
    if len(secret_value.encode("utf-8")) < 32:
        raise ServiceUnavailableError(
            "Authentication signing requires a secret of at least 32 bytes."
        )
    return secret_value


def _authenticated_account(user: User, settings: Settings) -> AuthenticatedAccount:
    ttl = settings.access_token_ttl_seconds
    token = create_access_token(
        user.id,
        _signing_secret(settings),
        expires_in_seconds=ttl,
    )
    return AuthenticatedAccount(user=user, access_token=token, expires_in=ttl)


def register_account(
    session: Session,
    settings: Settings,
    *,
    email: str,
    password: str,
    display_name: str,
) -> AuthenticatedAccount:
    """Create a user with a one-way password hash and issue an access token."""
    _signing_secret(settings)
    normalized_email = normalize_email(email)
    repository = UserRepository(session)
    if repository.find_by_email(normalized_email) is not None:
        raise ResourceConflictError("An account with this email already exists.")

    user = User(
        email=normalized_email,
        password_hash=hash_password(password),
        display_name=display_name.strip(),
    )
    session.add(user)
    try:
        session.commit()
        session.refresh(user)
    except IntegrityError as error:
        session.rollback()
        raise ResourceConflictError(
            "An account with this email already exists."
        ) from error
    return _authenticated_account(user, settings)


def authenticate_account(
    session: Session,
    settings: Settings,
    *,
    email: str,
    password: str,
) -> AuthenticatedAccount:
    """Verify credentials and issue an access token for an active account."""
    _signing_secret(settings)
    normalized_email = normalize_email(email)
    user = UserRepository(session).find_by_email(normalized_email)
    encoded_hash = user.password_hash if user is not None else _DUMMY_PASSWORD_HASH
    password_matches = verify_password(password, encoded_hash)
    if user is None or not password_matches or not user.is_active:
        raise AuthenticationError("Email or password is incorrect.")
    return _authenticated_account(user, settings)
