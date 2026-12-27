"""Application errors with stable HTTP and API error metadata."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class ApplicationError(Exception):
    """Base class for expected errors that can be returned by the API."""

    code = "application_error"
    status_code = 500

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})


class InvalidRequestError(ApplicationError):
    """Raised when a validly parsed request cannot be processed."""

    code = "invalid_request"
    status_code = 400


class AuthenticationError(ApplicationError):
    """Raised when a request has no valid authentication credentials."""

    code = "authentication_required"
    status_code = 401


class PermissionDeniedError(ApplicationError):
    """Raised when an authenticated principal lacks a required permission."""

    code = "permission_denied"
    status_code = 403


class ResourceNotFoundError(ApplicationError):
    """Raised when a requested resource does not exist."""

    code = "resource_not_found"
    status_code = 404


class ResourceConflictError(ApplicationError):
    """Raised when a request conflicts with the current resource state."""

    code = "resource_conflict"
    status_code = 409


class ServiceUnavailableError(ApplicationError):
    """Raised when a required service is temporarily unavailable."""

    code = "service_unavailable"
    status_code = 503


class PayloadTooLargeError(ApplicationError):
    """Raised when an uploaded request body exceeds its configured limit."""

    code = "payload_too_large"
    status_code = 413
