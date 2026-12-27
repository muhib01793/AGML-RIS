"""Password hashing and signed access-token helpers using the Python standard library."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from uuid import UUID

from backend.core.exceptions import AuthenticationError, ServiceUnavailableError

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_LENGTH = 64
_TOKEN_SECRET_MIN_BYTES = 32


def _encode_bytes(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _decode_bytes(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def hash_password(password: str) -> str:
    """Return a versioned scrypt password hash with a random per-user salt."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_LENGTH,
    )
    return "$".join(
        (
            "scrypt",
            str(_SCRYPT_N),
            str(_SCRYPT_R),
            str(_SCRYPT_P),
            _encode_bytes(salt),
            _encode_bytes(digest),
        )
    )


def verify_password(password: str, encoded_hash: str) -> bool:
    """Verify a scrypt hash while rejecting unsupported cost parameters."""
    try:
        algorithm, n_value, r_value, p_value, salt_value, digest_value = (
            encoded_hash.split("$")
        )
        if (
            algorithm != "scrypt"
            or int(n_value) != _SCRYPT_N
            or int(r_value) != _SCRYPT_R
            or int(p_value) != _SCRYPT_P
        ):
            return False
        salt = _decode_bytes(salt_value)
        expected = _decode_bytes(digest_value)
        if len(salt) != 16 or len(expected) != _SCRYPT_LENGTH:
            return False
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=_SCRYPT_N,
            r=_SCRYPT_R,
            p=_SCRYPT_P,
            dklen=_SCRYPT_LENGTH,
        )
    except (ValueError, TypeError, UnicodeError):
        return False
    return hmac.compare_digest(actual, expected)


def _token_secret_bytes(secret: str) -> bytes:
    secret_bytes = secret.encode("utf-8")
    if len(secret_bytes) < _TOKEN_SECRET_MIN_BYTES:
        raise ServiceUnavailableError(
            "Authentication signing is not configured with a sufficiently long secret."
        )
    return secret_bytes


def create_access_token(
    subject: UUID,
    secret: str,
    *,
    expires_in_seconds: int = 1800,
    now: int | None = None,
) -> str:
    """Create a compact HMAC-SHA256 bearer token with an explicit expiry."""
    secret_bytes = _token_secret_bytes(secret)
    issued_at = int(time.time()) if now is None else now
    payload = json.dumps(
        {
            "sub": str(subject),
            "iat": issued_at,
            "exp": issued_at + expires_in_seconds,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    encoded_payload = _encode_bytes(payload)
    signed_value = f"v1.{encoded_payload}".encode("ascii")
    signature = hmac.new(secret_bytes, signed_value, hashlib.sha256).digest()
    return f"v1.{encoded_payload}.{_encode_bytes(signature)}"


def decode_access_token(token: str, secret: str, *, now: int | None = None) -> UUID:
    """Validate the token signature and expiry, returning its user identifier."""
    secret_bytes = _token_secret_bytes(secret)
    try:
        version, encoded_payload, encoded_signature = token.split(".")
        if version != "v1":
            raise ValueError("Unsupported token version.")
        signed_value = f"{version}.{encoded_payload}".encode("ascii")
        expected_signature = hmac.new(
            secret_bytes,
            signed_value,
            hashlib.sha256,
        ).digest()
        supplied_signature = _decode_bytes(encoded_signature)
        if not hmac.compare_digest(expected_signature, supplied_signature):
            raise ValueError("Invalid token signature.")
        payload = json.loads(_decode_bytes(encoded_payload))
        expires_at = payload["exp"]
        issued_at = payload["iat"]
        if not isinstance(expires_at, int) or not isinstance(issued_at, int):
            raise TypeError("Invalid token timestamps.")
        current_time = int(time.time()) if now is None else now
        if issued_at > current_time or expires_at <= current_time:
            raise ValueError("Token is not currently valid.")
        return UUID(payload["sub"])
    except (KeyError, TypeError, ValueError, UnicodeError, json.JSONDecodeError) as error:
        raise AuthenticationError("The access token is invalid or expired.") from error
