"""Request and response models for account authentication."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class RegisterRequest(BaseModel):
    """Public account registration fields."""

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=12, max_length=128)
    display_name: str = Field(min_length=1, max_length=160)


class LoginRequest(BaseModel):
    """Email and password credentials."""

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=128)


class UserProfile(BaseModel):
    """Safe account fields that can be returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    display_name: str
    is_active: bool


class TokenResponse(BaseModel):
    """Bearer access token and the associated user profile."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int = Field(gt=0)
    user: UserProfile
