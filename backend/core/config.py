
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: D:\AGML-RIS
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """
    Central application configuration.

    Values are loaded from environment variables or the
    project's .env file.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application information
    app_name: str = "AGML-RIS"
    app_version: str = "0.1.0"
    app_description: str = (
        "Autonomous General-Purpose Machine Learning "
        "Research and Intelligence System"
    )

    # Runtime environment
    environment: str = "development"
    debug: bool = True

    # API configuration
    api_v1_prefix: str = "/api/v1"

    # Logging
    log_level: str = "INFO"

    # Dataset uploads
    max_upload_size_bytes: int = Field(default=20_000_000, gt=0)
    dataset_storage_dir: Path = PROJECT_ROOT / "datasets" / "raw"
    model_storage_dir: Path = PROJECT_ROOT / "artifacts" / "models"

    # Optional PostgreSQL or SQLite connection URL
    database_url: str | None = None

    # Authentication signing and session lifetime
    auth_secret_key: SecretStr | None = None
    access_token_ttl_seconds: int = Field(default=1800, gt=0, le=86_400)

    # Frontend access
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )


@lru_cache
def get_settings() -> Settings:
    """
    Return a cached application settings instance.
    """
    return Settings()


settings = get_settings()
