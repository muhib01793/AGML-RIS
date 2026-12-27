"""SQLAlchemy engine and request-scoped session management."""

from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache

from fastapi import Request
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from backend.core.exceptions import ServiceUnavailableError


def create_database_engine(database_url: str, *, echo: bool = False) -> Engine:
    """Create an engine for PostgreSQL or SQLite without opening a connection."""
    if not database_url.strip():
        raise ValueError("A non-empty database URL is required.")

    is_sqlite = database_url.startswith("sqlite")
    engine = create_engine(
        database_url,
        echo=echo,
        pool_pre_ping=True,
        connect_args={"check_same_thread": False} if is_sqlite else {},
    )

    if is_sqlite:

        @event.listens_for(engine, "connect")
        def enable_sqlite_foreign_keys(connection, _record) -> None:
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


@lru_cache(maxsize=8)
def get_session_factory(database_url: str) -> sessionmaker[Session]:
    """Return a cached factory for request-scoped SQLAlchemy sessions."""
    engine = create_database_engine(database_url)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_database_session(request: Request) -> Generator[Session, None, None]:
    """FastAPI dependency yielding one session and always closing it."""
    database_url = request.app.state.settings.database_url
    if not database_url:
        raise ServiceUnavailableError("Database access is not configured.")

    with get_session_factory(database_url)() as session:
        yield session
