"""Database access helpers for user accounts."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.models import User


class UserRepository:
    """Queries users by normalized email address."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def find_by_email(self, email: str) -> User | None:
        """Return the account registered for an exact normalized email."""
        return self.session.scalar(select(User).where(User.email == email))
