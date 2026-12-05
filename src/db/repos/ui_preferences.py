"""One person's interface preferences, kept as one JSON object on their ``users`` row
(``users.ui_preferences``, ``src/domain/ui_preferences.py`` says what it may hold).

Both statements read or write the row by the primary key of ``users``; the row's own-row policy shows a
person their own and nobody else's, so a transaction acting as the person is all the statement needs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import select, update

from src.db.models.accounts import User


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def read(session: AsyncSession, user_key: int, *, for_update: bool = False) -> Any:
    """The stored document of ``user_key`` (``{}`` for a person who never chose), by the primary key;
    ``for_update`` locks the row so two devices changing different keys both land."""
    statement = select(User.ui_preferences).where(User.user_key == user_key)
    if for_update:
        statement = statement.with_for_update()
    return (await session.execute(statement)).scalar_one_or_none()


async def write(session: AsyncSession, user_key: int, document: dict[str, Any]) -> None:
    """Replace the stored document of ``user_key``."""
    await session.execute(
        update(User).where(User.user_key == user_key).values(ui_preferences=document)
    )
