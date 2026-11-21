"""Reads of the stored ``assist_answers`` rows, for the writer that merges into them.

The session is inside ``project_tx``; nothing is written here (the upsert is
``src.db.repos.results.upsert_results``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from src.db.models.scores import AssistAnswer
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class StoredAnswer:
    """The columns of a stored row a box write keeps or merges (the run and the box entries) and the
    class the answer named."""

    analyser_id: int
    run_id: uuid.UUID
    run_created_at: dt.datetime
    box_attributes: list[dict[str, Any]]
    class_name: str | None = None


async def stored_answers(
    session: AsyncSession, item_keys: Iterable[int]
) -> dict[int, StoredAnswer]:
    """The stored rows of the items, one statement through the primary key
    (``assist_answers_pkey``); an item with no answer is absent."""
    wanted = sorted(set(item_keys))
    if not wanted:
        return {}
    rows = await session.execute(
        select(
            AssistAnswer.item_key,
            AssistAnswer.analyser_id,
            AssistAnswer.run_id,
            AssistAnswer.run_created_at,
            AssistAnswer.box_attributes,
            AssistAnswer.class_name,
        ).where(any_of(AssistAnswer.item_key, wanted))
    )
    return {
        r.item_key: StoredAnswer(
            r.analyser_id, r.run_id, r.run_created_at, list(r.box_attributes or []), r.class_name
        )
        for r in rows
    }
