"""One named stand-in per type the db tests fake: a recording session, a job context, a client.

A repository or service function asks for the real type; a test that hands it a fake says which type the fake
stands in for (the fake carries only what the function under test reads), in one place for each type.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.backup_targets import TargetRow
    from src.db.repos.item_records import ItemRecord
    from src.services.curation.assist_loop.partition import RootReader
    from src.services.library.calendar.google_api import GoogleApi
    from src.tasks.runtime.context import JobContext


def as_async_session(fake: object) -> AsyncSession:
    """A recording session (``execute`` and what the function calls) where the function asks for the session."""
    return cast('AsyncSession', fake)


def as_job_context(fake: object) -> JobContext:
    return cast('JobContext', fake)


def as_root_reader(fake: object) -> RootReader:
    return cast('RootReader', fake)


def as_google_api(fake: object) -> GoogleApi:
    return cast('GoogleApi', fake)


def as_target_row(fake: object) -> TargetRow:
    return cast('TargetRow', fake)


def as_item_records(fakes: Sequence[object]) -> list[ItemRecord]:
    return cast('list[ItemRecord]', list(fakes))
