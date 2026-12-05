"""The clean-up of the memories catalogue: the last step of a build that ran every slice it was asked for.

A memory goes only when every reason to keep it is absent (``library_memory_writes._MAY_CLEAN``):
the machine suggested it, nobody ever made a claim on it, it has no render, it was not surfaced in the last
``lifecycle.stale_days``, no candidate of tonight's build has its subject, and it was last built more than
``stale_days`` ago or it was retired as the twin of a memory that stays (the build's ``retired`` set: a rebuild after the
events were cut anew made the same memory under a new subject; it goes shown or not, the build having kept
the shown one). A saved, edited or rendered memory is never deleted, nor a recently shown one unless its twin stays.

Each batch of :data:`CLEAN_BATCH` is one transaction of two statements
(``library_memory_writes.lock_cleanable``, then ``library_memory_writes.delete_cleanable``). The first
locks the entities ``FOR UPDATE SKIP LOCKED``: a person's write in flight holds its entity
(``lock_entities``, ``FOR NO KEY UPDATE``), so it is skipped tonight, and a later write waits and then
finds the memory gone (404). The second decides again, with a snapshot taken after the locks are held
(PostgreSQL 18, 13.2.1 Read Committed: each command sees what was committed before it began; a row that
was only locked meanwhile is not rechecked), so a claim committed between the build's reads and the delete
keeps its memory. A batch the database still refuses (the claims log refuses a delete) is logged and
skipped; the next batch goes on.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy.exc import IntegrityError

from src.db.repos import library_memory_writes as writes
from src.db.session import async_session_factory, project_tx
from src.domain.memory_catalogue import NOT_MADE_ANY_MORE
from src.services.library import settings as library_settings
from src.services.library.memories.builder import load_profile


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

_LOG = logging.getLogger(__name__)
CLEAN_BATCH: Final = 200


@dataclass(frozen=True)
class Removed:
    """A memory the clean-up deleted, as the job's result names it: the id it was served under, its kind and why."""

    memory_id: uuid.UUID
    kind: str
    reason: str


@dataclass(frozen=True)
class Cleaned:
    """What a clean-up did: the count deleted per kind and each memory deleted with its reason."""

    counts: dict[str, int]
    removed: list[Removed]


async def _terms(
    project: uuid.UUID,
    kinds: Sequence[str],
    present: Iterable[str],
    retired: Iterable[int],
    now: dt.datetime,
) -> writes.CleanTerms:
    async with async_session_factory()() as session, project_tx(session, project):
        stale = (await load_profile(session, project)).lifecycle.stale_days
        today = library_settings.day_of(await library_settings.read_values(session, project), now)
    return writes.CleanTerms(
        kinds=tuple(sorted(set(kinds))),
        present=tuple(sorted(set(present))),
        built_before=now - dt.timedelta(days=stale),
        surfaced_after=today - dt.timedelta(days=stale),
        superseded=tuple(sorted(set(retired))),
    )


async def clean_memories(
    project: uuid.UUID,
    kinds: Sequence[str],
    present: Iterable[str],
    *,
    retired: Mapping[int, str] | None = None,
    now: dt.datetime,
) -> Cleaned:
    """Delete the memories of ``kinds`` that :data:`~src.db.repos.library_memory_writes.DELETE_CLEANABLE_SQL` lets go;
    ``present`` is the subjects of tonight's candidates of those kinds and ``retired`` the entity keys
    the build retired (a twin of a kept memory, or made under older rules that no longer make it), with the
    reason: they go whatever their age and whether they were shown. A memory the age rule took (no candidate
    has its subject any more) has the reason :data:`~src.domain.memory_catalogue.NOT_MADE_ANY_MORE`."""
    if not kinds:
        return Cleaned({}, [])
    why = retired or {}
    terms = await _terms(project, kinds, present, why, now)
    cleaned: Counter[str] = Counter()
    removed: list[Removed] = []
    after = 0
    while True:
        try:
            async with async_session_factory()() as session, project_tx(session, project):
                locked = await writes.lock_cleanable(session, project, terms, after, CLEAN_BATCH)
                gone = await writes.delete_cleanable(session, project, terms, locked)
        except IntegrityError:
            _LOG.warning(
                'memories clean-up: a batch after entity %d was refused and is kept',
                after,
                exc_info=True,
            )
            locked = await _batch_keys(project, terms, after)
            gone = []
        cleaned.update(g.kind for g in gone)
        removed.extend(
            Removed(g.memory_id, g.kind, why.get(g.entity_key, NOT_MADE_ANY_MORE)) for g in gone
        )
        if len(locked) < CLEAN_BATCH:
            return Cleaned(dict(cleaned), removed)
        after = locked[-1]


async def _batch_keys(project: uuid.UUID, terms: writes.CleanTerms, after: int) -> list[int]:
    """The keys a refused batch held, read again so the walk goes past them."""
    async with async_session_factory()() as session, project_tx(session, project):
        return await writes.lock_cleanable(session, project, terms, after, CLEAN_BATCH)
