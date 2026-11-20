"""Mark members stale for the near-duplicate rescore, before the write that changed them.

``enqueue_pending(session, project, level, member_ids, reason)`` is the entry point every writer
that names its members by wire id calls (curation ingest, re-embed, deletes, dataset import and
combine): the wire ids become member keys here, in one read; a wire id with no record row has no
member to mark and is skipped. ``enqueue_keys`` takes the keys a writer already holds (a verdict,
the item chain). The call goes
before the OpenSearch write it describes: if the write then fails, the extra row costs one
idempotent rescore; if the row were written after, a crash between the two would leave a stale
group nobody knows about.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.curation_roles import IndexRole
from src.config.project_context import current_project
from src.db.repos import items, near_dup as repo, near_dup_pending as pending_repo, photos
from src.db.session import async_session_factory, project_tx
from src.domain import near_dup as rules
from src.services.config_store.bound_project import bound_project_id


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession


class PendingError(ValueError):
    """The level or the reason is not one the pending table holds."""


def _check(level: str, reason: str) -> None:
    if level not in rules.LEVELS:
        msg = f'unknown near-duplicate level {level!r}'
        raise PendingError(msg)
    if reason not in rules.PENDING_REASONS:
        msg = f'unknown pending reason {reason!r}'
        raise PendingError(msg)


async def enqueue_keys(
    session: AsyncSession,
    project: uuid.UUID,
    level: str,
    member_keys: Iterable[int],
    reason: str,
) -> int:
    """Insert (or refresh) one pending row per member key (a photo key at the image level, an item
    key at the item level); returns the number of members.

    ``project`` is the project's row id (``ctx.project_id`` in a job handler); the session's
    row-level security refuses a row for any other project. ``level`` and ``reason`` are checked
    here so a typo is an error at the call site, not a CHECK violation in a later flush.
    """
    _check(level, reason)
    return await pending_repo.enqueue_pending(session, project, level, member_keys, reason)


async def enqueue_pending(
    session: AsyncSession,
    project: uuid.UUID,
    level: str,
    member_ids: Iterable[str],
    reason: str,
) -> int:
    """:func:`enqueue_keys` for members named by wire id (image ids or crop ids)."""
    _check(level, reason)
    ids = set(member_ids)
    if level == 'image':
        keys = await photos.photo_keys_by_image_id(session, project, ids)
    else:
        keys = await items.item_keys_by_crop_id(session, project, ids)
    return await pending_repo.enqueue_pending(session, project, level, keys.values(), reason)


async def enqueue_core_pending(session: AsyncSession, image_ids: Iterable[str], reason: str) -> int:
    """:func:`enqueue_pending` for the core global index: level ``core``, no project; the member
    key is the image's content row (``image_contents.id``).

    ``session`` is inside ``core_tx`` (or ``deployment_tx``): the rows belong to no project, and
    row-level security refuses them to a project scope. The one entry point of core ingest, and
    of the processing-plan executor when it takes core ingest over.
    """
    _check(rules.CORE, reason)
    keys = await repo.core_keys(session, image_ids)
    return await pending_repo.enqueue_pending(session, None, rules.CORE, keys.values(), reason)


async def enqueue_pending_bound(level: str, member_ids: Iterable[str], reason: str) -> int:
    """:func:`enqueue_pending` in its own transaction, for the bound project."""
    ids = list(member_ids)
    if not ids:
        return 0
    project_id = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project_id):
        return await enqueue_pending(session, project_id, level, ids, reason)


def level_of_index(index: str) -> str:
    """The near-duplicate level of one of the bound project's index names (fail closed)."""
    indexes = current_project().record.resources.indexes
    if indexes.get(IndexRole.IMAGES) == index:
        return 'image'
    if indexes.get(IndexRole.ITEMS) == index:
        return 'item'
    msg = f'index {index!r} is not an images or items index of the bound project'
    raise PendingError(msg)
