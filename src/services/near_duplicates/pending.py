"""Mark members stale for the near-duplicate rescore, before the write that changed them.

``enqueue_pending(session, project, level, member_ids, reason)`` is the entry point every writer
that names its members by wire id calls (curation ingest, re-embed, deletes, dataset import and
combine): the wire ids become member keys here, in one read; a wire id with no record row has no
member to mark and is skipped. ``enqueue_keys`` takes the keys a writer already holds (a verdict,
the item chain). A project whose processing choice has ``near_duplicates`` off marks nothing, and one with
``embed_crops`` off marks no new item and no item whose photo's group moved, in either function and so
for every caller. The call goes
before the write it describes: if the write then fails, the extra row costs one idempotent
rescore; if the row were written after, a crash between the two would leave a stale group nobody
knows about.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import items, near_dup_pending as pending_repo, photos, settings as settings_repo
from src.db.session import async_session_factory, project_tx
from src.domain import near_dup as rules
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.processing_store import row_runs


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession


NEEDS_CROP_VECTOR = frozenset({'added', 'group_changed'})


class PendingError(ValueError):
    """The level or the reason is not one the pending table holds."""


def _check(level: str, reason: str) -> None:
    if level not in rules.LEVELS:
        msg = f'unknown near-duplicate level {level!r}'
        raise PendingError(msg)
    if reason not in rules.PENDING_REASONS:
        msg = f'unknown pending reason {reason!r}'
        raise PendingError(msg)


async def _marks(session: AsyncSession, project: uuid.UUID, level: str, reason: str) -> bool:
    """Whether a writer marks members of ``level`` at all: only a mark the level's run can close.

    The ``image`` level reads frame vectors, so it follows ``near_duplicates``. The ``item`` level
    groups inside the image level's leak groups, so no image run, no item run: it follows the stage
    too. A *new* item (``added``) has a crop vector only while ``embed_crops`` runs; without it the
    mark would wait for a vector that never comes. The same holds for an item marked because its
    photo's group moved (``group_changed``, every item of the regrouped photos, chain.py): the item
    of a photo stored while crop vectors were off has none. Other reasons name an item that has a
    vector or was removed, so they stay. Items stored with a vector before ``embed_crops`` went off
    keep their groups until the next full build, which the stage's backfill step offers. This is the
    one gate: every caller goes through the two functions below."""
    settings = await settings_repo.get_settings(session, project)
    if not row_runs(settings, 'near_duplicates'):
        return False
    needs_crop_vector = level == 'item' and reason in NEEDS_CROP_VECTOR
    return not needs_crop_vector or row_runs(settings, 'embed_crops')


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
    if not await _marks(session, project, level, reason):
        return 0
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
    if not await _marks(session, project, level, reason):
        return 0
    ids = set(member_ids)
    if level == 'image':
        keys = await photos.photo_keys_by_image_id(session, project, ids)
    else:
        keys = await items.item_keys_by_crop_id(session, project, ids)
    return await pending_repo.enqueue_pending(session, project, level, keys.values(), reason)


async def enqueue_pending_bound(level: str, member_ids: Iterable[str], reason: str) -> int:
    """:func:`enqueue_pending` in its own transaction, for the bound project."""
    ids = list(member_ids)
    if not ids:
        return 0
    project_id = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project_id):
        return await enqueue_pending(session, project_id, level, ids, reason)
