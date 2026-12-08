"""Chain the item level after an image-level run (research plan 5.2 and 7.1).

The item level groups only inside the image level's `leak` groups, so a new image run can change
which items may group at all. When one finishes:

* a full image build or a regroup (`touched` is None) starts a full item build, because any leak
  group may have moved;
* an incremental image run marks the items of the photos it regrouped pending (`group_changed`)
  and starts the item rescore, or a full item build when the item level was never built.

The start is refused with 409 `job_busy` while an item job is active; the pending rows then wait
for the next rescore, so nothing is lost. The idempotency key is the image run id, so a redelivered
image job starts one item job.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError
from src.db.repos import items, near_dup as repo
from src.db.session import async_session_factory
from src.services.jobs.service import start_job
from src.services.near_duplicates import pending


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection

    from src.services.near_duplicates.runs import Env

REQUESTER = 'near-dup-chain'
IMAGE_CHUNK = 1000


async def mark_items_of(env: Env, photo_keys: Collection[int]) -> int:
    """Mark every item standing on one of ``photo_keys`` pending at the item level, a chunk of
    photos per transaction."""
    assert env.project_id is not None  # the item level exists only inside a project
    wanted = sorted(photo_keys)
    marked = 0
    for start in range(0, len(wanted), IMAGE_CHUNK):
        async with env.scope() as session:
            item_keys = await items.item_keys_of_photos(
                session, wanted[start : start + IMAGE_CHUNK]
            )
            marked += await pending.enqueue_keys(
                session, env.project_id, 'item', item_keys, 'group_changed'
            )
    return marked


async def after_image_run(
    env: Env, run_id: uuid.UUID, *, touched: Collection[int] | None
) -> uuid.UUID | None:
    """Start the item level that follows an image-level run; the job id, or None when an item
    job is already active (its pending rows are picked up by the next rescore)."""
    if env.plan.level != 'image':
        return None
    kind = 'near_dup_score'
    if touched is not None:
        async with env.scope() as session:
            built = await repo.current_run(session, env.project_id, 'item') is not None
        if built:
            await mark_items_of(env, touched)
            kind = 'near_dup_rescore'
    try:
        async with async_session_factory()() as session:
            started = await start_job(
                session,
                kind,
                env.project_id,
                params={'level': 'item'},
                parent_job_id=env.job_id,
                requested_by=REQUESTER,
                idempotency_key=f'near_dup_chain:{run_id}',
            )
    except RequestRejectedError as exc:
        if isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy':
            return None
        raise
    return started.job.id
