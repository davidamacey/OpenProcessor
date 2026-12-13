"""The job ``privacy_redact``: make the burned pictures of the copies it names (plan 15 section 4.10).

``params['copy_keys']`` holds up to :data:`MAX_COPIES` keys of ``outbound_copies`` rows (one request asks for one). Per
copy the job reads the row, the photo and the boxes again and recomputes the box revision: a copy whose photo is gone,
whose analysis is no longer settled or whose digest moved since it was asked for is **superseded** (its row is
deleted; nothing was written) and the next request makes a new key. Otherwise it asks the image engine for the whole
frame of the photo (never the original, so RAW and HEIC are handled by the engine), draws the boxes
(:mod:`src.services.privacy.redaction_render`), writes the files under the copy's folder and ends the row ``ready``.

A closed failure (the file is gone or changed, the frame cannot be drawn on) ends the row ``failed`` with its reason;
an engine that is busy or a store that cannot be written raises, so the job is tried again. A row that was swept
while its files were being written has its folder removed again. A copy already ``ready`` (a delivery repeated) is
left as it is.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project_key
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import outbound_copies as copies, photo_reads
from src.domain.derived_keys import MAX_CUT_MAX_SIDE
from src.domain.outbound_keys import copy_folder, picture_key
from src.domain.redaction import (
    FAILURE_RENDER,
    FAILURE_SOURCE_CHANGED,
    FAILURE_SOURCE_MISSING,
    REDACTION_VERSION,
    box_digest,
    parse_styles,
)
from src.services.curation.derived_files import (
    DerivedRenderError,
    DerivedSourceChangedError,
    derived_bytes,
    whole_frame_store_key,
)
from src.services.curation.image_serving import derived_photo
from src.services.jobs.bound import bound_job_project
from src.services.privacy.outbound import MAX_COPIES, content_id, covered
from src.services.privacy.redact_boxes import redact_for_photos
from src.services.privacy.redaction_render import FrameUnreadableError, burn_frame
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from src.clients.storage.roots import RootedStore
    from src.db.repos.photo_reads import PhotoSource
    from src.domain.redaction import Covered
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

METHOD: Final = 'picture'


async def _boxes_of(
    ctx: JobContext, project: uuid.UUID, rows: Sequence[copies.CopyRow]
) -> tuple[dict[int, PhotoSource], dict[int, tuple[bool, list[Covered]]]]:
    """The photos of ``rows`` and, per photo key, whether its analysis is settled and the boxes now (one read of
    the boxes per distinct styles text)."""
    by_styles: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        by_styles[row.styles].append(row.photo_key)
    async with ctx.session() as session:
        sources = await photo_reads.photo_sources_by_key(
            session, project, [r.photo_key for r in rows]
        )
        found: dict[int, tuple[bool, list[Covered]]] = {}
        for text, keys in by_styles.items():
            answer = await redact_for_photos(session, project, keys, parse_styles(text).by_kind())
            for key, redaction in answer.items():
                found[key] = (not redaction.pending, covered(redaction.boxes))
    return sources, found


async def _write(
    store: RootedStore,
    project_key: int,
    source: PhotoSource,
    row: copies.CopyRow,
    boxes: list[Covered],
) -> int:
    """Draw the copy and write its files; the bytes written."""
    photo = derived_photo(source)
    frame = await asyncio.to_thread(
        derived_bytes, await whole_frame_store_key(photo, MAX_CUT_MAX_SIDE)
    )
    files = await asyncio.to_thread(burn_frame, frame, boxes)
    for name, data in files.items():
        key = picture_key(project_key, source.image_id, row.copy_id, name)
        await asyncio.to_thread(store.write_atomic, key, data)
    return sum(len(d) for d in files.values())


async def _end(
    ctx: JobContext, project: uuid.UUID, copy_key: int, outcome: str, **fields: Any
) -> bool:
    async with ctx.session() as session:
        if outcome == 'ready':
            return await copies.mark_ready(session, project, copy_key, **fields)
        return await copies.mark_failed(session, project, copy_key, **fields)


async def _drop_unless_ready(
    ctx: JobContext,
    project: uuid.UUID,
    store: RootedStore,
    row: copies.CopyRow,
    source: PhotoSource,
) -> None:
    """The row did not end ``ready`` for this job: it was swept (its folder goes again) or another job made the same
    copy first (its files are the same bytes and stay: the zip job and the picture job may meet on one copy)."""
    async with ctx.session() as session:
        now = await copies.read_copies(session, project, [row.copy_key])
    if not any(r.state == 'ready' for r in now):
        await asyncio.to_thread(
            store.delete_prefix, copy_folder(current_project_key(), source.image_id, row.copy_id)
        )


async def _make_one(
    ctx: JobContext,
    project: uuid.UUID,
    store: RootedStore,
    row: copies.CopyRow,
    source: PhotoSource,
    boxes: list[Covered],
) -> str:
    """Make one copy; ``ready``, or ``failed`` with its row ended."""
    project_key = current_project_key()
    try:
        size = await _write(store, project_key, source, row, boxes)
    except (FileNotFoundError, RequestRejectedError):
        reason = FAILURE_SOURCE_MISSING
    except DerivedSourceChangedError:
        reason = FAILURE_SOURCE_CHANGED
    except (DerivedRenderError, FrameUnreadableError):
        reason = FAILURE_RENDER
    else:
        if not await _end(ctx, project, row.copy_key, 'ready', method=METHOD, size=size):
            await _drop_unless_ready(ctx, project, store, row, source)
        return 'ready'
    await _end(ctx, project, row.copy_key, 'failed', reason=reason)
    return 'failed'


async def make_copies(ctx: JobContext, project: uuid.UUID, keys: Sequence[int]) -> dict[int, str]:
    """Make the pending copies among ``keys`` (at most :data:`MAX_COPIES`) inside the running job ``ctx``: the outcome of
    each, by copy key (``ready``, ``failed`` or ``superseded``). A copy that is not pending is not in the answer. The
    picture job runs it for its own keys; a zip job runs it for the copies of its slice (it never waits for another
    job to make them).

    Raises:
        DerivedBusyError: the image engine could not take the render now.
        OSError: the store could not be written.
    """
    outcomes: dict[int, str] = {}
    store = build_rooted_store(storage_root_paths())
    async with ctx.session() as session:
        rows = [
            r
            for r in await copies.read_copies(session, project, list(keys)[:MAX_COPIES])
            if r.state == 'pending'
        ]
    sources, found = await _boxes_of(ctx, project, rows)
    gone: list[int] = []
    for row in rows:
        if ctx.cancelled():
            break
        source = sources.get(row.photo_key)
        settled, boxes = found.get(row.photo_key, (False, []))
        if (
            source is None
            or not settled
            or row.box_digest
            != box_digest(content_id(source), row.styles, REDACTION_VERSION, boxes)
        ):
            gone.append(row.copy_key)
            outcomes[row.copy_key] = 'superseded'
            continue
        outcomes[row.copy_key] = await _make_one(ctx, project, store, row, source, boxes)
    if gone:
        async with ctx.session() as session:
            await copies.delete_copies(session, project, gone)
    return outcomes


async def run_redact_job(ctx: JobContext) -> JobResult:
    """The handler of ``privacy_redact``.

    Raises:
        DerivedBusyError: the image engine could not take the render now (the job is tried again).
        OSError: the store could not be written (the job is tried again).
    """
    keys = [int(k) for k in ctx.params['copy_keys']][:MAX_COPIES]
    async with bound_job_project(ctx) as project:
        outcomes = await make_copies(ctx, project, keys)
    tally = {
        outcome: sum(1 for v in outcomes.values() if v == outcome)
        for outcome in ('ready', 'failed', 'superseded')
    }
    logger.info('privacy_redact job_id=%s %s', ctx.job_id, tally)
    return JobResult(tally)
