"""Photo captions made in the background by the library's own vision model (plan 23 card F18a, owner decision of
14 December 2026).

A caption here is a short machine text about one photo, kept in ``photo_machine_captions`` and shown labelled as the
model's. It is never the person's caption (``photo_state.caption`` is theirs, a claim the fold keeps) and never a memory
title or caption (those are templates).

**The job** ``library_captions`` runs on the ``library`` queue, one a project at a time. An hourly tick
(:mod:`src.services.periodic.library_captions`) starts it only while the library's vision endpoint runs on this host
(``settings.active_labeler_here``: a picture never goes to another machine) and there is work: a photo the model may
caption, or search documents that disagree with the ``machine_captions`` switch. The ``library`` worker has one slot, so
**a run is bounded** (:data:`RUN_MAX_PHOTOS` photos or :data:`RUN_MAX_SECONDS` seconds) and the next tick continues.

A run first makes the search documents agree with the switch (``captions_indexed_on``, a machine key), then, with the
switch on, walks the photos without a caption in key order: a hidden, locked, trashed or rule-excluded photo is never
sent to the model (``view_filter`` fails closed) and is checked again just before its caption is written, because the
model takes seconds. A run goes on after the last photo the one before it tried (``captions_after``, a machine key)
and starts again from the first at the end of the list, so a photo that could not be captioned is tried again once per
pass and never holds the others back. It asks the question of :data:`CAPTION_QUESTION` about the preview the viewer shows
(:func:`~src.services.library.lookup.preview_jpeg`) through the same image request "What is this?" sends
(:meth:`~src.services.labeling.vlm_labeler_lookup.LookUpOps.answer_about`), and stores the captions in batches of
:data:`SAVE_EVERY` with the search documents of those photos in the same transaction. An endpoint that fails
:data:`FAILURES_BEFORE_STOP` times in a row ends the run (``endpoint_failing``); a photo that cannot be rendered or
gets no usable answer is counted under ``failed``, and :data:`UNUSABLE_BEFORE_STOP` of them in a row end the run
(``no_usable_answers``; the next run goes on after them).

:func:`served_caption` is what the photo detail reads: nothing while the switch is off.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Final

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos import photo_machine_captions as repo, search_copy, settings as settings_repo
from src.db.repos.photo_machine_captions import MachineCaption
from src.db.session import async_session_factory, project_tx
from src.services.curation.derived_files import DerivedRenderError
from src.services.jobs.bound import bound_job_project
from src.services.labeling.vlm_labeler_lookup import cut_at_word
from src.services.labeling.vlm_models import VlmTransportError
from src.services.library import exclusion_filters, settings
from src.services.library.lookup import model_label, preview_jpeg


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

RUN_MAX_PHOTOS: Final = 200
"""The most captions one run writes; the next hourly tick continues."""
RUN_MAX_SECONDS: Final = 600
"""The longest one run captions (the job's soft limit is above it)."""
PAGE: Final = 200
"""Photos read from the database at a time."""
MAX_PAGES: Final = 50
"""Pages one run reads at most (photos the library's rules leave out are read and skipped, never captioned)."""
WANTS_PAGES: Final = 5
"""Pages the tick reads to find one photo the model may caption before it starts a run to look further."""
INDEX_PAGE: Final = 500
SAVE_EVERY: Final = 10
FAILURES_BEFORE_STOP: Final = 5
UNUSABLE_BEFORE_STOP: Final = 25
"""Photos in a row with nothing usable: the endpoint answers but cannot do the task (a text-only model, a wrong
setting), and every hour's run would otherwise ask about the whole library to no end."""
CAPTION_MAX: Final = 300
"""The longest caption stored, in characters (the table allows more)."""

CAPTION_SYSTEM: Final = 'You describe a photo with JSON only: {"caption": str}.'
CAPTION_QUESTION: Final = (
    'Describe this photo in one plain sentence of at most 25 words: the main subjects, where it is and what is '
    'happening. Do not name a person and do not guess what you cannot see.'
)


def caption_text(reply: dict[str, Any] | None) -> str | None:
    """The sentence of the model's reply, white space made single and cut at a word within :data:`CAPTION_MAX`;
    ``None`` for no reply, no ``caption`` or an empty one, so no answer is never stored as one."""
    raw = None if reply is None else reply.get('caption')
    if not isinstance(raw, str):
        return None
    text = ' '.join(raw.split())
    return cut_at_word(text, CAPTION_MAX) if text else None


async def served_caption(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> tuple[str | None, str | None]:
    """``(text, model_label)`` of the photo's machine caption, or ``(None, None)`` when the library's switch is off
    or the photo has none. The session is inside the project's ``project_tx``."""
    if not (await settings.read_values(session, project)).machine_captions:
        return None, None
    found = await repo.caption_of(session, project, photo_key)
    return (None, None) if found is None else found


# --- what the job reads and writes: one function each, each in its own short transaction --------------


@asynccontextmanager
async def _tx(project: uuid.UUID) -> AsyncIterator[AsyncSession]:
    async with async_session_factory()() as session, project_tx(session, project):
        yield session


async def _values(project: uuid.UUID) -> settings.LibraryValues:
    async with _tx(project) as session:
        return await settings.read_values(session, project)


async def _candidates(project: uuid.UUID, after: int, limit: int) -> list[tuple[int, str]]:
    async with _tx(project) as session:
        return await repo.uncaptioned_page(session, project, after, limit)


async def _visible(project: uuid.UUID, keys: Sequence[int]) -> list[int]:
    """The keys the library's hide rules leave in view (all of them while no rule hides)."""
    async with _tx(project) as session:
        return await exclusion_filters.visible_photo_keys(session, project, list(keys))


async def _eligible(project: uuid.UUID, keys: Sequence[int]) -> list[int]:
    """The keys still allowed a caption: the page's own conditions and the hide rules, read again."""
    async with _tx(project) as session:
        still = await repo.still_eligible(session, project, keys)
    return await _visible(project, still)


async def _describe(project: uuid.UUID, image_id: str) -> bytes:
    async with async_session_factory()() as session:
        return await preview_jpeg(session, project, image_id)


async def _store(project: uuid.UUID, rows: Sequence[MachineCaption]) -> None:
    async with _tx(project) as session:
        await repo.upsert_captions(session, project, rows)
        await search_copy.refresh(session, [r.photo_key for r in rows])


async def _captioned(project: uuid.UUID, after: int, limit: int) -> list[int]:
    async with _tx(project) as session:
        return await repo.captioned_page(session, project, after, limit)


async def _refresh_documents(project: uuid.UUID, keys: Sequence[int]) -> None:
    async with _tx(project) as session:
        await search_copy.refresh(session, keys)


async def _set_machine_key(project: uuid.UUID, key: str, value: bool | int) -> None:
    async with _tx(project) as session:
        await settings_repo.merge_library_keys(
            session, project, {key: value}, by='library_captions'
        )


async def _mark_indexed(project: uuid.UUID, value: bool) -> None:
    await _set_machine_key(project, 'captions_indexed_on', value)


async def _keep_position(project: uuid.UUID, value: int) -> None:
    await _set_machine_key(project, 'captions_after', value)


# --- the question of whether there is work, and the run ------------------------------------------------


async def wants_run(project: uuid.UUID) -> bool:
    """Whether a run has anything to do: the search documents disagree with the switch (no model needed), or the switch
    is on, the endpoint runs on this host and a photo the model may caption waits. The project is bound by the caller."""
    values = await _values(project)
    if values.captions_indexed_on != values.machine_captions:
        return True
    if not values.machine_captions:
        return False
    labeler, on_host = await settings.active_labeler_here()
    if labeler is None or not on_host:
        return False
    after = 0
    for _ in range(WANTS_PAGES):
        page = await _candidates(project, after, PAGE)
        if not page:
            return False
        if await _visible(project, [key for key, _ in page]):
            return True
        after = page[-1][0]
    return True


async def _resync(
    ctx: JobContext, project: uuid.UUID, switch: bool, totals: dict[str, Any]
) -> bool:
    """Make the search document of every captioned photo agree with the switch, then record it. ``False``: stopped."""
    after = 0
    while True:
        if ctx.cancelled():
            return False
        keys = await _captioned(project, after, INDEX_PAGE)
        if not keys:
            break
        await _refresh_documents(project, keys)
        totals['indexed'] += len(keys)
        after = keys[-1]
    await _mark_indexed(project, switch)
    return True


async def _flush(
    ctx: JobContext, project: uuid.UUID, rows: list[MachineCaption], totals: dict[str, Any]
) -> None:
    """Write the batch, less the photos that stopped being eligible while the model answered."""
    if not rows:
        return
    allowed = set(await _eligible(project, [r.photo_key for r in rows]))
    final = [r for r in rows if r.photo_key in allowed]
    totals['skipped'] += len(rows) - len(final)
    if final:
        await _store(project, final)
        totals['captioned'] += len(final)
    rows.clear()
    await ctx.progress(totals['captioned'], None, 'captions', totals)


def _stop_reason(ctx: JobContext, deadline: float, written: int, unusable: int) -> str | None:
    """Why no further photo is asked about; ``unusable`` is the photos in a row with nothing usable."""
    if ctx.cancelled():
        return 'cancelled'
    if unusable >= UNUSABLE_BEFORE_STOP:
        return 'no_usable_answers'
    if written >= RUN_MAX_PHOTOS or time.monotonic() >= deadline:
        return 'run_bound'
    return None


async def _caption_photos(
    ctx: JobContext, project: uuid.UUID, labeler: Any, label: str, totals: dict[str, Any]
) -> None:
    deadline = time.monotonic() + RUN_MAX_SECONDS
    rows: list[MachineCaption] = []
    start = after = (await _values(project)).captions_after
    failures = unusable = 0
    for _ in range(MAX_PAGES):
        if not (await _values(project)).machine_captions:
            totals['stopped'] = 'switch_off'
            break
        page = await _candidates(project, after, PAGE)
        if not page:
            after = 0
            break
        visible = set(await _visible(project, [key for key, _ in page]))
        totals['skipped'] += len(page) - len(visible)
        for key, image_id in page:
            if key not in visible:
                after = key
                continue
            stop = _stop_reason(ctx, deadline, totals['captioned'] + len(rows), unusable)
            if stop is not None:
                totals['stopped'] = stop
                break
            after = key
            try:
                jpeg = await _describe(project, image_id)
                text = caption_text(
                    await labeler.answer_about(jpeg, CAPTION_SYSTEM, CAPTION_QUESTION)
                )
            except VlmTransportError:
                totals['failed'] += 1
                failures += 1
                if failures >= FAILURES_BEFORE_STOP:
                    totals['stopped'] = 'endpoint_failing'
                    break
                continue
            except (RequestRejectedError, DerivedRenderError, OSError) as exc:
                logger.warning('library_captions.photo_failed', error_type=type(exc).__name__)
                text = None
            else:
                failures = 0
            if text is None:
                totals['failed'] += 1
                unusable += 1
                continue
            unusable = 0
            rows.append(MachineCaption(key, text, label))
            if len(rows) >= SAVE_EVERY:
                await _flush(ctx, project, rows, totals)
        if 'stopped' in totals:
            break
    await _flush(ctx, project, rows, totals)
    if after != start:
        await _keep_position(project, after)


async def run_captions_job(ctx: JobContext) -> dict[str, Any]:
    """``library_captions``: the documents agree with the switch, then, switch on and the endpoint on this host, up to
    :data:`RUN_MAX_PHOTOS` captions or :data:`RUN_MAX_SECONDS` seconds. The result counts ``indexed``, ``captioned``,
    ``skipped`` and ``failed`` photos and names why a run ended early under ``stopped``: ``switch_off``,
    ``endpoint_unavailable``, ``endpoint_failing``, ``no_usable_answers``, ``run_bound`` or ``cancelled``."""
    totals: dict[str, Any] = {'indexed': 0, 'captioned': 0, 'skipped': 0, 'failed': 0}
    async with bound_job_project(ctx) as project:
        values = await _values(project)
        if values.captions_indexed_on != values.machine_captions and not await _resync(
            ctx, project, values.machine_captions, totals
        ):
            totals['stopped'] = 'cancelled'
            return totals
        if not values.machine_captions:
            totals['stopped'] = 'switch_off'
            return totals
        labeler, on_host = await settings.active_labeler_here()
        label = model_label()
        if labeler is None or not on_host or label is None:
            totals['stopped'] = 'endpoint_unavailable'
            return totals
        await _caption_photos(ctx, project, labeler, label, totals)
    return totals
