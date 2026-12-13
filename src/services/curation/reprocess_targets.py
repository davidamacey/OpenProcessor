"""Resolve a reprocess request's targets on the record.

Three target forms: explicit ``crop_ids``, explicit ``image_ids`` or a ``filter``. This module
validates the shape (exactly one form, a filter that actually selects something), turns a filter into
SQL over ``item_state s`` (the item filter's own, :func:`~src.db.queries.item_filter.item_filter_sql`)
and resolves each form to the photos (``image_ids``, ``crop_ids``) or the item keys a scope runs on,
by set and by keyset. It never writes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.queries.item_filter import (
    FilterNotMovedError,
    FilterSql,
    item_filter_sql,
    refuse_pending,
)
from src.db.repos.absent_analysis import photos_absent
from src.db.repos.item_reads import resolve_scope
from src.db.repos.items import item_keys_by_crop_id, item_keys_of_photos
from src.db.repos.rerun_reads import (
    StoredPhoto,
    photos_by_image_ids,
    photos_in_ledger_states,
    photos_not_run,
    photos_of_items,
    photos_of_where,
    photos_page,
    photos_stage_off,
)
from src.db.session import async_session_factory, project_tx
from src.domain.open_vocab_status import NOT_RUN, ledger_states
from src.domain.staged_analysis import LEDGER_KIND, STAGE_OFF_REASON, AnalysisScope
from src.services.curation.item_selection import MAX_SELECTION_SCAN
from src.services.curation.reprocess_models import MAX_TARGET_IDS, ReprocessFilter, ReprocessTargets


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    PageReader = Callable[[AsyncSession, uuid.UUID, str, int, int], Awaitable[list[StoredPhoto]]]

PHOTO_PAGE = 5_000
#: The selectors only the region scope reads; every other scope refuses a filter that sets one.
REGION_ONLY = (
    'region_status',
    'detector',
    'reason',
    'profile_not',
    'profile_revision_below',
    'include_detected',
    'missing_status',
    'missing_provenance',
)


class ReprocessTargetsError(ValueError):
    """The request's targets are malformed (maps to 422
    ``reprocess_targets_invalid``)."""


def validate_targets(targets: ReprocessTargets) -> str:
    """The one target form in use: ``image_ids``, ``crop_ids`` or ``filter``.

    Raises :class:`ReprocessTargetsError` for none, several, an empty id
    list, more than :data:`MAX_TARGET_IDS` ids, or a filter with no field set
    (an empty filter would mean "every item").
    """
    given = [
        name
        for name, value in (
            ('image_ids', targets.image_ids),
            ('crop_ids', targets.crop_ids),
            ('filter', targets.filter),
        )
        if value is not None
    ]
    if len(given) != 1:
        raise ReprocessTargetsError(
            'exactly one of image_ids, crop_ids or filter is required '
            f'(got {", ".join(given) or "none"})'
        )
    kind = given[0]
    if kind in ('image_ids', 'crop_ids'):
        ids = getattr(targets, kind)
        if not ids:
            raise ReprocessTargetsError(f'{kind} is empty')
        if len(ids) > MAX_TARGET_IDS:
            raise ReprocessTargetsError(f'{kind} has {len(ids)} ids; the limit is {MAX_TARGET_IDS}')
    elif targets.filter is not None and targets.filter.is_empty():
        raise ReprocessTargetsError('the filter selects nothing specific; set at least one field')
    if (
        targets.filter is not None
        and NOT_RUN in targets.filter.open_vocab_status
        and targets.filter.open_vocab_status != [NOT_RUN]
    ):
        raise ReprocessTargetsError(
            f'open_vocab_status {NOT_RUN} selects the photos the pass has not run on: it cannot be combined '
            'with a status'
        )
    if kind != 'filter' and (targets.limit is not None or targets.sample is not None):
        raise ReprocessTargetsError('limit and sample apply to a filter, not to explicit ids')
    if targets.sample is not None and targets.limit is None:
        raise ReprocessTargetsError('sample needs a limit')
    if (
        targets.limit is not None
        and targets.filter is not None
        and has_image_selector(targets.filter)
        and not targets.filter.analysis_pending
        and not targets.filter.analysis_skipped
        and not targets.filter.analysis_absent
    ):
        raise ReprocessTargetsError(
            'limit applies to item filters and to analysis_pending, analysis_skipped and analysis_absent, '
            'not to the other image-level selectors'
        )
    if targets.filter is not None:
        try:
            refuse_pending(targets.filter)
        except FilterNotMovedError as exc:
            raise ReprocessTargetsError(str(exc)) from exc
    return kind


def has_image_selector(f: ReprocessFilter) -> bool:
    """The filter selects images (not items): see :class:`ReprocessFilter`."""
    return (
        f.all_images
        or bool(f.open_vocab_status)
        or bool(f.analysis_pending)
        or bool(f.analysis_skipped)
        or bool(f.analysis_absent)
    )


def has_profile_selector(f: ReprocessFilter) -> bool:
    return f.profile_not is not None or f.profile_revision_below is not None


def region_only_fields(f: ReprocessFilter) -> list[str]:
    """The region-scope selectors ``f`` sets (a scope that does not read them must refuse them, never
    widen its selection by ignoring them)."""
    empty = ReprocessFilter()
    return [name for name in REGION_ONLY if getattr(f, name) != getattr(empty, name)]


async def item_base_where(f: ReprocessFilter) -> FilterSql:
    """The item filter part of ``f`` as SQL over ``item_state s`` (no browse visibility: a re-run
    reaches hold-out and set-aside items, which the lock rule keeps from being overridden).

    Raises:
        ReprocessTargetsError: a malformed band or id, or a family the record does not answer yet.
    """
    project = current_project_id()
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            scope = await resolve_scope(session, project, f)
        return item_filter_sql(f, scope)
    except (ValueError, FilterNotMovedError) as exc:
        raise ReprocessTargetsError(str(exc)) from exc


async def photos_for_image_ids(image_ids: Sequence[str]) -> list[StoredPhoto]:
    """The stored photos among ``image_ids``, in the order named, without repeats."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        found = await photos_by_image_ids(session, project, image_ids)
    return [found[i] for i in dict.fromkeys(image_ids) if i in found]


async def item_keys_for_crop_ids(crop_ids: Sequence[str]) -> dict[str, int]:
    """``{crop id: item_key}`` of the items among ``crop_ids`` (wire ids)."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return await item_keys_by_crop_id(session, project, list(crop_ids))


async def photos_for_item_keys(item_keys: Sequence[int]) -> list[StoredPhoto]:
    async with async_session_factory()() as session, project_tx(session, current_project_id()):
        return await photos_of_items(session, item_keys)


async def item_keys_on_photos(photo_keys: Sequence[int]) -> list[int]:
    async with async_session_factory()() as session, project_tx(session, current_project_id()):
        return await item_keys_of_photos(session, photo_keys)


async def _pending_page(
    session: AsyncSession, project: uuid.UUID, kind: str, after: int, n: int
) -> list[StoredPhoto]:
    return await photos_in_ledger_states(session, project, kind, ['pending'], after=after, limit=n)


async def _stage_off_page(
    session: AsyncSession, project: uuid.UUID, kind: str, after: int, n: int
) -> list[StoredPhoto]:
    return await photos_stage_off(session, project, kind, after=after, limit=n)


async def _absent_page(
    session: AsyncSession, project: uuid.UUID, kind: str, after: int, n: int
) -> list[StoredPhoto]:
    return await photos_absent(session, project, kind, after=after, limit=n)


async def _photos_with_rows(
    wanted: Sequence[tuple[AnalysisScope, PageReader]], limit: int | None
) -> list[StoredPhoto]:
    """The photos with a ledger row ``read`` selects, for each ``(scope, read)``, in photo order, walked by
    keyset (``ix_analysis_ledger_open``). With ``limit`` the first ``limit`` photos; without it a selection above
    :data:`MAX_SELECTION_SCAN` photos is refused (never truncated)."""
    project = current_project_id()
    bound = MAX_SELECTION_SCAN if limit is None else limit
    found: dict[int, StoredPhoto] = {}
    for scope, read in wanted:
        after = 0
        while True:
            async with async_session_factory()() as session, project_tx(session, project):
                page = await read(
                    session, project, LEDGER_KIND[scope], after, min(PHOTO_PAGE, bound + 1)
                )
            found.update((p.photo_key, p) for p in page)
            if len(found) > bound or len(page) < min(PHOTO_PAGE, bound + 1):
                break
            after = page[-1].photo_key
    photos = [found[k] for k in sorted(found)]
    if limit is not None:
        return photos[:limit]
    if len(photos) > bound:
        raise ReprocessTargetsError(f'the filter reaches more than {bound} photos; narrow it')
    return photos


async def photos_pending_analysis(
    scopes: Sequence[AnalysisScope], *, limit: int | None = None
) -> list[StoredPhoto]:
    """The photos with a ``pending`` ledger row of any of ``scopes``, in photo order. With ``limit`` the first
    ``limit`` photos: the follow-up of a staged ingest takes a bounded part of a backlog and the next run takes
    the rest.

    Raises:
        ReprocessTargetsError: more photos than the bound and no ``limit``.
    """
    return await _photos_with_rows([(s, _pending_page) for s in scopes], limit)


async def _photos_waiting(f: ReprocessFilter, *, limit: int | None) -> list[StoredPhoto]:
    """The photos ``f`` selects by their ledger rows: ``pending`` for ``analysis_pending``, ``skipped`` for
    ``stage_off`` for ``analysis_skipped`` (a row skipped for another reason is never selected), and no row at all
    for ``analysis_absent`` (a photo stored before the analysis existed)."""
    wanted = (
        [(s, _pending_page) for s in f.analysis_pending]
        + [(s, _stage_off_page) for s in f.analysis_skipped]
        + [(s, _absent_page) for s in f.analysis_absent]
    )
    return await _photos_with_rows(wanted, limit)


async def photos_for_filter(f: ReprocessFilter, *, limit: int | None = None) -> list[StoredPhoto]:
    """The photos an image-unit filter names: every photo (``all_images``), the photos whose
    open-vocabulary ledger entry is in the named states, the photos whose faces or text analysis is
    ``pending`` (``analysis_pending``), was skipped for ``stage_off`` (``analysis_skipped``) or has no row (``analysis_absent``), all bounded by
    ``limit``, or the photos holding an item the item filter
    selects. Walked by keyset; a selection above :data:`MAX_SELECTION_SCAN` photos is refused (never
    truncated).

    Raises:
        ReprocessTargetsError: more photos than the bound.
    """
    if f.analysis_pending or f.analysis_skipped or f.analysis_absent:
        return await _photos_waiting(f, limit=limit)
    project = current_project_id()
    where = None if has_image_selector(f) else await item_base_where(f)
    out: list[StoredPhoto] = []
    after = 0
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            if f.open_vocab_status == [NOT_RUN]:
                page = await photos_not_run(
                    session, project, 'open_vocab', after=after, limit=PHOTO_PAGE
                )
            elif f.open_vocab_status:
                page = await photos_in_ledger_states(
                    session,
                    project,
                    'open_vocab',
                    ledger_states(f.open_vocab_status),
                    after=after,
                    limit=PHOTO_PAGE,
                    except_reason=STAGE_OFF_REASON,
                )
            elif where is None:
                page = await photos_page(session, project, after=after, limit=PHOTO_PAGE)
            else:
                page = await photos_of_where(session, project, where, after=after, limit=PHOTO_PAGE)
        out.extend(page)
        if len(out) > MAX_SELECTION_SCAN:
            raise ReprocessTargetsError(
                f'the filter reaches more than {MAX_SELECTION_SCAN} photos; narrow it'
            )
        if len(page) < PHOTO_PAGE:
            return out
        after = page[-1].photo_key


__all__ = [
    'PHOTO_PAGE',
    'REGION_ONLY',
    'ReprocessTargetsError',
    'has_image_selector',
    'has_profile_selector',
    'item_base_where',
    'item_keys_for_crop_ids',
    'item_keys_on_photos',
    'photos_for_filter',
    'photos_for_image_ids',
    'photos_for_item_keys',
    'photos_pending_analysis',
    'region_only_fields',
    'validate_targets',
]
