"""The image gallery: `GET .../images` as a view model, read from the record.

A page is one statement over ``photos`` (15b P6): the item filter is a semi-join inside the
limited subquery, so a filtered page is never cut short, and the card counts come from
``photo_counts``. The sorts, the cursor and the two-segment loop (a sort with a missing-last key
reads the present rows, then the missing ones) live here; ``src.db.repos.photo_reads`` runs one
prepared segment.

* keyset paging: https://www.postgresql.org/docs/18/queries-limit.html
* row comparison: https://www.postgresql.org/docs/18/functions-comparisons.html#ROW-WISE-COMPARISON
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.config.project_context import current_project_id, project_api_base
from src.db.queries.item_filter import near_dups, refuse_pending
from src.db.queries.keyset import (
    Direction,
    Segment,
    SortKey,
    SortSpec,
    column_label,
    keyset_clause,
    order_terms,
    sort_spec,
)
from src.db.repos import near_dup as near_dup_repo, photo_reads
from src.db.repos.item_reads import resolve_scope
from src.db.repos.item_records import load_item_records
from src.db.repos.photo_reads import PageFilter, PageSegment, PhotoRow
from src.db.session import project_tx
from src.domain.image_query import ImageQuery, ImageQueryError
from src.domain.list_totals import TOTAL_CAP, Total
from src.domain.wire_ids import WireIdError, to_uuid
from src.schemas.curation.images import ImageCard, ImageCounts, ImageLocate, ImagePage
from src.schemas.curation.views import HiddenCounts
from src.services.curation.hidden_counts import hidden_in_record
from src.services.curation.image_boxes import record_box_views
from src.services.curation.image_facts import near_dup_of, stored_file_name, thumbnail_url
from src.services.curation.list_counts import CarriedCounts, carried_counts
from src.services.curation.list_cursor import cursor_for_row, decode_cursor_state, split_rows


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.item_records import ItemRecord
    from src.db.repos.near_dup import PhotoGroup
    from src.schemas.curation.images import BoxView

EMPTY_MESSAGES: Final = {
    'no_images': 'No images yet. Ingest images to see them here.',
    'no_match': 'No images match this filter.',
}


@dataclass(frozen=True)
class _Sort:
    label: str
    kind: str
    spec: SortSpec


_WAYS: Final[tuple[Direction, Direction]] = ('desc', 'asc')


def _build_sorts() -> dict[str, _Sort]:
    out: dict[str, _Sort] = {}

    def add(field: str, way: Direction, label: str, kind: str, key: SortKey | None) -> None:
        sid = f'{field}:{way}'
        keys = [] if key is None else [key]
        spec = sort_spec(sid, keys, tiebreak='p.photo_key', tiebreak_kind='bigint', direction=way)
        out[sid] = _Sort(label, kind, spec)

    # indexed_at is insert order: the photo key alone (index X9).
    add('indexed_at', 'desc', 'Newest indexed', 'photos', None)
    add('indexed_at', 'asc', 'Oldest indexed', 'photos', None)
    for way, label in zip(_WAYS, ('Newest captured', 'Oldest captured'), strict=True):
        add(
            'taken_at',
            way,
            label,
            'taken',
            SortKey('c.taken_local', 'timestamp', way, nullable=True),
        )
    for way, label in (('asc', 'Path (A to Z)'), ('desc', 'Path (Z to A)')):
        add('file_name', way, label, 'photos', SortKey('p.storage_key', 'text', way))
    for way, label in zip(_WAYS, ('Most unlabelled first', 'Fewest unlabelled first'), strict=True):
        add('unlabeled_count', way, label, 'counts', SortKey('pc.unlabeled', 'bigint', way))
    return out


_SORTS: Final = _build_sorts()
SORT_OPTIONS: Final = [{'id': k, 'label': s.label} for k, s in _SORTS.items()]

_LABEL_STATE: Final[dict[str, str]] = {
    'has_unlabeled': 'pc.unlabeled > 0',
    'all_labeled': 'pc.items > 0 AND pc.unlabeled = 0',
    'no_items': 'pc.items = 0',
}


def _sort_of(sort_id: str) -> _Sort:
    if sort_id not in _SORTS:
        msg = f'sort must be one of {sorted(_SORTS)}'
        raise ImageQueryError(msg)
    return _SORTS[sort_id]


def _page_filter(q: ImageQuery, translated: photo_reads.PhotoFilterSql) -> PageFilter:
    """The photo list's own parameters beside the translated item filter."""
    photo = list(translated.photo)
    counts: list[str] = []
    params = dict(translated.params)
    if q.view.source is not None:
        photo.append('p.source = :view_source')
        params['view_source'] = q.view.source
    if q.view.near_dup is not None:
        photo.append(
            near_dups.view_clause(q.view.near_dup, key='p.photo_key', project='p.project_id')
        )
    if q.view.label_state is not None:
        counts.append(_LABEL_STATE[q.view.label_state])
    if q.view.in_holdout is not None:
        counts.append('pc.in_holdout > 0' if q.view.in_holdout else 'pc.in_holdout = 0')
    return PageFilter(photo, counts, translated.items, params)


def _segment(sort: _Sort, state_after: Sequence[Any] | None, seg: Segment) -> PageSegment:
    spec = sort.spec
    keyset = keyset_clause(spec, state_after, seg)
    labels = ', '.join(f'pg.{column_label(i)}' for i in range(len(spec.keys)))
    return PageSegment(
        kind=sort.kind,
        seg=seg,
        select_list=spec.select_list(),
        key_labels=labels,
        keyset_sql=keyset.sql,
        keyset_params=keyset.params,
        order_sql=order_terms(spec, seg),
        outer_order_sql=order_terms(spec, seg, labelled=True),
    )


def _is_unfiltered(flt: PageFilter) -> bool:
    return not (flt.photo or flt.counts or flt.items)


async def _first_page_counts(
    session: AsyncSession,
    project_id: uuid.UUID,
    flt: PageFilter,
    q: ImageQuery,
    scope: Any,
) -> CarriedCounts:
    """What a first page counts: the photo total (exact from the summary when nothing filters,
    else capped) and the items the list hides."""
    if _is_unfiltered(flt):
        totals = await photo_reads.photo_totals(session, project_id)
        total = Total.exact(totals.located + totals.unlocated)
    else:
        total = await photo_reads.count_photos(session, project_id, flt, cap=TOTAL_CAP)
    hidden = await hidden_in_record(
        session,
        project_id,
        q.item_filter,
        scope,
        include_test=q.view.include_test,
        include_excluded='excluded' in q.item_filter.review_status,
    )
    return CarriedCounts(total, hidden)


async def _read_rows(
    session: AsyncSession,
    project_id: uuid.UUID,
    sort: _Sort,
    flt: PageFilter,
    q: ImageQuery,
    *,
    after: Sequence[Any] | None,
    start: Segment,
) -> list[dict[str, Any]]:
    """Up to ``limit + 1`` rows after the cursor: the present-key segment, then the missing one."""
    wanted = q.limit + 1
    segments: list[Segment] = ['v', 'n'] if sort.spec.nullable_index is not None else ['v']
    rows: list[dict[str, Any]] = []
    for seg in segments[segments.index(start) :]:
        resumed = after if seg == start else None
        rows.extend(
            await photo_reads.page_rows(
                session,
                _segment(sort, resumed, seg),
                flt,
                project_id=project_id,
                limit=wanted - len(rows),
                include_test=q.view.include_test,
            )
        )
        if len(rows) >= wanted:
            break
    return rows


def _boxes(photo: PhotoRow, records: Mapping[int, list[ItemRecord]], names: Any) -> list[BoxView]:
    return record_box_views(records.get(photo.photo_key, []), names)


def _card(
    photo: PhotoRow,
    prefix: str,
    policy: str,
    boxes: list[BoxView],
    groups: Mapping[str, PhotoGroup] | None,
) -> ImageCard:
    taken = photo.taken_utc or photo.taken_local
    return ImageCard(
        image_id=photo.image_id,
        file_name=stored_file_name(photo.source_identifier, photo.storage_key),
        thumbnail_url=thumbnail_url(prefix, photo.image_id),
        width=photo.width,
        height=photo.height,
        source=photo.source,
        indexed_at=photo.created_at.isoformat(),
        taken_at=None if taken is None else taken.isoformat(),
        has_location=photo.located and policy != 'drop',
        counts=ImageCounts(
            items=photo.items,
            labeled=photo.labeled,
            validated=photo.validated,
            unlabeled=photo.unlabeled,
            in_holdout=photo.in_holdout,
        ),
        near_dup=near_dup_of(groups),
        boxes=boxes,
        boxes_truncated=len(photo.item_keys) >= photo_reads.CARD_ITEMS_MAX
        and photo.items > len(photo.item_keys),
    )


async def image_page(session: AsyncSession, q: ImageQuery, policy: str) -> ImagePage:
    """One page of photos with their counts and boxes, read in one transaction.

    Raises:
        ImageQueryError: an unknown sort.
        CursorError: a foreign cursor.
        FilterNotMovedError: a filter of a family that has not moved.
        ValueError: a malformed filter value.
    """
    refuse_pending(q.item_filter)
    sort = _sort_of(q.view.sort_id)
    state = None if q.cursor is None else decode_cursor_state(q.cursor, sort.spec)
    carried = carried_counts(q.cursor, sort_id=q.view.sort_id)
    project_id = current_project_id()
    async with project_tx(session, project_id):
        scope = await resolve_scope(session, project_id, q.item_filter)
        translated = photo_reads.translate_filter(
            q.item_filter,
            scope,
            key='p.photo_key',
            photo='p',
            include_test=q.view.include_test,
        )
        flt = _page_filter(q, translated)
        counts = carried or await _first_page_counts(session, project_id, flt, q, scope)
        rows = await _read_rows(
            session,
            project_id,
            sort,
            flt,
            q,
            after=None if state is None else state.after,
            start='v' if state is None else state.seg,
        )
        kept, next_cursor = split_rows(rows, sort.spec, q.limit, counts.as_carry())
        photos = [photo_reads.photo_row(r) for r in kept]
        records = await load_item_records(session, [k for p in photos for k in p.item_keys])
        names = await photo_reads.analyser_names(
            session,
            [r.state.detector_analyser_id for r in records if r.state.detector_analyser_id],
        )
        groups = await near_dup_repo.photo_groups(
            session, project_id, [p.photo_key for p in photos]
        )
    by_photo: dict[int, list[ItemRecord]] = {}
    for record in records:
        by_photo.setdefault(record.photo_key, []).append(record)
    prefix = project_api_base()
    cards = [
        _card(p, prefix, policy, _boxes(p, by_photo, names), groups.get(p.photo_key))
        for p in photos
    ]
    empty = None
    if not cards:
        empty = 'no_match' if q.narrowed() else 'no_images'
    return ImagePage(
        items=cards,
        next_cursor=next_cursor,
        **counts.total.as_wire(),
        limit=q.limit,
        sort_applied=q.view.sort_id,
        sort_options=SORT_OPTIONS,
        hidden=HiddenCounts(**counts.hidden_wire()),
        empty_reason=empty,
        empty_message=EMPTY_MESSAGES[empty] if empty else None,
    )


def _absent(image_id: str, reason: str, message: str, total: Total) -> ImageLocate:
    return ImageLocate(
        image_id=image_id,
        in_view=False,
        index=None,
        **total.as_wire(),
        index_capped=False,
        cursor_before=None,
        cursor_after=None,
        previous_image_id=None,
        reason=reason,
        reason_message=message,
    )


async def locate_image(
    session: AsyncSession, q: ImageQuery, policy: str, image_id: str
) -> ImageLocate:
    """P5: where ``image_id`` sits in the list ``q`` would serve; its cursor and limit are
    ignored. The photo is found by its unique wire id, the photos before it are counted to the
    cap and the one before it read.

    Raises:
        ImageQueryError: an unknown sort.
        FilterNotMovedError: a filter of a family that has not moved.
    """
    del policy
    refuse_pending(q.item_filter)
    sort = _sort_of(q.view.sort_id)
    project_id = current_project_id()
    try:
        wanted = to_uuid(image_id)
    except WireIdError:
        return _absent(image_id, 'not_found', 'No such image.', Total.exact(0))
    async with project_tx(session, project_id):
        scope = await resolve_scope(session, project_id, q.item_filter)
        translated = photo_reads.translate_filter(
            q.item_filter, scope, key='p.photo_key', photo='p', include_test=q.view.include_test
        )
        flt = _page_filter(q, translated)
        total = (await _first_page_counts(session, project_id, flt, q, scope)).total
        found = await photo_reads.locate_photo(
            session, project_id, wanted, sort.spec, flt, cap=TOTAL_CAP
        )
    if not found.exists:
        return _absent(image_id, 'not_found', 'No such image.', total)
    if found.own is None or found.before is None:
        return _absent(
            image_id, 'filtered_out', 'The image is not in the current filtered view.', total
        )
    previous = found.previous
    wire_previous = None
    if previous is not None:
        wire_previous = await _wire_id(session, project_id, int(previous['photo_key']))
    return ImageLocate(
        image_id=image_id,
        in_view=True,
        index=found.before.n,
        **total.as_wire(),
        index_capped=found.before.capped or found.before.unknown,
        cursor_before=None if previous is None else cursor_for_row(sort.spec, previous),
        cursor_after=cursor_for_row(sort.spec, found.own),
        previous_image_id=wire_previous,
        reason=None,
        reason_message=None,
    )


async def _wire_id(session: AsyncSession, project_id: uuid.UUID, photo_key: int) -> str | None:
    async with project_tx(session, project_id):
        return (await photo_reads.pin_image_ids(session, [photo_key])).get(photo_key)
