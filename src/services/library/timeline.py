"""The timeline reads: one bucket's photos page by page, where a date or a photo sits, and a photo's
neighbours in the list it was opened from.

Every read goes through :func:`src.services.library.query.build`. A page holds at most ``MAX_PAGE``
tiles and its total is counted once, on the first page, then carried in the cursor. The neighbours of
a photo are read ``reach`` rows each way, in one statement per direction and segment, on the order's
index: the next ones with the keyset of :mod:`src.db.queries.keyset`, the previous ones one segment
at a time with ``before_segments`` (never an ``ORDER BY`` over a NULL expression), in the order of
the list (a key of ``ORDERS``). A context a
filter describes is a line of :data:`NEIGHBOUR_CONTEXTS`; the search and a track are read by
:mod:`src.services.library.neighbours`.

Each public function opens the bound project's transaction (``project_tx``) on the request session
and builds the library scope once.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import replace as with_fields
from typing import TYPE_CHECKING, Any

from src.config.project_context import project_api_base
from src.db.queries.keyset import before_clause, before_segments, column_label
from src.db.queries.library_filter import (
    capped_count_sql,
    exact_count_sql,
    filter_rule,
    row_sql,
    summary_buckets_sql,
)
from src.db.queries.library_filter.exclusions import hidden_months_sql
from src.db.queries.library_filter.time import bucket_bounds_sql, grouped_buckets_sql
from src.db.repos.library_timeline_reads import all_rows, capped_count, first_mapping, one_value
from src.db.repos.photo_reads import pin_media_kinds, pin_pictures
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import project_tx
from src.domain.colours import index_of
from src.domain.date_words import day_words, month_words, short_month_words
from src.domain.library_filter import UNDATED, UNDATED_BUCKET, parse_bucket
from src.domain.list_totals import COUNT_BUDGET_MS, TOTAL_CAP
from src.domain.wire_ids import WireIdError
from src.schemas.curation.library_organise import (
    LibraryFilter,
    PhotoNeighbours,
    TimelineBucket,
    TimelineBuckets,
    TimelineLocate,
)
from src.services.curation.image_facts import picture_preview_url, picture_thumbnail_url
from src.services.library import list_pages, query
from src.services.privacy.cover_redaction import covers_by_key, picture_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope
    from src.db.queries.keyset import Segment
    from src.db.queries.library_filter.objects import LibraryScope
    from src.db.repos.photo_reads import PictureRef
    from src.domain.library_filter import LibraryFilterSpec
    from src.domain.list_totals import Total
    from src.schemas.curation.library_moment import MomentPhotos
    from src.schemas.curation.library_organise import (
        NeighboursQuery,
        TimelineBucketsQuery,
        TimelineLocateQuery,
        TimelinePhotosQuery,
    )
    from src.services.privacy.redact_boxes import PhotoRedaction


class PhotoNotInLibraryError(LookupError):
    """The photo is not one of the bound library's, or not in the list asked (the route answers 404)."""


def filter_of(model: LibraryFilter) -> LibraryFilterSpec:
    """The library filter fields of a query model that extends ``LibraryFilter``."""
    return query.spec_of(LibraryFilter(**model.model_dump(include=set(LibraryFilter.model_fields))))


async def scope_for(
    session: AsyncSession, project_id: uuid.UUID, f: LibraryFilterSpec
) -> LibraryScope:
    """The library scope a read of ``f`` needs (the class families its ``class_name`` asks, the
    stored rule of its ``smart_album``, the live person of each ``person`` and ``person_any``)."""
    return await query.library_scope(
        session,
        project_id,
        class_names=f.class_name or (),
        smart_albums=() if f.smart_album is None else (f.smart_album,),
        rules=() if f.rule is None else (filter_rule(f.rule),),
        persons=query.persons_of(f),
        points=query.points_of(f),
        typed_text=query.typed_text_of(f),
        reading_check=bool(f.plate_text_to_check),
        expressions=query.expressions_of(f),
    )


def with_defaults(f: LibraryFilterSpec, *, hide_low_quality: bool) -> LibraryFilterSpec:
    """``f`` as the library's timeline reads it: a stack of near-copies shows once (``collapse_stacks``
    left out becomes ``True``) and, while the setting ``hide_low_quality`` is on, only photos at or above
    the blur limit show (``quality`` left out becomes ``ok``). Neither default applies to the trash or
    to the photos of an album or a smart album, and a field the person set is kept. Setting a field
    here is what takes the counts of the list off the stored month summary, so each count is of the
    photos the list holds."""
    if f.visibility == 'trash' or f.album is not None or f.smart_album is not None:
        return f
    return with_fields(
        f,
        collapse_stacks=True if f.collapse_stacks is None else f.collapse_stacks,
        quality='ok' if f.quality is None and hide_low_quality else f.quality,
    )


def defaulted(scope: LibraryScope, f: LibraryFilterSpec) -> LibraryFilterSpec:
    """``f`` with the defaults of the library's setting (:func:`with_defaults`)."""
    return with_defaults(f, hide_low_quality=scope.hide_low_quality)


def _timeline(arg: str | None, f: LibraryFilterSpec, order: str) -> query.ListSpec:
    if arg is not None:
        msg = 'context: timeline takes no id'
        raise ValueError(msg)
    return query.ListSpec(f, order)


def _smart_album(arg: str | None, f: LibraryFilterSpec, order: str) -> query.ListSpec:
    if arg is None:
        msg = 'context: smart_album takes a smart_album_id'
        raise ValueError(msg)
    if f.smart_album not in (None, arg):
        msg = 'context: the filter names another smart album'
        raise ValueError(msg)
    return query.ListSpec(with_fields(f, smart_album=arg), order)


def _colour(arg: str | None, f: LibraryFilterSpec, _order: str) -> query.ListSpec:
    """One colour's list, strongest first: its own order, whatever the grid's ``order``."""
    if arg is None:
        msg = 'context: colour takes a colour name'  # uk-ok: names the colour term
        raise ValueError(msg)
    if f.colour:
        msg = 'context: the filter names a color too'
        raise ValueError(msg)
    return query.ListSpec(f, 'colour', order_key=index_of(arg))


# A list the library filter alone describes (an album, a person, a place, Hidden, a keyword) is the
# ``timeline`` context with that filter, so its neighbours are the photos its grid shows. Only a
# list the filter cannot describe has a context of its own: ``smart_album`` (a stored rule),
# ``colour:<name>`` (one colour by strength), ``search`` (ranked, :mod:`src.services.library.neighbours`)
# and ``track:<id>``.
NEIGHBOUR_CONTEXTS: dict[str, Callable[[str | None, LibraryFilterSpec, str], query.ListSpec]] = {
    'timeline': _timeline,
    'smart_album': _smart_album,
    'colour': _colour,
}


def context_spec(context: str, f: LibraryFilterSpec, order: str = 'taken') -> query.ListSpec:
    """The list a filter-described neighbour context names, in ``order`` (a key of ``ORDERS``).
    Raises ``ValueError`` (400) for an unknown context."""
    name, _, arg = context.partition(':')
    make = NEIGHBOUR_CONTEXTS.get(name)
    if make is None:
        msg = f'context: {context!r} is not one of {", ".join(NEIGHBOUR_CONTEXTS)}'
        raise ValueError(msg)
    return make(arg or None, f, order)


async def timeline_photos(
    session: AsyncSession, project_id: uuid.UUID, q: TimelinePhotosQuery
) -> MomentPhotos:
    """One page of one bucket (``undated`` included), newest first or by ``added``; a video the filter holds
    because of a class or a person in it carries the moment it was found at.

    Raises:
        CursorError: a cursor of another order or list (400).
        FilterNotMovedError, ValueError: a pending field or a malformed value (400).
    """
    buckets = (parse_bucket(q.bucket),)
    async with project_tx(session, project_id):
        asked = filter_of(q)
        scope = await scope_for(session, project_id, asked)
        return await list_pages.moment_page(
            session,
            project_id,
            scope,
            query.ListSpec(defaulted(scope, asked), q.order, buckets),
            asked,
            bucket=q.bucket,
            cursor=q.cursor,
            limit=q.limit,
        )


def bucket_key(taken_local: dt.datetime | None, granularity: str) -> str:
    """The bucket key a wall-clock time falls in at ``granularity``; ``undated`` for none."""
    if taken_local is None:
        return UNDATED
    if granularity == 'year':
        return f'{taken_local.year:04d}'
    if granularity == 'day':
        return taken_local.date().isoformat()
    return f'{taken_local.year:04d}-{taken_local.month:02d}'


async def _own_row(
    session: AsyncSession, built: query.BuiltList, photo_key: int
) -> Mapping[str, Any] | None:
    sql = row_sql(
        [*built.where, 's.photo_key = :own'],
        built.sort,
        reverse=False,
        ordered=False,
        joins=built.joins,
    )
    return await first_mapping(session, sql, {**built.params, 'own': photo_key})


async def photo_key(session: AsyncSession, project_id: uuid.UUID, image_id: str) -> int:
    """The key of a photo of the library by its wire id.

    Raises:
        PhotoNotInLibraryError: a malformed id, or a photo of no such library (404).
    """
    try:
        found = await photo_keys_by_image_id(session, project_id, [image_id])
    except WireIdError as exc:
        raise PhotoNotInLibraryError(image_id) from exc
    if not found:
        raise PhotoNotInLibraryError(image_id)
    return next(iter(found.values()))


def _values(sort_len: int, row: Mapping[str, Any]) -> list[Any]:
    return [row[column_label(i)] for i in range(sort_len)]


async def _target(
    session: AsyncSession, scope: FilterScope, f: LibraryFilterSpec, q: TimelineLocateQuery
) -> tuple[str, list[Any]]:
    """The bucket key of the date or photo and the sort values the bucket's count runs before."""
    if q.image_id is not None:
        whole = query.build(scope, query.ListSpec(f))
        own = await _own_row(
            session, whole, await photo_key(session, query.project_of(scope), q.image_id)
        )
        if own is None:
            raise PhotoNotInLibraryError(q.image_id)
        values = _values(len(whole.sort.keys), own)
        return bucket_key(values[0], q.granularity), values
    if q.date is None:
        msg = 'give exactly one of date or image_id'
        raise ValueError(msg)
    try:
        day = dt.date.fromisoformat(q.date[:10])
    except ValueError as exc:
        msg = f'date: {q.date!r} is not an ISO date'
        raise ValueError(msg) from exc
    # the photos of the bucket newer than the whole day sort before it (taken order, newest first)
    after_day = dt.datetime.combine(day + dt.timedelta(days=1), dt.time())
    return bucket_key(dt.datetime.combine(day, dt.time()), q.granularity), [after_day, 0]


async def locate(
    session: AsyncSession, project_id: uuid.UUID, q: TimelineLocateQuery
) -> TimelineLocate:
    """The bucket of a date or a photo and its index inside the bucket: how many photos of the bucket
    sort before it (``before_clause`` within the bucket).

    Raises:
        PhotoNotInLibraryError: the photo is not in the library or not in this list (404).
        FilterNotMovedError, ValueError: a pending field or a malformed value (400).
    """
    f = filter_of(q)
    async with project_tx(session, project_id):
        scope = await scope_for(session, project_id, f)
        key, values = await _target(session, scope, f, q)
        listed = defaulted(scope, f)
        bucket = query.build(scope, query.ListSpec(listed, buckets=(parse_bucket(key),)))
        before = before_clause(bucket.sort, values)
        sql = exact_count_sql([*bucket.where, before.sql])
        index = await one_value(session, sql, {**bucket.params, **before.params})
    return TimelineLocate(bucket=key, index=int(index))


async def _before(
    session: AsyncSession, built: query.BuiltList, values: Sequence[Any], reach: int
) -> list[int]:
    """Up to ``reach`` photo keys before the row holding ``values``, nearest first: each segment is
    read backwards with ``LIMIT`` on the order's index, the dated one after the undated."""
    keys: list[int] = []
    for seg, keyset in before_segments(built.sort, values):
        if seg not in built.segments:
            continue
        sql = row_sql(
            [*built.where, keyset.sql],
            built.sort,
            reverse=True,
            limit_param='reach',
            joins=built.joins,
        )
        params = {**built.params, **keyset.params, 'reach': reach - len(keys)}
        keys.extend(int(r[0]) for r in await all_rows(session, sql, params))
        if len(keys) >= reach:
            break
    return keys


async def _position(
    session: AsyncSession, built: query.BuiltList, values: Sequence[Any]
) -> int | None:
    before = before_clause(built.sort, values)
    counted = capped_count_sql([*built.where, before.sql], cap_param='cap_plus', joins=built.joins)
    n = await capped_count(
        session,
        counted,
        {**built.params, **before.params, 'cap_plus': TOTAL_CAP + 1},
        COUNT_BUDGET_MS,
    )
    return None if n is None else min(int(n), TOTAL_CAP)


async def neighbours(
    session: AsyncSession,
    project_id: uuid.UUID,
    image_id: str,
    q: NeighboursQuery,
    listed: query.ListSpec | None = None,
) -> PhotoNeighbours:
    """The ``q.reach`` photos before and after ``image_id`` in its context (nearest first), its
    position (counted before it to ``TOTAL_CAP`` inside the budget; null when the count ran over) and
    the context's total by the totals rule. A photo of the library that the context leaves out has
    no position and no neighbours. ``listed`` is the list of a context that had to be read first
    (an album's); any other is named by ``q.context``.

    Raises:
        PhotoNotInLibraryError: the photo is not in the library (404).
        ValueError, FilterNotMovedError: an unknown context or a pending field (400).
    """
    f = filter_of(q)
    spec = listed or context_spec(q.context, f, q.order)
    async with project_tx(session, project_id):
        scope = await scope_for(session, project_id, spec.filter)
        if q.context.partition(':')[0] in ('timeline', 'colour'):
            spec = with_fields(spec, filter=defaulted(scope, spec.filter))
        built = query.build(scope, spec)
        own_key = await photo_key(session, project_id, image_id)
        total = await query.count(session, scope, spec)
        own = await _own_row(session, built, own_key)
        if own is None:
            return PhotoNeighbours(before=[], after=[], position=None, **total.as_wire())
        values = _values(len(built.sort.keys), own)
        nullable = built.sort.nullable_index
        seg: Segment = 'n' if nullable is not None and values[nullable] is None else 'v'
        rows = await query.walk_rows(session, built, (seg, values), q.reach)
        after_keys = [int(r['photo_key']) for r in rows]
        before_keys = await _before(session, built, values, q.reach)
        position = await _position(session, built, values)
        pictures = await pin_pictures(session, [*before_keys, *after_keys])
        kinds = await pin_media_kinds(session, [*before_keys, *after_keys])
        redactions = await covers_by_key(session, project_id, [*before_keys, *after_keys])
    return neighbours_answer(before_keys, after_keys, pictures, kinds, redactions, position, total)


def neighbours_answer(
    before_keys: Sequence[int],
    after_keys: Sequence[int],
    pictures: Mapping[int, PictureRef],
    kinds: Mapping[int, str],
    redactions: Mapping[int, PhotoRedaction],
    position: int | None,
    total: Total,
) -> PhotoNeighbours:
    """The neighbours answer of two lists of photo keys: each side's ids, kinds, thumbnail urls
    and preview urls (with the content cache key) and what is drawn over each thumbnail, nearest first."""
    prefix = project_api_base()

    def urls(keys: Sequence[int]) -> list[str]:
        return [picture_thumbnail_url(prefix, pictures[k]) for k in keys]

    def previews(keys: Sequence[int]) -> list[str]:
        return [picture_preview_url(prefix, pictures[k]) for k in keys]

    return PhotoNeighbours(
        before=[pictures[k].image_id for k in before_keys],
        after=[pictures[k].image_id for k in after_keys],
        before_kinds=[kinds[k] for k in before_keys],
        after_kinds=[kinds[k] for k in after_keys],
        before_thumbnail_urls=urls(before_keys),
        after_thumbnail_urls=urls(after_keys),
        before_preview_urls=previews(before_keys),
        after_preview_urls=previews(after_keys),
        before_redactions=[picture_of(redactions[k]) for k in before_keys],
        after_redactions=[picture_of(redactions[k]) for k in after_keys],
        position=position,
        **total.as_wire(),
    )


_REVISION_BITS = 53


def bucket_label(key: str) -> str:
    """The served label of a bucket key: ``2019``, ``June 2019``, ``June 14, 2019`` or ``No date``."""
    if key == UNDATED:
        return 'No date'
    year = key[:4]
    if len(key) == 4:
        return year
    month = int(key[5:7])
    if len(key) == 7:
        return month_words(int(year), month)
    return day_words(dt.date(int(year), month, int(key[8:10])))


def bucket_short_label(key: str) -> str:
    """The short label a scrubber mark can carry: ``2019``, ``Jun``, ``Jun 14`` or ``No date``."""
    if key == UNDATED:
        return 'No date'
    if len(key) == 4:
        return key
    short = short_month_words(int(key[5:7]))
    return short if len(key) == 7 else f'{short} {int(key[8:10])}'


def bucket_noun(media_kind: str | None) -> str:
    """The singular word a bucket's count counts: ``video`` for a videos list, else ``photo``."""
    return 'video' if media_kind == 'video' else 'photo'


def buckets_revision(served: Sequence[tuple[str, int]]) -> int:
    """The first 53 bits of a BLAKE2b hash of the served ``(key, count)`` list: it changes exactly
    when a bucket count changes, and fits a JavaScript number."""
    digest = hashlib.blake2b(json.dumps(list(served)).encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'big') >> (64 - _REVISION_BITS)


def _local(value: dt.datetime | None) -> str | None:
    return None if value is None else value.isoformat()


# one dated bucket: (start of the bucket, count, first taken_local, last taken_local)
_Row = tuple[dt.datetime, int, dt.datetime | None, dt.datetime | None]


async def _summary_rows(
    session: AsyncSession,
    project_id: uuid.UUID,
    built: query.BuiltList,
    vis: Sequence[int],
    granularity: str,
    left_out: Mapping[dt.date, int],
) -> tuple[list[_Row], int]:
    """The dated buckets and the undated count from ``sum_timeline_now``, less the photos a view
    takes out of each month (``left_out``, by the month's first day; ``UNDATED_BUCKET`` for the
    photos with no date); the first and last time of each non-empty bucket by two index probes in
    one statement."""
    found = await all_rows(
        session, summary_buckets_sql('sum_vis'), {'sum_project': project_id, 'sum_vis': list(vis)}
    )
    counts: dict[dt.datetime, int] = {}
    undated = 0
    for bucket, n in found:
        left = int(n) - left_out.get(bucket, 0)
        if bucket == UNDATED_BUCKET:
            undated = max(left, 0)
            continue
        if left <= 0:
            continue
        start = dt.datetime.combine(
            dt.date(bucket.year, 1 if granularity == 'year' else bucket.month, 1), dt.time()
        )
        counts[start] = counts.get(start, 0) + left
    if not counts:
        return [], undated
    bounds = await all_rows(
        session,
        bucket_bounds_sql(built.where, granularity, starts_param='starts'),
        {**built.params, 'starts': sorted(counts)},
    )
    by_start = {r[0]: (r[1], r[2]) for r in bounds}
    rows = [(start, n, *by_start.get(start, (None, None))) for start, n in counts.items()]
    return rows, undated


async def _grouped_rows(
    session: AsyncSession, built: query.BuiltList, granularity: str
) -> tuple[list[_Row], int]:
    found = await all_rows(
        session, grouped_buckets_sql(built.where, granularity), dict(built.params)
    )
    rows: list[_Row] = []
    undated = 0
    for bucket, n, first, last in found:
        if bucket is None:
            undated = int(n)
        else:
            rows.append((bucket, int(n), first, last))
    return rows, undated


async def timeline_buckets(
    session: AsyncSession, project_id: uuid.UUID, q: TimelineBucketsQuery
) -> TimelineBuckets:
    """The buckets of the timeline, newest first, with ``undated`` last when it holds a photo.

    A filter that is a visibility list only reads the month summary (exact; ``year`` sums its
    months), less per month the photos a view of hide rules takes out (``query.hidden_of``: read at a
    cost that follows the hidden photos, not the library); any other filter, and ``day``, groups the
    photos the builder keeps in one statement.

    Raises:
        FilterNotMovedError, ValueError: a pending field or a malformed value (400).
    """
    async with project_tx(session, project_id):
        asked = filter_of(q)
        scope = await scope_for(session, project_id, asked)
        spec = query.ListSpec(defaulted(scope, asked))
        built = query.build(scope, spec)
        vis = query.summary_vis_of(scope, spec)
        day = q.granularity == 'day'
        hidden = None if vis is not None or day else query.hidden_of(scope, spec)
        left_out: dict[dt.date, int] = {}
        if hidden is not None:
            vis = hidden.vis
            found = await all_rows(
                session, hidden_months_sql(hidden.candidates, hidden.where), dict(hidden.params)
            )
            left_out = {bucket: int(n) for bucket, n in found}
        if vis is not None and not day:
            rows, undated = await _summary_rows(
                session, project_id, built, vis, q.granularity, left_out
            )
        else:
            rows, undated = await _grouped_rows(session, built, q.granularity)
    noun = bucket_noun(q.media_kind)
    buckets = [
        TimelineBucket(
            key=(key := bucket_key(start, q.granularity)),
            label=bucket_label(key),
            short_label=bucket_short_label(key),
            noun=noun,
            count=n,
            first_taken_local=_local(first),
            last_taken_local=_local(last),
        )
        for start, n, first, last in sorted(rows, key=lambda r: r[0], reverse=True)
    ]
    if undated:
        buckets.append(
            TimelineBucket(
                key=UNDATED,
                label=bucket_label(UNDATED),
                short_label=bucket_short_label(UNDATED),
                noun=noun,
                count=undated,
                first_taken_local=None,
                last_taken_local=None,
            )
        )
    return TimelineBuckets(
        granularity=q.granularity,
        buckets=buckets,
        undated_count=undated,
        total=sum(b.count for b in buckets),
        revision=buckets_revision([(b.key, b.count) for b in buckets]),
    )


__all__ = [
    'NEIGHBOUR_CONTEXTS',
    'PhotoNotInLibraryError',
    'bucket_key',
    'bucket_label',
    'bucket_noun',
    'bucket_short_label',
    'buckets_revision',
    'context_spec',
    'defaulted',
    'filter_of',
    'locate',
    'neighbours',
    'photo_key',
    'scope_for',
    'timeline_buckets',
    'timeline_photos',
]
