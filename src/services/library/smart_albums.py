"""Saved rules: the served rule schema, smart albums and saved searches, and the preview of a rule.

The rule fields are the rows the families of :mod:`src.db.queries.library_filter` serve
(``rule_fields``); a rule is checked against them by :func:`src.domain.library_rules.validate_rule`
before it is stored or run, and :func:`check_rule` turns a fault into ``422 rule_invalid`` with its
JSON path.

Rows of ``smart_albums`` are written only here (INTERFACE section 4: not claims, no undo; a delete
asks once in the screen). A smart album is evaluated in the default list (archived, hidden and
trashed photos left out). The count, its cap and the cover of every smart album of a page come from
ONE statement (``smart_album_page_sql``) read inside :data:`SMART_ALBUM_PAGE_BUDGET_MS`; when it runs
over, every row of the page answers ``count_unknown`` with no cover. An album whose rule names a
landmark the loaded set lacks is left out of that statement and served with its ``broken_reason``.
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

from src.config.project_context import project_api_base
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import (
    ORDERS,
    calendar as calendar_filter,
    calendar_page_sql,
    calendar_page_test,
    rule_fields,
    smart_album_page_sql,
)
from src.db.queries.library_filter.calendar import ALBUM_EVENT_FIELD
from src.db.queries.library_filter.collections import (
    SMART_ALBUM_SQL,
    SMART_ALBUM_UPDATE_SQL,
    smart_albums_page_sql,
)
from src.db.queries.library_filter.exclusions import ExclusionSql, rules_of
from src.db.repos import (
    calendar_albums as calendar_albums_repo,
    library_calendar as calendar_repo,
    library_smart_albums as smart_albums_repo,
)
from src.db.repos.photo_reads import pin_pictures
from src.db.session import project_tx
from src.domain import rule_presets as presets_domain
from src.domain.calendar_words import PRIVATE_SUMMARY, PRIVATE_VISIBILITIES
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_rules import (
    MAX_CONDITIONS,
    MAX_DEPTH,
    MEANING_FIELD,
    MEANING_LIKE,
    MEANING_MATCHES,
    RULE_VERSION,
    conditions_of_filter,
    holds_meaning,
    validate_rule,
)
from src.domain.library_visibility import show_less_test
from src.domain.list_totals import TOTAL_CAP
from src.domain.points_of_interest import LandmarkNotLoadedError
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_organise import DEFAULT_PAGE, PhotoTile
from src.schemas.curation.library_rules import (
    LibraryRule,
    RuleFieldSpec,
    RulePreset,
    RulePresets,
    RulePreview,
    RuleSchema,
    SmartAlbum,
    SmartAlbums,
    SmartAlbumWrite,
)
from src.services.curation.image_facts import picture_thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import query, rule_holidays, search, timeline
from src.services.library.calendar.events import entry_row
from src.services.library.tiles import tiles_for
from src.services.privacy.cover_redaction import cover_of, covers_by_key, served
from src.services.rejections import rejection


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter.objects import LibraryScope
    from src.schemas.curation.library_calendar import CalendarEventRow
    from src.schemas.curation.library_moment import MomentPhotos
    from src.schemas.curation.library_organise import PageQuery, TimelinePhotosQuery
    from src.schemas.curation.library_rules import RulePreviewRequest, SearchSaveRequest

SMART_ALBUM_PAGE_BUDGET_MS = 300
"""The budget of a page's counts and covers: the preview's budget at 500,000 photos."""
RULE_STORED_VERSION = 1
"""``smart_albums.rule_version`` of a ``library_rule/1`` rule."""
_SORT_ID = 'smart_albums'


class SmartAlbumNotFoundError(LookupError):
    """No smart album of the bound library has this id (the route answers 404)."""


def rule_schema() -> RuleSchema:
    """The fields of ``library_rule/1`` the bound library serves, their operators and editors, where
    the choices of each value come from (the facet of the same name), and the limits. A meaning search
    is not among them: only ``POST {L}/search/save`` makes one, so a rule builder never offers it."""
    library = f'{project_api_base()}/library'
    return RuleSchema(
        version=RULE_VERSION,
        fields=[
            RuleFieldSpec(
                field=row.field,
                label=row.label,
                value_kind=row.value_kind,
                operators=list(row.operators),
                value_source_url=f'{library}/facets?fields={row.field}' if row.facet else None,
            )
            for row in rule_fields().values()
            if not row.semantic
        ],
        max_depth=MAX_DEPTH,
        max_conditions=MAX_CONDITIONS,
    )


def rule_presets() -> RulePresets:
    """The ready-made rules the bound library can run: a preset whose field the served schema lacks is
    left out. Saving one is the smart album's create route."""
    return RulePresets(
        presets=[
            RulePreset(
                preset_id=p.preset_id,
                title=p.title,
                help=p.help,
                rule=LibraryRule.model_validate(p.rule),
            )
            for p in presets_domain.served(rule_fields())
        ]
    )


def check_rule(rule: LibraryRule, kind: str) -> dict[str, Any]:
    """The plain form of ``rule`` once it follows the served schema for a row of ``kind``. A rule of kind
    ``calendar_album`` may also say ``during`` of a calendar entry; any other kind refuses it as an operator
    the field does not have.

    Raises:
        RuleError: the first fault with its JSON path (``422 rule_invalid``).
    """
    plain: dict[str, Any] = rule.model_dump(mode='json')
    fields = rule_fields()
    if kind == 'calendar_album':
        fields = {**fields, ALBUM_EVENT_FIELD.field: ALBUM_EVENT_FIELD}
    validate_rule(plain, fields, kind=kind)
    return plain


def _id(smart_album_id: str) -> str:
    if parse_dashed(smart_album_id) is None:
        raise SmartAlbumNotFoundError(smart_album_id)
    return smart_album_id


async def counted(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[Mapping[str, Any]]
) -> list[SmartAlbum]:
    """The wire rows of ``rows`` with their counts and covers, read in one statement. An album of a
    calendar entry is counted through its own test (the created-output rules and the person's adds and
    removals), every other album through its stored rule. An album that names a lost landmark has
    ``broken_reason``, ``count_unknown`` and no cover."""
    if not rows:
        return []
    calendar_ids = [str(r['smart_album_id']) for r in rows if r['kind'] == 'calendar_album']
    scope = await query.library_scope(
        session,
        project_id,
        rules=[r['rule'] for r in rows if r['kind'] != 'calendar_album'],
        smart_albums=calendar_ids,
    )
    broken: dict[int, str] = {}
    sql, params = page_statement(scope, rows, broken)
    found = (
        await smart_albums_repo.page_counts(session, sql, params, SMART_ALBUM_PAGE_BUDGET_MS)
        if sql
        else []
    )
    by_row = {} if found is None else {int(r[0]): (int(r[1]), r[2]) for r in found}
    covers = await pin_pictures(session, [c for _n, c in by_row.values() if c is not None])
    redactions = await covers_by_key(session, project_id, covers)
    events, private = await _entries_of(session, project_id, rows)
    overrides = await calendar_albums_repo.override_counts(
        session, [int(r['smart_album_key']) for r in rows if r['kind'] == 'calendar_album']
    )
    prefix = project_api_base()
    out = []
    for i, row in enumerate(rows):
        n, cover = by_row.get(i, (0, None))
        added, removed = overrides.get(int(row['smart_album_key']), (0, 0))
        out.append(
            SmartAlbum(
                smart_album_id=str(row['smart_album_id']),
                title=PRIVATE_SUMMARY if row['calendar_event_key'] in private else row['title'],
                kind=row['kind'],
                rule=LibraryRule.model_validate(row['rule']),
                pinned=row['pinned'],
                count=min(n, TOTAL_CAP),
                count_capped=n > TOTAL_CAP,
                count_unknown=found is None or i in broken or _is_search(row),
                broken_reason=broken.get(i),
                cover_url=None if cover is None else picture_thumbnail_url(prefix, covers[cover]),
                revision=int(row['revision']),
                state=row['state'],
                mode=row['mode'],
                calendar_event=events.get(row['calendar_event_key']),
                n_added=added,
                n_removed=removed,
                **served(cover_of(redactions, cover)),
            )
        )
    return out


def _is_search(row: Mapping[str, Any]) -> bool:
    """A stored rule that holds a meaning search: it is opened from search and has no count here."""
    return row['kind'] != 'calendar_album' and holds_meaning(row['rule'])


def page_statement(
    scope: LibraryScope,
    rows: Sequence[Mapping[str, Any]],
    broken: dict[int, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """The statement that counts and covers every album of ``rows`` (rows ``(i, n, cover)``, ``i`` the place in
    ``rows``) and its values. The calendar albums whose rule is one ``during`` are one correlated statement
    planned once (:func:`calendar_page_sql`); every other album is an arm of a ``UNION ALL``. A saved search
    that holds a meaning search is ranked by the search route, not counted here; the statement is empty when
    nothing on the page is counted. An album that names a lost landmark gets no arm: its sentence goes into
    ``broken`` under its place in ``rows``; with no ``broken`` the error is raised."""
    params: dict[str, Any] = {'cap_plus': TOTAL_CAP + 1}
    lessening = Binder(prefix='sl')
    less = show_less_test(rules_of(scope), ExclusionSql(scope, lessening))
    params.update(lessening.params)
    windows = _windows_of(scope, rows)
    parts: list[str] = []
    if windows:
        parts.append(_window_sql(scope, rows, windows, less, params))
    arms = [i for i in range(len(rows)) if i not in windows and not _is_search(rows[i])]
    branches: list[tuple[str, ...]] = []
    counted_rows: list[int] = []
    if arms:
        for i in arms:
            row = rows[i]
            spec = (
                query.ListSpec(LibraryFilterSpec(smart_album=str(row['smart_album_id'])))
                if row['kind'] == 'calendar_album'
                else query.ListSpec(LibraryFilterSpec(), rule=row['rule'])
            )
            try:
                built = query.build(scope, spec, prefix=f'sa{i}p')
            except LandmarkNotLoadedError as exc:
                if broken is None:
                    raise
                broken[i] = str(exc)
                continue
            counted_rows.append(i)
            branches.append(built.where)
            params.update(built.params)
    if branches:
        parts.append(
            smart_album_page_sql(
                branches,
                ORDERS['taken'].sort,
                cap_param='cap_plus',
                lessened=[
                    less if rows[i]['kind'] == 'calendar_album' else None for i in counted_rows
                ],
                rows=counted_rows,
            )
        )
    return ' UNION ALL '.join(parts), params


def _windows_of(
    scope: LibraryScope, rows: Sequence[Mapping[str, Any]]
) -> dict[int, tuple[dt.datetime, dt.datetime]]:
    """The window of each row of ``rows`` that is a calendar album whose whole rule is one ``during`` (by its
    place in ``rows``): a page counts those from one correlated statement. Every other album is an arm of a
    ``UNION ALL``."""
    found: dict[int, tuple[dt.datetime, dt.datetime]] = {}
    meanings: set[bool] = set()
    for i, row in enumerate(rows):
        album = scope.calendar_albums.get(str(row['smart_album_id']))
        window = (
            None
            if row['kind'] != 'calendar_album' or album is None or album.candidates
            else calendar_filter.single_window(row['rule'], album.windows)
        )
        if window is not None and album is not None:
            found[i] = window
            meanings.add(album.meanings_on)
    return found if len(meanings) == 1 else {}


def _window_sql(
    scope: LibraryScope,
    rows: Sequence[Mapping[str, Any]],
    windows: Mapping[int, tuple[dt.datetime, dt.datetime]],
    less: str | None,
    params: dict[str, Any],
) -> str:
    """The count and cover of the albums of ``windows`` (:func:`calendar_page_sql`); its values go into
    ``params``."""
    first = rows[next(iter(windows))]
    album = scope.calendar_albums[str(first['smart_album_id'])]
    b = Binder(prefix='cw')
    base = query.build(scope, query.ListSpec(LibraryFilterSpec()), prefix='cb')
    test = calendar_page_test(album, scope, b)
    params.update(base.params)
    params.update(b.params)
    order = sorted(windows)
    params.update(
        cal_idx=order,
        cal_lo=[windows[i][0] for i in order],
        cal_hi=[windows[i][1] for i in order],
        cal_key=[int(rows[i]['smart_album_key']) for i in order],
    )
    return calendar_page_sql(
        base.where, test, ORDERS['taken'].sort, cap_param='cap_plus', less=less
    )


async def _entries_of(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[Mapping[str, Any]]
) -> tuple[dict[int, CalendarEventRow], set[int]]:
    """The entry each calendar album of ``rows`` follows, as the calendar's list serves it, in one read
    (an entry of a calendar that is switched off, or one that is gone, is left out), and the keys of those
    entries that are private now: their albums are served under the private title."""
    keys = [int(r['calendar_event_key']) for r in rows if r['calendar_event_key'] is not None]
    found = await calendar_repo.entries_by_keys(session, project_id, keys)
    private = {key for key, entry in found.items() if entry.visibility in PRIVATE_VISIBILITIES}
    return {key: entry_row(entry) for key, entry in found.items()}, private


def _after(cursor: str | None) -> str | None:
    if cursor is None:
        return None
    values = decode_cursor(cursor, sort_id=_SORT_ID)
    if len(values) != 1:
        return None
    if parse_dashed(str(values[0])) is None:
        msg = 'cursor is not one this list served'
        raise CursorError(msg)
    return str(values[0])


async def list_smart_albums(
    session: AsyncSession, project_id: uuid.UUID, q: PageQuery
) -> SmartAlbums:
    """One page of the smart albums and saved searches, oldest first, with their counts and covers.

    Raises:
        CursorError: a cursor this list did not serve (400).
    """
    after = _after(q.cursor)
    params: dict[str, Any] = {'project': project_id, 'lim': q.limit + 1, 'after': after}
    async with project_tx(session, project_id):
        rows = await smart_albums_repo.album_page(
            session, smart_albums_page_sql(after=after is not None), params
        )
        total = await smart_albums_repo.album_total(session, project_id)
        kept = rows[: q.limit]
        albums = await counted(session, project_id, kept)
    more = len(rows) > q.limit
    return SmartAlbums(
        smart_albums=albums,
        next_cursor=encode_cursor(_SORT_ID, [str(kept[-1]['smart_album_id'])]) if more else None,
        total=int(total),
    )


async def _one(
    session: AsyncSession, project_id: uuid.UUID, sql: str, params: Mapping[str, Any]
) -> SmartAlbum:
    found = await smart_albums_repo.album_row(session, sql, project_id, params)
    if found is None:
        raise SmartAlbumNotFoundError(params['smart_album_id'])
    return (await counted(session, project_id, [dict(found)]))[0]


async def answer_of(
    session: AsyncSession, project_id: uuid.UUID, smart_album_id: uuid.UUID
) -> SmartAlbum:
    """One smart album with its count and cover, read inside the caller's ``project_tx``. Raises
    :class:`SmartAlbumNotFoundError`."""
    return await _one(session, project_id, SMART_ALBUM_SQL, {'smart_album_id': str(smart_album_id)})


async def get_smart_album(
    session: AsyncSession, project_id: uuid.UUID, smart_album_id: str
) -> SmartAlbum:
    """One smart album with its count and cover. Raises :class:`SmartAlbumNotFoundError`."""
    params = {'smart_album_id': _id(smart_album_id)}
    async with project_tx(session, project_id):
        return await _one(session, project_id, SMART_ALBUM_SQL, params)


async def checked_rule(
    session: AsyncSession, project_id: uuid.UUID, rule: LibraryRule, kind: str
) -> dict[str, Any]:
    """:func:`check_rule`, then the rule's holiday names worked out for the library's country.

    Raises:
        RuleError: the first fault of the schema (422 ``rule_invalid``).
        RequestRejectedError: a holiday the library cannot name (422).
    """
    plain = check_rule(rule, kind)
    async with project_tx(session, project_id):
        return await rule_holidays.work_out(session, project_id, plain)


def _write_params(body: SmartAlbumWrite, rule: dict[str, Any]) -> dict[str, Any]:
    return {
        'title': body.title,
        'kind': body.kind,
        'rule': json.dumps(rule),
        'rule_version': RULE_STORED_VERSION,
        'pinned': body.pinned,
    }


def _storable(album: SmartAlbum) -> SmartAlbum:
    """``album`` as just written; a broken one is refused, which rolls the write back."""
    if album.broken_reason is not None:
        raise LandmarkNotLoadedError(album.broken_reason)
    return album


async def create_smart_album(
    session: AsyncSession, project_id: uuid.UUID, body: SmartAlbumWrite
) -> SmartAlbum:
    """Store a new smart album or saved search (revision 1).

    Raises:
        RuleError: the rule does not follow the served schema (422 ``rule_invalid``).
        LandmarkNotLoadedError: the rule names a lost landmark (400).
    """
    params = _write_params(body, await checked_rule(session, project_id, body.rule, body.kind))
    async with project_tx(session, project_id):
        found = await smart_albums_repo.insert_album(session, project_id, params)
        return _storable((await counted(session, project_id, [dict(found)]))[0])


async def save_smart_album(
    session: AsyncSession, project_id: uuid.UUID, smart_album_id: str, body: SmartAlbumWrite
) -> SmartAlbum:
    """Replace a smart album's title, kind, rule and pin (its revision goes up by one).

    Raises:
        SmartAlbumNotFoundError: no such smart album (404).
        RuleError: the rule does not follow the served schema (422 ``rule_invalid``).
        LandmarkNotLoadedError: the rule names a lost landmark (400).
    """
    rule = await checked_rule(session, project_id, body.rule, body.kind)
    params = {**_write_params(body, rule), 'smart_album_id': _id(smart_album_id)}
    async with project_tx(session, project_id):
        return _storable(await _one(session, project_id, SMART_ALBUM_UPDATE_SQL, params))


async def delete_smart_album(
    session: AsyncSession, project_id: uuid.UUID, smart_album_id: str
) -> None:
    """Delete a smart album (no undo). Raises :class:`SmartAlbumNotFoundError`."""
    params = {'project': project_id, 'smart_album_id': _id(smart_album_id)}
    async with project_tx(session, project_id):
        gone = await smart_albums_repo.delete_album(session, params)
    if gone is None:
        raise SmartAlbumNotFoundError(smart_album_id)


async def smart_album_photos(
    session: AsyncSession, project_id: uuid.UUID, smart_album_id: str, q: TimelinePhotosQuery
) -> MomentPhotos:
    """One page of a bucket of the photos a smart album keeps: the timeline read with its
    ``smart_album`` filter (an unknown smart album keeps no photo); a video its rule keeps for a class or a
    person carries the moment it was found at.

    Raises:
        ValueError: the filter names another smart album (400).
    """
    if q.smart_album not in (None, smart_album_id):
        msg = 'smart_album: the path names the smart album'
        raise ValueError(msg)
    narrowed = q.model_copy(update={'smart_album': smart_album_id})
    return await timeline.timeline_photos(session, project_id, narrowed)


async def preview_rule(
    session: AsyncSession,
    project_id: uuid.UUID,
    body: RulePreviewRequest,
    encoder: search.TextEncoder,
) -> RulePreview:
    """The count (by the totals rule) and the first page of photos of an unsaved rule. A rule that holds a
    meaning search is previewed by the search route's own list (its count is the search's).

    Raises:
        RuleError: the rule does not follow the served schema (422 ``rule_invalid``).
    """
    rule = await checked_rule(session, project_id, body.rule, 'saved_search')
    if holds_meaning(rule):
        found = await search.preview_saved(session, project_id, rule, encoder)
        return RulePreview(
            count=found.total,
            count_capped=found.total_capped,
            count_unknown=found.total_unknown,
            photos=[PhotoTile(**t.model_dump(exclude={'score', 'moment'})) for t in found.photos],
        )
    spec = query.ListSpec(LibraryFilterSpec(), rule=rule)
    async with project_tx(session, project_id):
        scope = await query.library_scope(session, project_id, rules=[rule])
        total = await query.count(session, scope, spec)
        page = await query.page_keys(session, scope, spec, cursor=None, limit=DEFAULT_PAGE)
        photos = await tiles_for(session, scope, page.photo_keys)
    return RulePreview(
        count=total.n, count_capped=total.capped, count_unknown=total.unknown, photos=photos
    )


async def save_search(
    session: AsyncSession, project_id: uuid.UUID, body: SearchSaveRequest
) -> SmartAlbum:
    """Keep a search: its filter as the conditions of a rule and, when it had typed words or an example
    photo, its ``meaning`` (``matches`` the words, ``like_photo`` the example's wire id); that is a
    ``saved_search``. A search with neither is saved as a plain smart album. The search itself runs again
    on open, on the library's encoder of that day.

    Raises:
        ValueError: both words and an example photo, nothing to keep, or a filter term the grammar
            cannot say (400).
        RuleError: the rule does not follow the served schema (422 ``rule_invalid``).
        RequestRejectedError: the example photo is not in this library (404).
    """
    words = None if body.q is None or not body.q.strip() else body.q.strip()
    if words is not None and body.example_image_id is not None:
        msg = 'give q or example_image_id, not both'
        raise ValueError(msg)
    kept = [] if body.filter is None else conditions_of_filter(query.spec_of(body.filter))
    if words is not None:
        kept.append({'field': MEANING_FIELD, 'op': MEANING_MATCHES, 'value': words})
    if body.example_image_id is not None:
        async with project_tx(session, project_id):
            if not await search.photo_present(session, project_id, body.example_image_id):
                raise rejection(
                    404, 'not_found', f'photo {body.example_image_id!r} is not in this library'
                )
        kept.append({'field': MEANING_FIELD, 'op': MEANING_LIKE, 'value': body.example_image_id})
    if not kept:
        msg = 'nothing to save: give words, an example photo or a filter term'
        raise ValueError(msg)
    is_search = words is not None or body.example_image_id is not None
    write = SmartAlbumWrite(
        title=body.title,
        kind='saved_search' if is_search else 'smart_album',
        rule=LibraryRule.model_validate({'match': 'all', 'rules': kept}),
    )
    return await create_smart_album(session, project_id, write)


__all__ = [
    'RULE_STORED_VERSION',
    'SMART_ALBUM_PAGE_BUDGET_MS',
    'SmartAlbumNotFoundError',
    'answer_of',
    'check_rule',
    'counted',
    'create_smart_album',
    'delete_smart_album',
    'get_smart_album',
    'list_smart_albums',
    'preview_rule',
    'rule_presets',
    'rule_schema',
    'save_search',
    'save_smart_album',
    'smart_album_photos',
]
