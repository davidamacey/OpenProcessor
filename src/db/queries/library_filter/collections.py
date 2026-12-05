"""The collections family: albums and keywords a photo belongs to (``membership_state``), and the
statements of the stored smart albums whose rules a filter inlines.

Each test is an ``EXISTS`` probe of the photo's memberships on ``ix_membership_state_subject``
``(project_id, subject_kind, subject_key)``, so it is TRUE or FALSE, never NULL. An album id is
turned into its key once per statement by an uncorrelated subquery on ``uq_entities_entity_id`` (an
InitPlan, evaluated once). A keyword path matches the keyword and every keyword below it
(``entity_state.path`` is the parent's path, ``/``, the name).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.library_rules_schema import FacetSpec, RuleFieldSpecRow
from src.domain.wire_ids import parse_dashed, parse_dashed_set


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'album', 'not_in_album', 'keyword'})
# the stored rule of a smart album is compiled by the registry (``smart_album_clause``)
RULE_FIELDS = (
    RuleFieldSpecRow(
        'keyword',
        'Keywords',
        'string_list',
        ('contains_any', 'contains_all', 'contains_none'),
        facet=True,
    ),
    RuleFieldSpecRow('album', 'Albums', 'string_list', ('in',)),
    RuleFieldSpecRow('not_in_album', 'In no album', 'bool', ('is',)),
    RuleFieldSpecRow('has_keyword', 'Has a keyword', 'bool', ('is',)),
)

# a photo's keywords (one membership per keyword and photo), valued by the path the filter takes
FACETS = {
    'keyword': FacetSpec(
        'es.path',
        'es.path',
        "JOIN membership_state m ON m.project_id = s.project_id AND m.subject_kind = 'photo' "
        'AND m.subject_key = s.photo_key JOIN entity_state es ON es.entity_key = m.entity_key '
        'AND es.project_id = s.project_id',
        "es.kind = 'keyword' AND es.path IS NOT NULL",
    )
}

_MEMBER = (
    'SELECT 1 FROM membership_state m{join} WHERE m.project_id = s.project_id '
    "AND m.subject_kind = 'photo' AND m.subject_key = s.photo_key AND {test}"
)


def _exists(test: str, join: str = '') -> str:
    return f'EXISTS ({_MEMBER.format(join=join, test=test)})'


def _project(scope: FilterScope, b: Binder) -> str:
    if scope.project_id is None:
        msg = 'a collections filter needs the bound project'
        raise ValueError(msg)
    return b.bind(scope.project_id, cast='uuid')


def in_album(album_id: str, scope: FilterScope, b: Binder) -> str:
    """The photos of the album ``album_id`` (an unknown id matches nothing)."""
    wanted = parse_dashed(album_id)
    if wanted is None:
        msg = f'album: {album_id!r} is not an album id'
        raise ValueError(msg)
    project, entity = _project(scope, b), b.bind(wanted, cast='uuid')
    key = f"(SELECT entity_key FROM entities WHERE project_id = {project} AND entity_id = {entity} AND kind = 'album')"  # nosec B608  constant fragments; values are bound
    return _exists(f'm.entity_key = {key}')


def _in_albums(value: Any, scope: FilterScope, b: Binder) -> str:
    """The photos of any of the albums whose ids ``value`` lists (an unknown id matches nothing)."""
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        msg = 'album: give a list of album ids'
        raise ValueError(msg)
    found = parse_dashed_set(value)
    if found is None:
        msg = 'album: give a list of album ids'
        raise ValueError(msg)
    project = _project(scope, b)
    ids = ', '.join(b.bind(i, cast='uuid') for i in sorted(found))
    keys = (
        'ARRAY(SELECT entity_key FROM entities '  # nosec B608  constant fragments; values are bound
        f"WHERE project_id = {project} AND kind = 'album' AND entity_id IN ({ids}))"
    )
    return _exists(f'm.entity_key = ANY({keys})')


def _any_album() -> str:
    return _exists("e.kind = 'album'", join=' JOIN entities e ON e.entity_key = m.entity_key')


def _paths(value: Any) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
        msg = 'keyword: give a list of keyword paths'
        raise ValueError(msg)
    return sorted({v.strip('/') for v in value})


def _keyword(path: str, b: Binder) -> str:
    bound = b.bind(path)
    return f"(es.path = {bound} OR starts_with(es.path, {bound} || '/'))"


def _keywords(paths: list[str], b: Binder) -> str:
    tests = ' OR '.join(_keyword(p, b) for p in paths)
    return _exists(
        f"es.kind = 'keyword' AND ({tests})",
        join=' JOIN entity_state es ON es.entity_key = m.entity_key',
    )


def _no_album(value: Any) -> str:
    if not isinstance(value, bool):
        msg = 'not_in_album: give true or false'
        raise ValueError(msg)
    return f'NOT {_any_album()}' if value else _any_album()


def _has_keyword(value: Any) -> str:
    if not isinstance(value, bool):
        msg = 'has_keyword: give true or false'
        raise ValueError(msg)
    held = _exists(
        "es.kind = 'keyword'", join=' JOIN entity_state es ON es.entity_key = m.entity_key'
    )
    return held if value else f'NOT {held}'


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    if field == 'album' and op == 'in':
        return _in_albums(value, scope, b)
    if field in ('not_in_album', 'has_keyword') and op == 'is':
        return _no_album(value) if field == 'not_in_album' else _has_keyword(value)
    if field == 'keyword':
        paths = _paths(value)
        if op == 'contains_any':
            return _keywords(paths, b)
        if op == 'contains_all':
            return '(' + ' AND '.join(_keywords([p], b) for p in paths) + ')'
        if op == 'contains_none':
            return f'NOT {_keywords(paths, b)}'
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """The album and keyword fields of ``f``; ``keyword`` keeps photos that hold every path."""
    out: list[str] = []
    if f.album is not None:
        out.append(in_album(f.album, scope, b))
    if f.not_in_album is not None:
        out.append(_no_album(f.not_in_album))
    if f.keyword:
        out.append(condition('keyword', 'contains_all', list(f.keyword), scope, b))
    return out


def album_override(album_key: int, decision: str, b: Binder) -> str:
    """The photo carries ``decision`` (``added``, ``removed`` or ``pinned``) in the overrides of the calendar album
    ``album_key``: a probe of the primary key of ``smart_album_overrides`` (K3)."""
    return album_override_of(b.bind(album_key, cast='bigint'), decision, b)


def album_override_of(key_sql: str, decision: str, b: Binder) -> str:
    """:func:`album_override` of the album whose key is the SQL expression ``key_sql`` (a bound value, or a column
    of the page of albums a statement walks)."""
    return (
        'EXISTS (SELECT 1 FROM smart_album_overrides o '  # nosec B608  constant fragments; values are bound
        f'WHERE o.smart_album_key = {key_sql} AND o.photo_key = s.photo_key '
        f'AND o.decision = {b.bind(decision)})'
    )


# --- smart albums and saved searches: rows of ``smart_albums``, read and written by their key
# ``uq_smart_albums_smart_album_id (project_id, smart_album_id)``; a page walks that index (the ids
# are UUIDv7, so the page is oldest first) -------------------------------------------------------
_SMART_COLUMNS = 'smart_album_id, title, kind, rule, pinned, revision, smart_album_key, state, mode, calendar_event_key'
SMART_ALBUM_RULES_SQL = (
    'SELECT smart_album_id, rule, kind, smart_album_key FROM smart_albums '
    'WHERE project_id = :project AND smart_album_id = ANY(CAST(:ids AS uuid[]))'
)
SMART_ALBUM_SQL = (
    f'SELECT {_SMART_COLUMNS} FROM smart_albums '  # nosec B608  constant fragments; values are bound
    'WHERE project_id = :project AND smart_album_id = CAST(:smart_album_id AS uuid)'
)
# a suggested or dismissed calendar album is no smart album of the person's: the list and its total keep to
# the saved ones (``ix_smart_albums_state``)
SMART_ALBUM_COUNT_SQL = (
    "SELECT count(*) FROM smart_albums WHERE project_id = :project AND state = 'saved'"
)
SMART_ALBUM_INSERT_SQL = (
    'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, pinned, revision) '  # nosec B608  constant fragments; values are bound
    'VALUES (:project, :title, :kind, CAST(:rule AS jsonb), :rule_version, :pinned, 1) '
    f'RETURNING {_SMART_COLUMNS}'
)
SMART_ALBUM_UPDATE_SQL = (
    'UPDATE smart_albums SET title = :title, kind = :kind, rule = CAST(:rule AS jsonb), '  # nosec B608  constant fragments; values are bound
    'rule_version = :rule_version, pinned = :pinned, revision = revision + 1, updated_at = now() '
    "WHERE project_id = :project AND smart_album_id = CAST(:smart_album_id AS uuid) AND kind <> 'calendar_album' "
    f'RETURNING {_SMART_COLUMNS}'
)
SMART_ALBUM_DELETE_SQL = (
    'DELETE FROM smart_albums '
    'WHERE project_id = :project AND smart_album_id = CAST(:smart_album_id AS uuid) '
    'RETURNING smart_album_id'
)


def smart_albums_page_sql(*, after: bool) -> str:
    """Up to ``:lim`` smart albums of the project in id order, after the id ``:after`` when
    ``after``."""
    keyset = ' AND smart_album_id > CAST(:after AS uuid)' if after else ''
    return (
        f'SELECT {_SMART_COLUMNS} FROM smart_albums '  # nosec B608  constant fragments; values are bound
        f"WHERE project_id = :project AND state = 'saved'{keyset} "
        'ORDER BY smart_album_id LIMIT :lim'
    )


def suggested_albums_page_sql(*, after: bool) -> str:
    """Up to ``:lim`` suggested calendar albums of the project, newest first, after the key ``:after`` when
    ``after``: a walk of ``ix_smart_albums_state`` ``(project_id, state, smart_album_key DESC)`` (K2)."""
    keyset = ' AND smart_album_key < :after' if after else ''
    return (
        f'SELECT {_SMART_COLUMNS} FROM smart_albums '  # nosec B608  constant fragments; values are bound
        f"WHERE project_id = :project AND state = 'suggested'{keyset} "
        'ORDER BY smart_album_key DESC LIMIT :lim'
    )
