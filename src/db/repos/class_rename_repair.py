"""The statements of the repair of class renames made before former names were recorded
(``docs/design/class_rename_resolution_plan.md``, section 5).

Run on a connection that reads every project's rows (``db-migrate``'s owner connection, or the beat
tick's deployment scope): a former name is proven by a stored pair of name and class id (a
``class_set`` claim or a machine opinion). Claims are read by ``claim_id`` range and opinions by
``item_key`` range, one short transaction per range.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.domain import job_states


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy import Connection


KEY: Final = 'class_rename_repair'
"""The ``deployment_settings`` row that holds how far the repair got."""

LOCK_LIMIT_S: Final = 5
STATEMENT_LIMIT_S: Final = 60
"""How long a statement of one range waits for a lock and runs (the owner's role sets no
statement limit)."""
LIMIT_WAITS_SQL: Final = (
    "SELECT set_config('lock_timeout', :lock, true), "
    "set_config('statement_timeout', :statement, true)"
)

_LAST_CLAIM = text('SELECT coalesce(max(claim_id), 0) FROM claims')
_LAST_OPINION_ITEM = text('SELECT coalesce(max(item_key), 0) FROM class_opinions')
# one row per name and class of a range, with the newest row's order: it gives the spelling
CLAIM_PAIRS_SQL: Final = (
    "SELECT project_id, payload ->> 'class_name' AS name, "
    "(payload ->> 'class_id_hint')::int AS class_id, max(claim_id) AS newest FROM claims "
    "WHERE claim_id > :after AND claim_id <= :through AND kind = 'class_set' "
    "AND payload ->> 'class_id_hint' IS NOT NULL AND payload ->> 'class_name' IS NOT NULL "
    'GROUP BY 1, 2, 3'
)
OPINION_PAIRS_SQL: Final = (
    'SELECT project_id, class_name AS name, class_id_hint AS class_id, max(created_at) AS newest '
    'FROM class_opinions WHERE item_key > :after AND item_key <= :through '
    'AND class_name IS NOT NULL AND class_id_hint IS NOT NULL '
    'AND via IS DISTINCT FROM :refused_via GROUP BY 1, 2, 3'
)
CLASSES_SQL: Final = (
    'SELECT project_id, class_id, name, name_key, merged_into, deprecated FROM project_classes '
    'WHERE project_id = ANY(CAST(:projects AS uuid[]))'
)
RECORD_SQL: Final = (
    'INSERT INTO project_class_former_names (project_id, class_id, name_key, name, source) '
    "SELECT p, c, k, n, 'repair' FROM unnest(CAST(:projects AS uuid[]), "
    'CAST(:class_ids AS int[]), CAST(:keys AS text[]), CAST(:names AS text[])) AS t(p, c, k, n) '
    'ON CONFLICT DO NOTHING RETURNING project_id'
)
# a registry is cached by its revision, and the former names are part of it
BUMP_SQL: Final = (
    'UPDATE class_registries SET revision = revision + 1, updated_at = now() '
    'WHERE project_id = ANY(CAST(:projects AS uuid[]))'
)
# The projects a rebuild may be started for now. Read by ``ix_project_class_former_names_to_rebuild``,
# which holds nothing once every project is rebuilt; each project by its key and its rebuilds by
# ``ix_jobs_project_recent``.
DUE_SQL: Final = (
    'SELECT DISTINCT n.project_id FROM project_class_former_names n '
    'JOIN projects p ON p.id = n.project_id '
    "WHERE n.source = 'repair' AND n.rebuilt_at IS NULL "
    "AND p.status = 'active' AND p.paused_at IS NULL "
    'AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.project_id = n.project_id AND j.kind = :kind '
    'AND (j.status = ANY(CAST(:live AS text[])) OR (j.status = ANY(CAST(:ended AS text[])) '
    'AND j.finished_at > now() - make_interval(secs => :wait_s)))) '
    'ORDER BY n.project_id'
)
MARK_AGE_SQL: Final = (
    'SELECT extract(epoch FROM now() - updated_at) FROM deployment_settings WHERE key = :key'
)
READ_MARK_SQL: Final = 'SELECT value FROM deployment_settings WHERE key = :key'
_WRITE_MARK = text(
    'INSERT INTO deployment_settings (key, value, updated_by) '
    'VALUES (:key, CAST(:value AS jsonb), :by) ON CONFLICT (key) DO UPDATE SET '
    'value = excluded.value, revision = deployment_settings.revision + 1, '
    'updated_at = now(), updated_by = excluded.updated_by'
)


@dataclass(frozen=True)
class NamedPair:
    """A name stored with a class id; ``newest`` orders the pairs of one source."""

    project_id: uuid.UUID
    name: str
    class_id: int
    newest: Any


@dataclass(frozen=True)
class StoredClass:
    project_id: uuid.UUID
    class_id: int
    name: str
    name_key: str
    merged_into: int | None
    deprecated: bool


@dataclass(frozen=True)
class FormerNameRow:
    project_id: uuid.UUID
    class_id: int
    name_key: str
    name: str


def limit_waits(conn: Connection) -> None:
    """Bound the statements of the transaction (``set_config(..., true)``: it ends with it)."""
    params = {'lock': f'{LOCK_LIMIT_S}s', 'statement': f'{STATEMENT_LIMIT_S}s'}
    conn.execute(text(LIMIT_WAITS_SQL), params)


def bump_registries(conn: Connection, projects: Sequence[uuid.UUID]) -> None:
    conn.execute(text(BUMP_SQL), {'projects': list(projects)})


def read_mark(conn: Connection) -> dict[str, Any] | None:
    value = conn.execute(text(READ_MARK_SQL), {'key': KEY}).scalar_one_or_none()
    return None if value is None else dict(value)


def mark_age_s(conn: Connection) -> float:
    """Seconds since the mark was written, by the database's clock; 0 before there is one."""
    age = conn.execute(text(MARK_AGE_SQL), {'key': KEY}).scalar_one_or_none()
    return 0.0 if age is None else float(age)


def write_mark(conn: Connection, value: dict[str, Any], *, by: str) -> None:
    conn.execute(_WRITE_MARK, {'key': KEY, 'value': json.dumps(value), 'by': by})


def last_claim_id(conn: Connection) -> int:
    return int(conn.execute(_LAST_CLAIM).scalar_one())


def last_opinion_item(conn: Connection) -> int:
    return int(conn.execute(_LAST_OPINION_ITEM).scalar_one())


def claim_pairs(conn: Connection, after: int, through: int) -> list[NamedPair]:
    """The name and hint pairs of the ``class_set`` claims of a ``claim_id`` range, withdrawn
    ones included."""
    rows = conn.execute(text(CLAIM_PAIRS_SQL), {'after': after, 'through': through})
    return [NamedPair(r.project_id, r.name, r.class_id, r.newest) for r in rows]


def opinion_pairs(
    conn: Connection, after: int, through: int, *, refused_via: str
) -> list[NamedPair]:
    """The name and hint pairs of the opinions of an ``item_key`` range, without the rows
    ``refused_via`` wrote."""
    params = {'after': after, 'through': through, 'refused_via': refused_via}
    rows = conn.execute(text(OPINION_PAIRS_SQL), params)
    return [NamedPair(r.project_id, r.name, r.class_id, r.newest) for r in rows]


def classes_of(conn: Connection, projects: Sequence[uuid.UUID]) -> list[StoredClass]:
    rows = conn.execute(text(CLASSES_SQL), {'projects': list(projects)})
    return [
        StoredClass(r.project_id, r.class_id, r.name, r.name_key, r.merged_into, r.deprecated)
        for r in rows
    ]


def record_former_names(conn: Connection, rows: Sequence[FormerNameRow]) -> list[uuid.UUID]:
    """Record each name not yet recorded for its class; the project of each row inserted."""
    if not rows:
        return []
    params = {
        'projects': [r.project_id for r in rows],
        'class_ids': [r.class_id for r in rows],
        'keys': [r.name_key for r in rows],
        'names': [r.name for r in rows],
    }
    return [r.project_id for r in conn.execute(text(RECORD_SQL), params)]


def projects_due_rebuild(conn: Connection, *, kind: str, wait_s: float) -> list[uuid.UUID]:
    """The projects holding a repaired name no rebuild has read, where a job of ``kind`` may be
    started now: active and not paused, none live, none failed or cancelled in the last
    ``wait_s``."""
    params = {
        'kind': kind,
        'live': sorted(job_states.ACTIVE),
        'ended': [job_states.CANCELLED, job_states.FAILED],
        'wait_s': wait_s,
    }
    return [r.project_id for r in conn.execute(text(DUE_SQL), params)]


__all__ = [
    'KEY',
    'STATEMENT_LIMIT_S',
    'FormerNameRow',
    'NamedPair',
    'StoredClass',
    'bump_registries',
    'claim_pairs',
    'classes_of',
    'last_claim_id',
    'last_opinion_item',
    'limit_waits',
    'mark_age_s',
    'opinion_pairs',
    'projects_due_rebuild',
    'read_mark',
    'record_former_names',
    'write_mark',
]
