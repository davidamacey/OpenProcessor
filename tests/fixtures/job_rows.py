"""Rows and sessions for the job tests: a project, scoped sessions, a ``NewJob`` builder."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import psycopg
from sqlalchemy.orm import Session

from src.config.projects import new_project_names
from src.db.repos import jobs as repo
from src.db.session import sync_deployment_tx, sync_project_tx
from src.db.vector_ddl import TARGET_CODES
from src.domain.embedding_spaces import (
    LEGACY_BOX_NESTED_PATH,
    LEGACY_ITEM_STATE_FIELD,
    LEGACY_ITEM_VECTOR_FIELD,
    Target,
    index_role_for,
)


if TYPE_CHECKING:
    from collections.abc import Iterator

    from fixtures.postgres import PgDatabase
    from sqlalchemy.engine import Engine

# The search fields (vector, state, nested path) of a project's first primary space per target,
# as the add_space of the embedding_spaces repository gives them.
_LEGACY_COLUMNS: dict[Target, tuple[str, str | None, str | None]] = {
    Target.ITEM: (LEGACY_ITEM_VECTOR_FIELD, LEGACY_ITEM_STATE_FIELD, None),
    Target.BOX: (f'{LEGACY_BOX_NESTED_PATH}.embedding', None, LEGACY_BOX_NESTED_PATH),
    Target.FRAME: (LEGACY_ITEM_VECTOR_FIELD, None, None),
}


def make_project(pg: PgDatabase, slug: str | None = None, status: str = 'active') -> uuid.UUID:
    """A project row and the index rows a real create writes (``new_project_names``).

    A row-level policy runs per existing row, so a project without child rows hides a read that
    opens no scope.
    """
    slug = slug or f'p{uuid.uuid4().hex[:8]}'
    project = uuid.uuid4()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('INSERT INTO project_slugs (slug) VALUES (%s)', (slug,))
        conn.execute(
            'INSERT INTO projects (id, slug, display_name, status, index_prefix, storage_prefix, '
            'model_prefix, mlflow_experiment, created_by) '
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'test')",
            (project, slug, slug, status, f'{slug}__', f'projects/{slug}', f'{slug}__', slug),
        )
        for role, index_name in new_project_names(slug).indexes.items():
            conn.execute(
                'INSERT INTO project_indexes (project_id, role, index_name) VALUES (%s, %s, %s)',
                (project, role, index_name),
            )
    return project


def seed_default_spaces(pg: PgDatabase, project: uuid.UUID) -> None:
    """The three primary, ready default embedding spaces a real project create writes.

    ``make_project`` writes the bare row; code that resolves a vector field (ingest, export)
    needs the spaces too and fails closed without them.
    """
    import json

    from src.db.repos import embedding_spaces as spaces_repo
    from src.services.embedding_spaces.catalog import sync_catalog
    from src.services.embedding_spaces.spaces import default_space_rows
    from src.services.projects.store import FRAME_ENCODER, crop_encoder

    with Session(pg.engine('app')) as session:
        sync_catalog(session)
    with Session(pg.engine('super')) as session:
        frame = spaces_repo.get_model_version(session, *FRAME_ENCODER)
        crop = spaces_repo.get_model_version(session, *crop_encoder())
    assert frame is not None, 'the shipped catalog carries the frame encoder'
    assert crop is not None, 'the shipped catalog carries the crop encoder'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for row in default_space_rows(project, frame=frame, crop=crop, created_by='test'):
            # the first primary space of a target keeps the 0.6.0 search fields, as add_space writes
            # them (an item space without a state field refuses every item filter)
            vector_field, state_field, nested_path = _LEGACY_COLUMNS[row.target]
            conn.execute(
                'INSERT INTO embedding_spaces (project_id, space_key, model_version_id, target, '
                'dim, role, status, index_role, vector_field, state_field, nested_path, '
                'vector_table, vector_index, created_by) '
                'SELECT %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, t.name, '
                "%s::jsonb, %s FROM (SELECT 'vec.v' || lock_key || '_' || %s || '_' || %s AS name "
                'FROM projects WHERE id = %s) AS t',
                (
                    row.project_id,
                    row.space_key,
                    row.model_version_id,
                    row.target.value,
                    row.dim,
                    row.role.value,
                    row.status.value,
                    index_role_for(row.target),
                    vector_field,
                    state_field,
                    nested_path,
                    json.dumps(row.vector_index.model_dump(mode='json')),
                    row.created_by,
                    TARGET_CODES[row.target],
                    row.space_key,
                    row.project_id,
                ),
            )


def sql(pg: PgDatabase, statement: str, *params: Any) -> list[tuple[Any, ...]]:
    """Run ``statement`` as the superuser (past row-level security); rows, or [] for no result."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        cursor = conn.execute(statement, params)
        return cursor.fetchall() if cursor.description else []


@contextmanager
def project_session(engine: Engine, project: uuid.UUID) -> Iterator[Session]:
    with Session(engine, expire_on_commit=False) as session, sync_project_tx(session, project):
        yield session


@contextmanager
def deployment_session(engine: Engine) -> Iterator[Session]:
    with (
        Session(engine, expire_on_commit=False) as session,
        sync_deployment_tx(session, 'test'),
    ):
        yield session


def new_job(project: uuid.UUID | None, kind: str = 'noop', **overrides: Any) -> repo.NewJob:
    fields: dict[str, Any] = {
        'kind': kind,
        'project_id': project,
        'queue': 'jobs',
        'max_queue_wait': dt.timedelta(hours=1),
        'requested_by': 'test',
    }
    fields.update(overrides)
    return repo.NewJob(**fields)


def start(engine: Engine, project: uuid.UUID, kind: str = 'noop', **overrides: Any) -> repo.JobRow:
    """Insert one queued job and commit."""
    with project_session(engine, project) as session:
        return repo.insert_queued(session, new_job(project, kind, **overrides)).job


_LIVE = ('running', 'cancelling')
_TERMINAL = ('completed', 'completed_with_errors', 'failed', 'cancelled')


def insert_row(
    pg: PgDatabase,
    project: uuid.UUID | None,
    status: str,
    kind: str = 'noop',
    **columns: Any,
) -> uuid.UUID:
    """A ``jobs`` row in any status, written past the state machine as the superuser.

    The companion columns the table's CHECKs require for the status are filled in; ``columns``
    overrides or adds any column (``retry_count``, ``updated_at``, ``lease_expires_at``...).
    """
    values: dict[str, Any] = {
        'project_id': project,
        'kind': kind,
        'queue': 'jobs',
        'status': status,
        'max_queue_wait': dt.timedelta(hours=1),
        'requested_by': 'test',
    }
    if status in _LIVE:
        values['owner'] = 'w:1'
        values['lease_expires_at'] = dt.datetime.now(dt.UTC) + dt.timedelta(minutes=2)
    if status in _TERMINAL:
        values['finished_at'] = dt.datetime.now(dt.UTC)
    if status == 'paused':
        values['pause_reason'] = 'user'
    if status == 'queued':
        values['queued_at'] = dt.datetime.now(dt.UTC)
    values.update(columns)
    names = ', '.join(values)
    marks = ', '.join(['%s'] * len(values))
    [(job_id,)] = sql(
        pg, f'INSERT INTO jobs ({names}) VALUES ({marks}) RETURNING id', *values.values()
    )
    return job_id
