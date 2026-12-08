"""Rows for the research-seam tests, written as the superuser (past row-level security).

Triggers still fire for the superuser, so the immutability and project-copy rules are exercised.
"""

from __future__ import annotations

import uuid
from typing import Any

from src.db.vector_ddl import qualified


def make_project(conn: Any, slug: str) -> uuid.UUID:
    project = uuid.uuid4()
    conn.execute('INSERT INTO project_slugs (slug) VALUES (%s)', (slug,))
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, '
        "model_prefix, mlflow_experiment, created_by) VALUES (%s, %s, %s, 'active', %s, %s, %s, 'test')",
        (project, slug, slug, f'projects/{slug}', f'{slug}__', slug),
    )
    return project


def make_job(conn: Any, project: uuid.UUID | None, kind: str = 'noop') -> uuid.UUID:
    return conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, %s, 'jobs', 'queued', interval '1 hour', 'test') RETURNING id",
        (project, kind),
    ).fetchone()[0]


def make_profile(conn: Any, project: uuid.UUID, kind: str = 'prompt_pack') -> tuple[uuid.UUID, int]:
    """A config document with its first revision; returns ``(config_id, revision)``."""
    doc = conn.execute(
        'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
        "VALUES (%s, %s, %s, 1, 'test') RETURNING id",
        (project, kind, f'doc-{uuid.uuid4().hex[:8]}'),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO config_revisions (config_id, revision, body, body_sha256, created_by) '
        "VALUES (%s, 1, '{}', 'x', 'test')",
        (doc,),
    )
    return doc, 1


def make_calibration(conn: Any, project: uuid.UUID, target: str = 'item') -> uuid.UUID:
    return conn.execute(
        'INSERT INTO cluster_calibrations (project_id, target, level, embedding_field, '
        'embedding_model, preprocess_id, kind, fitted_on, body, dev_metrics, created_by) '
        "VALUES (%s, %s, 'class', 'f', 'm', 'p', 'assign_bands', 'pin:x', '{}', '{}', 'test') "
        'RETURNING id',
        (project, target),
    ).fetchone()[0]


def make_partition(
    conn: Any,
    project: uuid.UUID,
    *,
    status: str = 'building',
    job: uuid.UUID | None = None,
    parent: uuid.UUID | None = None,
    calibration: uuid.UUID | None = None,
    profile: tuple[uuid.UUID, int] | None = None,
    target: str = 'item',
) -> uuid.UUID:
    config_id, revision = profile or (None, None)
    return conn.execute(
        'INSERT INTO cluster_partitions (project_id, target, level, embedding_field, '
        'embedding_model, preprocess_id, method, method_version, profile_config_id, '
        'profile_revision, params, calibration_id, pool_filter, input_digest, seed, backend, '
        'backend_detail, parent_partition_id, job_id, status, created_by) '
        "VALUES (%s, %s, 'class', 'f', 'm', 'p', 'ivf', '1', %s, %s, '{}', %s, '{}', 'd', 1, "
        "'cpu', '{}', %s, %s, %s, 'test') RETURNING id",
        (project, target, config_id, revision, calibration, parent, job, status),
    ).fetchone()[0]


def make_identity(conn: Any, project: uuid.UUID, target: str = 'item') -> uuid.UUID:
    return conn.execute(
        "INSERT INTO cluster_identities (project_id, target, level) VALUES (%s, %s, 'class') "
        'RETURNING cluster_uid',
        (project, target),
    ).fetchone()[0]


def add_cluster(conn: Any, partition: uuid.UUID, uid: uuid.UUID, display_no: int = 1) -> None:
    conn.execute(
        'INSERT INTO partition_clusters (partition_id, cluster_uid, project_id, display_no, '
        "transition, size) SELECT %s, %s, project_id, %s, 'new', 3 FROM cluster_partitions "
        'WHERE id = %s',
        (partition, uid, display_no, partition),
    )


def add_membership(conn: Any, partition: uuid.UUID, key: int, uid: uuid.UUID | None = None) -> None:
    state = 'assigned' if uid else 'unassigned'
    conn.execute(
        'INSERT INTO cluster_memberships (partition_id, subject_key, cluster_uid, state) '
        'VALUES (%s, %s, %s, %s)',
        (partition, key, uid, state),
    )


def ready_partition(conn: Any, project: uuid.UUID, **kwargs: Any) -> uuid.UUID:
    """A partition with one cluster and two memberships, then marked ready."""
    partition = make_partition(conn, project, **kwargs)
    uid = make_identity(conn, project)
    add_cluster(conn, partition, uid)
    add_membership(conn, partition, 1, uid)
    add_membership(conn, partition, 2)
    conn.execute("UPDATE cluster_partitions SET status = 'ready' WHERE id = %s", (partition,))
    return partition


def bind_scope(conn: Any, kind: str, project: uuid.UUID | None = None) -> None:
    """Open the row-level-security scope of the current transaction, as ``project_tx`` does."""
    conn.execute("SELECT set_config('op.scope', %s, true)", (kind,))
    conn.execute("SELECT set_config('op.project_id', %s, true)", (str(project or ''),))


def make_model_version(conn: Any, key: str = 'pe_core', version: int = 1) -> uuid.UUID:
    return conn.execute(
        'INSERT INTO embedding_model_versions (model_key, version, modalities, native_dim, distance, '
        'input_spec, input_spec_sha256, weights_ref, weights_sha256, precision, triton_image_model, '
        "triton_text_model, licence, status, created_by) VALUES (%s, %s, ARRAY['image', 'text'], "
        "1024, 'cosine', '{}', 'sha', 'hf:x@y', 'w', 'fp16', 'img', 'txt', 'apache-2.0', "
        "'available', 'test') RETURNING id",
        (key, version),
    ).fetchone()[0]


def make_space(
    conn: Any,
    project: uuid.UUID,
    model_version: uuid.UUID,
    space_key: str = 'pe_core_v1',
    *,
    target: str = 'item',
    role: str = 'primary',
    status: str = 'ready',
    vector_field: str | None = None,
) -> uuid.UUID:
    field = vector_field or f'emb_{space_key}'
    lock_key = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()[0]
    return conn.execute(
        'INSERT INTO embedding_spaces (project_id, space_key, model_version_id, target, dim, role, '
        'status, vector_field, vector_table, vector_index, created_by) VALUES '
        "(%s, %s, %s, %s, 1024, %s, %s, %s, %s, '{}', 'test') RETURNING id",
        (
            project,
            space_key,
            model_version,
            target,
            role,
            status,
            field,
            qualified(lock_key, target, space_key),
        ),
    ).fetchone()[0]


def ensure_model_version(conn: Any) -> uuid.UUID:
    """The ``pe_core`` version 1 row (model versions are global), made when the database has none."""
    row = conn.execute(
        "SELECT id FROM embedding_model_versions WHERE model_key = 'pe_core' AND version = 1"
    ).fetchone()
    return row[0] if row else make_model_version(conn)


def primary_field(conn: Any, project: uuid.UUID, target: str = 'item') -> str:
    """The ``vector_field`` of the project's primary space for ``target`` (``item`` or ``box``): the
    ``embedding_field`` a ``cluster_run`` writes and the serving probes match. A project made by
    :func:`make_project` has no space yet, so one is created: field ``f`` for items, ``f_box`` for boxes
    (``uq_embedding_spaces_vector_field`` holds one field per project and index role, so a project
    with both primaries needs two names)."""
    row = conn.execute(
        "SELECT vector_field FROM embedding_spaces WHERE project_id = %s AND target = %s AND role = 'primary'",
        (project, target),
    ).fetchone()
    if row:
        return str(row[0])
    field = 'f' if target == 'item' else f'f_{target}'
    make_space(
        conn,
        project,
        ensure_model_version(conn),
        f'primary_{target}',
        target=target,
        vector_field=field,
    )
    return field


def make_loop_run(conn: Any, project: uuid.UUID, job: uuid.UUID | None = None) -> uuid.UUID:
    return conn.execute(
        'INSERT INTO assist_loop_runs (project_id, job_id, request, strategy, seed, pinned, '
        "created_by) VALUES (%s, %s, '{}', 'cluster_sampled', 7, '{}', 'test') RETURNING id",
        (project, job or make_job(conn, project, 'assist_loop')),
    ).fetchone()[0]
