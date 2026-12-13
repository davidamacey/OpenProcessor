"""``cluster_partitions`` and the rows of one partition: its clusters and memberships (plan 5.1).

Every function takes a session already inside ``project_tx``; every value is bound.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from sqlalchemy.engine import Row
    from sqlalchemy.ext.asyncio import AsyncSession

_PROTOTYPES = text(
    'SELECT pc.cluster_uid, pc.prototypes, cal.body FROM partition_clusters pc '
    'JOIN cluster_partitions cp ON cp.id = pc.partition_id '
    'LEFT JOIN cluster_calibrations cal ON cal.id = cp.calibration_id '
    'WHERE pc.partition_id = :id ORDER BY pc.display_no'
)


async def prototype_rows(session: AsyncSession, partition_id: uuid.UUID) -> Sequence[Row]:
    """``(cluster_uid, prototypes, calibration body)`` of every cluster, in display order."""
    return (await session.execute(_PROTOTYPES, {'id': partition_id})).all()


_HOLDS_CLUSTER = text(
    'SELECT 1 FROM partition_clusters WHERE partition_id = :p AND cluster_uid = :u'
)


async def holds_cluster(
    session: AsyncSession, *, partition_id: uuid.UUID, cluster_uid: uuid.UUID
) -> bool:
    """Whether the partition has a cluster with this uid (``partition_clusters`` by its key)."""
    row = await session.execute(_HOLDS_CLUSTER, {'p': partition_id, 'u': cluster_uid})
    return row.first() is not None


_MEMBERSHIPS = text(
    'SELECT cluster_uid, subject_key FROM cluster_memberships '
    'WHERE partition_id = :p AND cluster_uid IS NOT NULL'
)
_ANCHORED = text(
    'SELECT cluster_uid FROM cluster_identities '
    'WHERE cluster_uid = ANY(:uids) AND anchored_at IS NOT NULL'
)
_LABELS = text(
    'SELECT subject_key, cluster_uid FROM cluster_memberships '
    'WHERE partition_id = :p AND cluster_uid IS NOT NULL'
)


async def memberships(session: AsyncSession, partition_id: uuid.UUID) -> Sequence[Row]:
    """``(cluster_uid, subject_key)`` of every clustered member of the partition."""
    return (await session.execute(_MEMBERSHIPS, {'p': partition_id})).all()


async def anchored_identities(session: AsyncSession, uids: Collection[uuid.UUID]) -> set[uuid.UUID]:
    """The given cluster uids a person anchored."""
    rows = await session.execute(_ANCHORED, {'uids': list(uids)})
    return {row[0] for row in rows}


async def member_labels(session: AsyncSession, partition_id: uuid.UUID) -> dict[int, uuid.UUID]:
    """``{subject_key: cluster_uid}`` of every clustered member of the partition."""
    rows = await session.execute(_LABELS, {'p': partition_id})
    return dict(rows.all())


# PostgreSQL refuses COPY FROM into a table with row-level security ("COPY FROM not supported with
# row-level security", https://www.postgresql.org/docs/current/sql-copy.html), so the rows are
# copied into a transaction-local temporary table (no policy) and moved with one INSERT ... SELECT,
# which the policy checks like any insert.
CREATE_STAGING = (
    'CREATE TEMPORARY TABLE IF NOT EXISTS cluster_memberships_staging (subject_key bigint, '
    'cluster_uid uuid, state text, score real, margin real) ON COMMIT DROP'
)
COPY_STAGING = (
    'COPY cluster_memberships_staging (subject_key, cluster_uid, state, score, margin) FROM STDIN'
)
MOVE_STAGING = (
    'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, state, '
    'score, margin) SELECT :partition, :project, subject_key, cluster_uid, state, score, margin '
    'FROM cluster_memberships_staging'
)

_INSERT_PARTITION = text(
    'INSERT INTO cluster_partitions (project_id, target, level, embedding_field, '
    'embedding_model, preprocess_id, method, method_version, profile_config_id, '
    'profile_revision, params, calibration_id, pool_filter, input_digest, seed, backend, '
    'backend_detail, parent_partition_id, job_id, status, n_items, n_clusters, n_review, '
    'n_unassigned, metrics, diff, stage_durations, created_by) VALUES (:project, :target, '
    ':level, :field, :model, :preprocess, :method, :method_version, :config_id, :revision, '
    'CAST(:params AS jsonb), :calibration, CAST(:pool_filter AS jsonb), :digest, :seed, '
    ":backend, CAST(:backend_detail AS jsonb), :parent, :job, 'building', :n_items, "
    ':n_clusters, :n_review, :n_unassigned, CAST(:metrics AS jsonb), CAST(:diff AS jsonb), '
    'CAST(:durations AS jsonb), :created_by) RETURNING id'
)
# upsert kept as written: last_partition_id moves on every write
_INSERT_IDENTITIES = text(
    'INSERT INTO cluster_identities (cluster_uid, project_id, target, level, '
    'first_partition_id, last_partition_id) '
    'SELECT u, :project, :target, :level, :partition, :partition FROM unnest(CAST(:uids '
    'AS uuid[])) AS u ON CONFLICT (cluster_uid) DO UPDATE SET '
    'last_partition_id = EXCLUDED.last_partition_id'
)
_INSERT_PARTITION_CLUSTERS = text(
    'INSERT INTO partition_clusters (partition_id, cluster_uid, project_id, display_no, '
    'parent_uid, transition, predecessor_uids, size, dispersion, prototypes) VALUES '
    '(:partition, :uid, :project, :display_no, :parent, :transition, '
    'CAST(:predecessors AS uuid[]), :size, :dispersion, CAST(:prototypes AS jsonb))'
)
_MARK_READY = text(
    "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = :id"
)
_UUIDV7 = text('SELECT uuidv7() FROM generate_series(1, :n)')
_DISPLAY_NUMBERS = text(
    'SELECT pc.cluster_uid::text, pc.display_no FROM partition_clusters pc '
    'JOIN cluster_activations a ON a.serving_partition_id = pc.partition_id '
    'WHERE pc.cluster_uid = ANY(CAST(:uids AS uuid[]))'
)

# Until ``fill.fill_and_serve`` ends, the partition is the activation's pending one: its summaries
# are being written and its counts are unknown (null), never a partial number (S6a ruling 6c). A
# first activation is serving and pending at once, so it answers ``serving`` and ``filling``.
_SELECT_PARTITION = (
    'SELECT p.id, p.target, p.level, p.embedding_field, p.method, p.status, '
    'CASE WHEN a.pending_partition_id = p.id THEN NULL ELSE p.n_items END, '
    'CASE WHEN a.pending_partition_id = p.id THEN NULL ELSE p.n_clusters END, '
    'CASE WHEN a.pending_partition_id = p.id THEN NULL ELSE p.n_review END, '
    'CASE WHEN a.pending_partition_id = p.id THEN NULL ELSE p.n_unassigned END, '
    'p.metrics, p.diff, p.created_at::text, '
    'p.parent_partition_id, COALESCE(a.serving_partition_id = p.id, false) AS serving, '
    'CASE WHEN a.serving_partition_id = p.id THEN a.revision END AS serving_revision, '
    'COALESCE(a.pending_partition_id = p.id, false) AS filling '
    'FROM cluster_partitions p LEFT JOIN cluster_activations a ON a.project_id = p.project_id '
    'AND a.target = p.target AND a.level = p.level AND a.embedding_field = p.embedding_field '
)


async def insert_partition(session: AsyncSession, params: Mapping[str, Any]) -> uuid.UUID:
    """The ``building`` partition row; its id."""
    row = await session.execute(_INSERT_PARTITION, params)
    partition_id: uuid.UUID = row.scalar_one()
    return partition_id


async def insert_identities(session: AsyncSession, params: Mapping[str, Any]) -> None:
    await session.execute(_INSERT_IDENTITIES, params)


async def insert_partition_clusters(
    session: AsyncSession, rows: Sequence[Mapping[str, Any]]
) -> None:
    await session.execute(_INSERT_PARTITION_CLUSTERS, rows)


async def copy_memberships(
    session: AsyncSession,
    partition_id: uuid.UUID,
    project: uuid.UUID,
    members: Iterable[tuple[int, uuid.UUID | None, str, float | None, float | None]],
) -> None:
    """``(subject_key, cluster_uid, state, score, margin)`` rows through the staging table."""
    await session.execute(text(CREATE_STAGING))
    connection = await session.connection()
    raw = await connection.get_raw_connection()
    async with raw.driver_connection.cursor() as cursor, cursor.copy(COPY_STAGING) as copy:  # type: ignore[union-attr]
        for member in members:
            await copy.write_row(member)
    await session.execute(text(MOVE_STAGING), {'partition': partition_id, 'project': project})
    await session.execute(text('TRUNCATE cluster_memberships_staging'))


async def mark_ready(session: AsyncSession, partition_id: uuid.UUID) -> None:
    await session.execute(_MARK_READY, {'id': partition_id})


async def mint_uuids(session: AsyncSession, count: int) -> list[uuid.UUID]:
    rows = await session.execute(_UUIDV7, {'n': count})
    return [row[0] for row in rows]


async def select_partitions(
    session: AsyncSession, *, target: str | None, limit: int
) -> Sequence[Row]:
    """The project's partition rows, newest first."""
    rows = await session.execute(
        text(
            _SELECT_PARTITION + 'WHERE (CAST(:target AS text) IS NULL OR p.target = :target) '
            'ORDER BY p.created_at DESC, p.id DESC LIMIT :limit'
        ),
        {'target': target, 'limit': limit},
    )
    return rows.all()


async def select_partition(session: AsyncSession, partition_id: uuid.UUID) -> Row | None:
    return (
        await session.execute(text(_SELECT_PARTITION + 'WHERE p.id = :id'), {'id': partition_id})
    ).first()


async def display_numbers(session: AsyncSession, cluster_uids: Sequence[str]) -> dict[str, int]:
    """``{cluster_uid: display_no}`` of the clusters a serving partition holds."""
    rows = await session.execute(_DISPLAY_NUMBERS, {'uids': list(cluster_uids)})
    return {uid: int(no) for uid, no in rows.all()}
