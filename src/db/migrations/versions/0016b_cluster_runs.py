"""Cluster placement is an integer key; the four cluster summaries and the card rows.

Revision ID: 0016b_cluster_runs
Revises: 0016_gate_skip

15a section 2.3 and 15b section 6.1 (revisions 2 and 3), lane S6a:

* ``cluster_memberships.item_key text`` becomes ``subject_key bigint`` (an ``item_key`` or a
  ``box_key`` by the partition's ``target``), primary key ``(partition_id, subject_key)``. A text
  wire id does not fit a ``bigint`` and the data is re-ingested (the owner's rule: a wipe beats a
  conversion), so the partitions, their clusters and memberships and the activations go first. The
  cluster identities stay (a name a person gave is theirs); only their partition pointers clear.
  The three immutability triggers of a ready partition are off for that one delete.
* X22 replaces ``ix_cluster_memberships_cluster`` under the same name: ``(partition_id,
  cluster_uid, score DESC NULLS LAST, subject_key DESC)`` serves a cluster's members in score order
  and, scanned backward, the ascending form (15b P8). X23 ``(partition_id, score, subject_key)``
  serves the cluster-fit sorts and ``core_first``.
* ``sum_cluster``, ``sum_cluster_class``, ``sum_cluster_review``, ``sum_cluster_dup`` and their
  ``_now`` views (delta kinds 7 to 10), and ``sum_cluster_card`` (one card row per cluster, written
  by the partition fill). ``ix_sum_cluster_det`` serves the detector form of P7.
* ``sum_deltas.partition_id`` and ``run_id`` get their foreign keys (cascade), and the indexes the
  cascade needs. ``ix_sum_deltas_cluster`` is partial on ``partition_id IS NOT NULL`` (15b writes
  ``kind >= 7``; both hold exactly the cluster kinds' rows, and this form is the one the
  foreign-key coverage test accepts); it also serves one cluster's pending deltas. ``run_id`` has a
  partial index for the same reason.
* ``near_dup_runs.summaries_named_at`` (15b section 6.7).
* The ``cluster_partition`` rows of ``search_projection_tasks`` go: nothing projects a partition
  onto the search service any more.

Delta layout of the cluster kinds (``m`` holds the integer measures that are not ``n``, in the order
of the base columns): kind 7 ``n`` = ``n_live``, ``m`` = ``[n_all, labelled_live, validated_live,
conf_n_live]``, ``conf_sum``, ``max_updated``; kind 8 ``class_id``, ``n``; kind 9 ``tab``, ``n``;
kind 10 ``run_id``, ``group_id``, ``n``. All four carry ``partition_id``, ``cluster_uid`` and
``detector_class_name`` (``''`` when none).

Official documentation read: PostgreSQL 18 ALTER TABLE (DISABLE TRIGGER, ADD COLUMN), CREATE INDEX
(partial, DESC NULLS LAST), CREATE VIEW (``security_invoker``).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import security
from src.db.migrations.schema_0010.ddl import PROJECT, Table, pk
from src.db.migrations.schema_0011.summaries import BASE_STORAGE


revision = '0016b_cluster_runs'
down_revision = '0016_gate_skip'
branch_labels = None
depends_on = None

_PART = (
    'partition_id uuid NOT NULL -> cluster_partitions(id) CASCADE',
    PROJECT,
    'cluster_uid uuid NOT NULL',
    'detector_class_name text NOT NULL',
)
_KEY = ('partition_id', 'cluster_uid', 'detector_class_name')

SUM_CLUSTER = Table(
    'sum_cluster',
    (
        *_PART,
        'n_all integer NOT NULL',
        'n_live integer NOT NULL',
        'labelled_live integer NOT NULL',
        'validated_live integer NOT NULL',
        'max_updated_live timestamptz NULL',
        'conf_sum_live double precision NOT NULL',
        'conf_n_live integer NOT NULL',
    ),
    (pk(*_KEY),),
)
SUM_CLUSTER_CLASS = Table(
    'sum_cluster_class',
    (*_PART, 'class_id integer NOT NULL', 'n integer NOT NULL'),
    (pk(*_KEY, 'class_id'),),
)
SUM_CLUSTER_REVIEW = Table(
    'sum_cluster_review',
    (*_PART, 'tab text NOT NULL', 'n integer NOT NULL'),
    (pk(*_KEY, 'tab'),),
)
SUM_CLUSTER_DUP = Table(
    'sum_cluster_dup',
    (
        *_PART,
        'run_id uuid NOT NULL -> near_dup_runs(id) CASCADE',
        'group_id uuid NOT NULL',
        'n integer NOT NULL',
    ),
    (pk('partition_id', 'run_id', 'cluster_uid', 'detector_class_name', 'group_id'),),
)
SUM_CLUSTER_CARD = Table(
    'sum_cluster_card',
    (
        'partition_id uuid NOT NULL -> cluster_partitions(id) CASCADE',
        PROJECT,
        'cluster_uid uuid NOT NULL',
        'n_all integer NOT NULL',
        'n_live integer NOT NULL',
        'labelled_live integer NOT NULL',
        'validated_live integer NOT NULL',
        'max_updated_live timestamptz NULL',
        'conf_sum_live double precision NOT NULL',
        'conf_n_live integer NOT NULL',
        'needs_review integer NOT NULL',
        'review_n integer[] NOT NULL',
        'top_class_ids integer[] NOT NULL',
        'top_class_n integer[] NOT NULL',
        'top_det text NOT NULL',
        'dup_groups integer NOT NULL',
    ),
    (pk('partition_id', 'cluster_uid'),),
)
TABLES = (SUM_CLUSTER, SUM_CLUSTER_CLASS, SUM_CLUSTER_REVIEW, SUM_CLUSTER_DUP, SUM_CLUSTER_CARD)

_PART_COLUMNS = 'partition_id, project_id, cluster_uid, detector_class_name'
# view -> (base table, delta kind, select list of the base table, select list of the deltas)
VIEWS: dict[str, tuple[str, int, str, str]] = {
    'sum_cluster_now': (
        'sum_cluster',
        7,
        'n_all, n_live, labelled_live, validated_live, max_updated_live, conf_sum_live, conf_n_live',
        'm[1], n, m[2], m[3], max_updated, conf_sum, m[4]',
    ),
    'sum_cluster_class_now': ('sum_cluster_class', 8, 'class_id, n', 'class_id, n'),
    'sum_cluster_review_now': ('sum_cluster_review', 9, 'tab, n', 'tab, n'),
    'sum_cluster_dup_now': ('sum_cluster_dup', 10, 'run_id, group_id, n', 'run_id, group_id, n'),
}  # fmt: skip

_TRIGGERS = (
    ('cluster_partitions', 'cluster_partitions_ready_immutable'),
    ('partition_clusters', 'cluster_children_ready_immutable'),
    ('cluster_memberships', 'cluster_children_ready_immutable'),
)
_FK_INDEXED = ('sum_cluster', 'sum_cluster_class', 'sum_cluster_review', 'sum_cluster_dup')
_INDEXES = (
    (
        'CREATE INDEX ix_cluster_memberships_cluster ON cluster_memberships '
        '(partition_id, cluster_uid, score DESC NULLS LAST, subject_key DESC)'
    ),
    (
        'CREATE INDEX ix_cluster_memberships_score ON cluster_memberships '
        '(partition_id, score, subject_key)'
    ),
    'CREATE INDEX ix_sum_cluster_det ON sum_cluster (partition_id, detector_class_name, cluster_uid)',
    *(
        f'CREATE INDEX ix_{t}_project_id ON {t} (project_id)'
        for t in (*_FK_INDEXED, 'sum_cluster_card')
    ),
    'CREATE INDEX ix_sum_cluster_dup_run_id ON sum_cluster_dup (run_id)',
    (
        'CREATE INDEX ix_sum_deltas_cluster ON sum_deltas (partition_id, cluster_uid, kind) '
        'WHERE partition_id IS NOT NULL'
    ),
    'CREATE INDEX ix_sum_deltas_run_id ON sum_deltas (run_id) WHERE run_id IS NOT NULL',
)


def _view_sql(name: str) -> str:
    table, kind, base, delta = VIEWS[name]
    return (
        f'CREATE VIEW {name} WITH (security_invoker = true) AS\n'  # nosec B608  constants, not input
        f'  SELECT {_PART_COLUMNS}, {base} FROM {table}\n'
        f'  UNION ALL\n'
        f'  SELECT {_PART_COLUMNS}, {delta} FROM sum_deltas WHERE kind = {kind}'
    )


def _wipe_partitions() -> None:
    """Delete every partition (and with it clusters and memberships) and every activation.

    The triggers of a ready partition refuse the delete; they are off for these statements only.
    """
    for table, trigger in _TRIGGERS:
        op.execute(f'ALTER TABLE {table} DISABLE TRIGGER {trigger}')
    op.execute('DELETE FROM cluster_activations')
    op.execute('DELETE FROM cluster_activation_events')
    op.execute('DELETE FROM cluster_partitions')
    for table, trigger in _TRIGGERS:
        op.execute(f'ALTER TABLE {table} ENABLE TRIGGER {trigger}')


def _retype_memberships(*, to_key: bool) -> None:
    op.execute('DROP INDEX ix_cluster_memberships_cluster')
    old, new = (
        ('item_key text', 'subject_key bigint')
        if to_key
        else ('subject_key bigint', 'item_key text')
    )
    op.execute(f'ALTER TABLE cluster_memberships DROP COLUMN {old.split()[0]}')
    op.execute(f'ALTER TABLE cluster_memberships ADD COLUMN {new} NOT NULL')
    op.execute(
        'ALTER TABLE cluster_memberships ADD CONSTRAINT pk_cluster_memberships '
        f'PRIMARY KEY (partition_id, {new.split()[0]})'
    )


def upgrade() -> None:
    op.execute("DELETE FROM search_projection_tasks WHERE kind = 'cluster_partition'")
    _wipe_partitions()
    _retype_memberships(to_key=True)
    for table in TABLES:
        op.execute(f'{table.create_sql()} {BASE_STORAGE}')
    security.create_policies(TABLES)
    for name in VIEWS:
        op.execute(_view_sql(name))
    op.execute(
        'ALTER TABLE sum_deltas '
        'ADD CONSTRAINT fk_sum_deltas_partition_id_cluster_partitions '
        'FOREIGN KEY (partition_id) REFERENCES cluster_partitions(id) ON DELETE CASCADE, '
        'ADD CONSTRAINT fk_sum_deltas_run_id_near_dup_runs '
        'FOREIGN KEY (run_id) REFERENCES near_dup_runs(id) ON DELETE CASCADE'
    )
    op.execute('ALTER TABLE near_dup_runs ADD COLUMN summaries_named_at timestamptz NULL')
    for statement in _INDEXES:
        op.execute(statement)


def downgrade() -> None:
    op.execute('ALTER TABLE near_dup_runs DROP COLUMN summaries_named_at')
    op.execute(
        'ALTER TABLE sum_deltas DROP CONSTRAINT fk_sum_deltas_run_id_near_dup_runs, '
        'DROP CONSTRAINT fk_sum_deltas_partition_id_cluster_partitions'
    )
    op.execute('DROP INDEX ix_sum_deltas_run_id')
    op.execute('DROP INDEX ix_sum_deltas_cluster')
    for name in reversed(VIEWS):
        op.execute(f'DROP VIEW {name}')
    for table in reversed(TABLES):
        op.execute(f'DROP TABLE {table.name}')
    op.execute('DELETE FROM sum_deltas WHERE kind >= 7')
    _wipe_partitions()
    op.execute('DROP INDEX ix_cluster_memberships_score')
    _retype_memberships(to_key=False)
    op.execute(
        'CREATE INDEX ix_cluster_memberships_cluster ON cluster_memberships (partition_id, cluster_uid)'
    )
