"""Near-duplicate members are integer keys; a verdict is a claim, so its table goes.

Revision ID: 0015_near_dup_cutover
Revises: 0014_vector_cutover

15a section 2.3 and 15c lane S5: ``near_dup_members.member_id``, ``near_dup_groups.representative_id``,
``near_dup_edges.a_id`` and ``b_id``, ``near_dup_pending.member_id`` and
``holdout_near_dup_moves.item_id`` and ``anchor_item_id`` turn from the 32-hex wire id into a
``bigint`` key: ``photos.photo_key`` at the image level, ``items.item_key`` at the item level, and
``image_contents.id`` at the core level (a core image has no ``photos`` row). A 32-hex id does not
fit a ``bigint``, and the data is re-ingested (the owner's rule: a wipe beats a conversion), so the
rows of the six tables are deleted first and the columns are retyped empty. The ``near_dup_run``
kind of ``search_projection_tasks`` goes with its rows (its CHECK loses the kind).

``near_dup_decisions`` goes: a duplicate verdict is a ``duplicate_verdict`` claim
(``claim_builders.duplicate_verdict``) and its withdraw is a ``withdraw`` claim.

``ix_claims_dup_verdict`` (``claims (project_id, claim_id DESC)`` where the kind is
``duplicate_verdict``) serves the two verdict reads of ``src/db/repos/duplicate_verdicts.py``: every
live verdict of a project, and the verdicts newest first. No other index of ``claims`` leads with
the project and a kind. The text indexes keep the GIN settings ``0011`` gave them.

Official documentation read: PostgreSQL 18 ALTER TABLE
(https://www.postgresql.org/docs/18/sql-altertable.html), CREATE INDEX (partial indexes).
"""

from __future__ import annotations

from alembic import op


revision = '0015_near_dup_cutover'
down_revision = '0014_vector_cutover'
branch_labels = None
depends_on = None

_RETYPED = (
    ('near_dup_members', 'member_id'),
    ('near_dup_groups', 'representative_id'),
    ('near_dup_edges', 'a_id'),
    ('near_dup_edges', 'b_id'),
    ('near_dup_pending', 'member_id'),
    ('holdout_near_dup_moves', 'item_id'),
    ('holdout_near_dup_moves', 'anchor_item_id'),
)
# near_dup_groups and near_dup_members go with their run (ON DELETE CASCADE)
_WIPED = ('near_dup_runs', 'near_dup_edges', 'near_dup_pending', 'holdout_near_dup_moves')
_TASK_KINDS = "'class_rename', 'class_merge', 'cluster_partition'"


def _task_kinds(kinds: str) -> None:
    op.drop_constraint(
        op.f('ck_search_projection_tasks_kind'), 'search_projection_tasks', type_='check'
    )
    op.create_check_constraint(
        op.f('ck_search_projection_tasks_kind'), 'search_projection_tasks', f'kind IN ({kinds})'
    )


def _retype(sql_type: str) -> None:
    """One ALTER TABLE per table: a table's columns change type together, so a CHECK over two of
    them (``near_dup_edges``: ``a_id < b_id``) never compares a bigint with a text mid-way."""
    columns: dict[str, list[str]] = {}
    for table, column in _RETYPED:
        columns.setdefault(table, []).append(column)
    for table, names in columns.items():
        changes = ', '.join(
            f'ALTER COLUMN {c} TYPE {sql_type} USING {c}::{sql_type}' for c in names
        )
        op.execute(f'ALTER TABLE {table} {changes}')  # nosec B608  names from the module constants


def upgrade() -> None:
    # the project-index projection kind is gone since b1e75aac3: its outbox rows have no reader
    op.execute("DELETE FROM search_projection_tasks WHERE kind = 'near_dup_run'")
    _task_kinds(_TASK_KINDS)
    for table in _WIPED:
        op.execute(f'DELETE FROM {table}')  # nosec B608  names from the module constants
    _retype('bigint')
    op.execute('DROP TABLE near_dup_decisions')
    op.execute(
        'CREATE INDEX ix_claims_dup_verdict ON claims (project_id, claim_id DESC) '
        "WHERE kind = 'duplicate_verdict'"
    )


def downgrade() -> None:
    _task_kinds(f"{_TASK_KINDS}, 'near_dup_run'")
    op.execute('DROP INDEX ix_claims_dup_verdict')
    op.execute(
        'CREATE TABLE near_dup_decisions ('
        'id uuid PRIMARY KEY DEFAULT uuidv7(), '
        'project_id uuid NOT NULL REFERENCES projects(id) ON DELETE CASCADE, '
        'level text NOT NULL, a_id text NOT NULL, b_id text NOT NULL, decision text NOT NULL, '
        'decided_by text NOT NULL, decided_by_user_id uuid, '
        'decided_at timestamptz NOT NULL DEFAULT now(), '
        'CONSTRAINT uq_near_dup_decisions_pair UNIQUE (project_id, level, a_id, b_id), '
        "CONSTRAINT ck_near_dup_decisions_level CHECK (level IN ('image', 'item')), "
        "CONSTRAINT ck_near_dup_decisions_decision CHECK (decision IN ('same', 'different')), "
        'CONSTRAINT ck_near_dup_decisions_ordered CHECK (a_id < b_id))'
    )
    for table in _WIPED:
        op.execute(f'DELETE FROM {table}')  # nosec B608  names from the module constants
    _retype('text')
