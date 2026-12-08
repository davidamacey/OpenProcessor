"""A partial index for the region stage's gate-skipped count.

Revision ID: 0016_gate_skip
Revises: 0015_near_dup_cutover

The activation screen and ``GET .../regions/stage`` count the items the region gate skipped
(``item_region_results.gate_skip IS NOT NULL``, through ``ItemFilter(region_gate_skipped=True)``)
inside a 2 s budget. Without an index the count reads every result row of the project. The partial
index holds only the skipped rows, so the count is an index read whatever the project's size, and
the same filter on ``GET /crops`` and ``GET /regions`` uses it. Its predicate is the one the
statement of ``src/db/queries/item_filter/boxes.py`` writes, so the planner can match them.

Official documentation read: PostgreSQL 18 partial indexes
(https://www.postgresql.org/docs/18/indexes-partial.html).
"""

from __future__ import annotations

from alembic import op


revision = '0016_gate_skip'
down_revision = '0015_near_dup_cutover'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        'CREATE INDEX ix_item_region_results_gate_skip ON item_region_results '
        '(project_id, item_key) WHERE gate_skip IS NOT NULL'
    )


def downgrade() -> None:
    op.execute('DROP INDEX ix_item_region_results_gate_skip')
