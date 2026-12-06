"""The two-edit probe of plate text reads its deletion-key index one key at a time.

Revision ID: 0065_near_folds_key_probe
Revises: 0063_phone_chain_floor

Lane c-p18reds. ``txt.near_folds`` asked ``del_keys && ARRAY[~70 keys]``. For an array overlap the planner adds up
the independent frequencies of the keys (``mcelem_array_overlap_selec`` in PostgreSQL's ``array_selfuncs.c``); keys
that many rows share (the folds of a library's few plates, repeated) add up to a large share of the table, and above
a few percent the planner reads ``txt.item_box_text`` in order and leaves the GIN index
``ix_item_box_text_del_keys`` unused (measured at 20,000 rows: 18 percent estimated, 1.7 percent real). Raising the
statistics target cannot fix that: the estimate is wrong by its independence assumption, not by its sample. The
function now probes one key at a time (``del_keys @> ARRAY[key]``, a lateral read per key of ``unnest(v_keys)``), and
a probe by one key is always priced by that key and uses the index; the rows are the same set, the duplicates of a
row that matches several keys are removed by the ``DISTINCT`` as before. Signature, grants and result are unchanged.
The downgrade puts the body of 0058 back.

Official documentation read: PostgreSQL 18 GIN built-in operator classes (``array_ops``: ``&&``, ``@>``, ``<@``,
``=``; https://www.postgresql.org/docs/18/gin.html), Planner Statistics (``pg_stats.most_common_elems``;
https://www.postgresql.org/docs/18/planner-stats.html), ALTER TABLE ... SET STATISTICS
(https://www.postgresql.org/docs/18/sql-altertable.html), CREATE FUNCTION
(https://www.postgresql.org/docs/18/sql-createfunction.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0065 import apply


revision = '0065_near_folds_key_probe'
down_revision = '0063_phone_chain_floor'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
