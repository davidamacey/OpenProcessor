"""The key probe of the two-edit plate search is planned alone, so it reads the key index at any cost setting.

Revision ID: 0069_near_folds_fence
Revises: 0068_plate_line_search

``txt.near_folds`` (revision 0065) probes the deletion-key index one key at a time through a lateral subquery.
The planner may pull a subquery without ``LIMIT`` or ``OFFSET`` up into the join and join it the other way round,
with the table as the outer relation: a sequential scan that tests every row against every key as a join filter.
At the product's ``random_page_cost`` of 1.1 the index is about three times cheaper, at the PostgreSQL default of 4
the two cost within a few percent (CI chose the scan, 2.7 s, in the db tier) and at 8 the scan wins. The body in
``schema_0011/txt_search_v070.sql`` now ends the subquery in ``OFFSET 0``, so each key probe is planned alone and is the
index. This revision installs that body on a database that is already at 0065 or later (a fresh database gets it
from 0065). Signature, grants and result are unchanged, so there is nothing to undo: the downgrade is empty, and the
body it leaves is the same function without the fence.

Official documentation read: PostgreSQL 18 CREATE FUNCTION (https://www.postgresql.org/docs/18/sql-createfunction.html),
Planner Cost Constants (https://www.postgresql.org/docs/18/runtime-config-query.html), SELECT, "LATERAL Subqueries" and
LIMIT/OFFSET (https://www.postgresql.org/docs/18/sql-select.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0069 import apply


revision = '0069_near_folds_fence'
down_revision = '0068_plate_line_search'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    """The body stays: it is the 0065 function with a fence, and gives the same rows."""
