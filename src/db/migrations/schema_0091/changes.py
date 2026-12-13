"""The frozen literals and statements of revision 0091 (the revision file only calls :mod:`apply`).

Revision 0081 indexed the expression ``txt.lookalike_key(text_fold)`` of ``box_state``. A user qual may serve as an
index condition under the forced row-level security only when every function in it is ``LEAKPROOF``
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html; ``LEAKPROOF`` in
https://www.postgresql.org/docs/18/sql-createfunction.html), and only a superuser may mark a function so: a read of one
key by the application role filtered every plate row of the project instead of using the index (measured by
``tests/db/test_privacy_reads_plans.py``). The key is therefore a stored generated column, the pattern of
``video_still_boxes.text_key`` (0082) and ``photo_capture.camera_digest`` (0088): equality on a ``text`` column is
leakproof.

* ``box_state.text_key``: ``txt.lookalike_key(text_fold)``, written by the database. The migration role was granted
  ``EXECUTE`` on the function by 0081 and the application role by the grants of ``src/db/roles.py``;
* ``ix_box_state_text_key``: the same name, now ``(project_id, text_key) WHERE text_key IS NOT NULL``, built without
  blocking writes; the expression index of 0081 is dropped by the same step.

Adding the stored column rewrites ``box_state`` once, under the lock the revision's ``lock_timeout`` bounds
(PostgreSQL 18 ALTER TABLE, "Adding a column with a generated stored value",
https://www.postgresql.org/docs/18/sql-altertable.html); the index is built on the filled table without blocking
writes (PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently",
https://www.postgresql.org/docs/18/sql-createindex.html). The downgrade puts the expression index back and drops the
column.
"""

from __future__ import annotations

from typing import Final


LOCK_TIMEOUT: Final = '60s'

COLUMN: Final = 'text_key'
ADD_COLUMN_SQL: Final = (
    f'ALTER TABLE box_state ADD COLUMN IF NOT EXISTS {COLUMN} text '
    'GENERATED ALWAYS AS (txt.lookalike_key(text_fold)) STORED'
)
DROP_COLUMN_SQL: Final = f'ALTER TABLE box_state DROP COLUMN IF EXISTS {COLUMN}'

KEY_INDEX: Final = 'ix_box_state_text_key'
KEY_INDEX_SQL: Final = f'CREATE INDEX CONCURRENTLY {KEY_INDEX} ON box_state (project_id, {COLUMN}) WHERE {COLUMN} IS NOT NULL'
#: What revision 0081 built, for the downgrade.
EXPRESSION_INDEX_SQL: Final = (
    f'CREATE INDEX CONCURRENTLY {KEY_INDEX} ON box_state (project_id, txt.lookalike_key(text_fold)) '
    'WHERE text_fold IS NOT NULL'
)
