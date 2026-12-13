"""The statements of the data-size counters as v0.7.0 had them: functions, triggers and the slot rule.

Revisions 0019g and 0036 run these statements; a released revision never reads today's ``src/db/size_counters.py``.

``project_data_sizes(project_id, kind, slot, bytes, rows)`` keeps, for every counted table, the
summed logical row size and the row count of each project's rows. A statement-level ``AFTER``
trigger with transition tables adds what one INSERT, UPDATE or DELETE statement changed in one
update per affected project (one, in practice), however many rows moved. The sum is spread over up to
:data:`SLOTS` rows per ``(project, kind)``: a writer takes a slot row no other transaction holds
(``FOR UPDATE SKIP LOCKED``, https://www.postgresql.org/docs/18/sql-select.html#SQL-FOR-UPDATE-SHARE)
and, when every row is held or none exists, adds the slot given by its transaction id, so concurrent
writers never queue on one hot row and two transactions never deadlock on the counters. A read sums
the slots.

A row's size is the *logical* size written out per table in :data:`ROW_SIZES` (fixed columns by
width, text by ``octet_length``, arrays and vectors by element count), not ``pg_column_size`` of the
row: that function reports the stored form, which differs between the heap (compressed, TOAST
pointer, one-byte headers) and the uncompressed row a trigger sees (a test caught three bytes a row on
a vector table). The same expression is the recount's, so the two always agree.

The apply function is ``SECURITY DEFINER``: a vector table's rows are also deleted by the foreign
key's cascade from ``projects``, which runs as the table's owner (``op_vector``), and neither that role
nor the application role may write the counters directly.

``kind`` is the name of the counted table (``TG_TABLE_NAME``): ``items``, ``text_lines`` and the
unqualified name of a vector table. One kind counts only some rows of a table that other kinds do not count:
``uploaded_originals`` is the ``photos`` whose original sits in the store (:data:`ROW_KEEP_BY_CODE`); its
trigger names the kind as its first argument, and a row it rejects adds neither bytes nor a row. A ``TRUNCATE`` trigger (no transition tables exist for it)
deletes the kind's rows through a ``SECURITY DEFINER`` function, because the role that truncates a
vector table (``op_vector``) has no right on the counter table.

Documentation: CREATE TRIGGER, "transition relations" (AFTER, statement or row level, one event per
trigger when they are used, no column list, none for TRUNCATE):
https://www.postgresql.org/docs/18/sql-createtrigger.html; ``pg_column_size`` ("the number of bytes
used to store any individual data value ... reflects any compression"):
https://www.postgresql.org/docs/18/functions-admin.html#FUNCTIONS-ADMIN-DBSIZE; ``octet_length``
(https://www.postgresql.org/docs/18/functions-string.html), ``cardinality``
(https://www.postgresql.org/docs/18/functions-array.html); ``INSERT ... ON CONFLICT``:
https://www.postgresql.org/docs/18/sql-insert.html; trigger arguments ``TG_ARGV`` and ``EXECUTE``:
https://www.postgresql.org/docs/18/plpgsql-trigger.html. The pattern is the counter table of PostgreSQL's
own wiki ("Slow Counting") spread over slots, as GitLab's project statistics keep sizes incrementally.
"""

from __future__ import annotations

from typing import Final


STORE_ROOT: Final = 'store'

SLOTS: Final = 16
"""Slot rows per ``(project, kind)``; a power of two (the slot is a bit mask of a hash)."""
ROW_SIZES: Final = {
    # item_key, project_id, photo_key, crop_id, box_seq, geometry_seq, region_seq, created_at,
    # sort_area, sort_rank
    'items': '8 + 16 + 8 + 16 + 4 + 4 + 4 + 8 + 4 + 2',
    # line_key, project_id, photo_key, item_key, analyser_id, seq, text, text_raw, box_norm, polygon,
    # det_score, rec_score, rel_height, language, video_frame_key
    'text_lines': (
        '8 + 16 + 8 + 8 + 4 + 2 + octet_length(r.text) + coalesce(octet_length(r.text_raw), 0) '
        '+ 4 * cardinality(r.box_norm) + 4 * coalesce(cardinality(r.polygon), 0) + 4 + 4 + 4 '
        '+ coalesce(octet_length(r.language), 0) + 8'
    ),
}
"""The counted shared tables and the size of one row of each, over the alias ``r``. A column that
may be NULL counts its full width when it is fixed and nothing when it is variable."""
VECTOR_ROW_SIZE: Final = '8 + 16 + 4 + 2 * vector_dims(r.embedding)'
"""One row of a vector table: subject_key, project_id, input_rev and the half-precision vector."""
VECTOR_CODE: Final = 'vector'
UPLOADED_ORIGINALS: Final = 'uploaded_originals'
"""The counted kind of the bytes a person uploaded: the ``photos`` rows whose original sits in the store
(``STORE_ROOT``), which is what a quota counts. A folder photo is read in place and costs no space."""
UPLOADED_TABLE: Final = 'photos'
UPLOADED_ROW_SIZE: Final = 'r.size_bytes'
ROW_SIZE_BY_CODE: Final = {
    **ROW_SIZES,
    VECTOR_CODE: VECTOR_ROW_SIZE,
    UPLOADED_ORIGINALS: UPLOADED_ROW_SIZE,
}
"""What a trigger names (its first argument) to pick its row size; the apply function holds these
expressions, so no text from a trigger definition is ever run as SQL."""
ROW_KEEP_BY_CODE: Final = {UPLOADED_ORIGINALS: f"starts_with(r.storage_key, '{STORE_ROOT}/')"}
"""For a kind that counts only some rows of its table, the predicate over ``r`` that picks them: a row it
rejects adds neither bytes nor a row. A code with no entry counts every row."""

APPLY_FUNCTION: Final = 'project_data_sizes_apply'
TRUNCATE_FUNCTION: Final = 'project_data_sizes_truncate'


def _quoted(expression: str) -> str:
    """``expression`` inside a SQL string literal: a quote is doubled."""
    return expression.replace("'", "''")


_UPSERT = 'ON CONFLICT (project_id, kind, slot) DO UPDATE SET bytes = d.bytes + EXCLUDED.bytes, rows = d.rows + EXCLUDED.rows'

_APPLY_SQL = """
CREATE OR REPLACE FUNCTION @APPLY@() RETURNS trigger
  LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, pg_temp AS $$
  DECLARE
    the_slot smallint := (hashtext(TG_TABLE_NAME::text || pg_current_xact_id()::text) & @MASK@)::smallint;
    row_size text := CASE TG_ARGV[0] @SIZES@ END;
    row_keep text := CASE TG_ARGV[0] @KEEPS@ ELSE 'true' END;
    counted text := CASE WHEN TG_ARGV[0] = 'vector' THEN TG_TABLE_NAME::text ELSE TG_ARGV[0] END;
    bytes_of text;
    rows_of text;
    delta text;
    changed record;
  BEGIN
    IF row_size IS NULL THEN
      RAISE EXCEPTION 'size counter: no row size named %', TG_ARGV[0];
    END IF;
    -- a row the kind does not count adds nothing, whichever statement moved it
    bytes_of := format('CASE WHEN %s THEN %s ELSE 0 END', row_keep, row_size);
    rows_of := format('CASE WHEN %s THEN 1 ELSE 0 END', row_keep);
    IF TG_OP = 'INSERT' THEN
      delta := format('SELECT r.project_id, sum(%1$s)::bigint AS bytes, sum(%2$s)::bigint AS rows FROM new_rows r GROUP BY r.project_id HAVING sum(%1$s) <> 0 OR sum(%2$s) <> 0', bytes_of, rows_of);
    ELSIF TG_OP = 'DELETE' THEN
      delta := format('SELECT r.project_id, -sum(%1$s)::bigint AS bytes, -sum(%2$s)::bigint AS rows FROM old_rows r GROUP BY r.project_id HAVING sum(%1$s) <> 0 OR sum(%2$s) <> 0', bytes_of, rows_of);
    ELSE
      delta := format(
        'SELECT u.project_id, sum(u.bytes)::bigint AS bytes, sum(u.rows)::bigint AS rows FROM ('
        'SELECT r.project_id, (%1$s)::bigint AS bytes, (%2$s)::bigint AS rows FROM new_rows r UNION ALL '
        'SELECT r.project_id, -(%1$s)::bigint, -(%2$s)::bigint FROM old_rows r) u GROUP BY u.project_id '
        'HAVING sum(u.bytes) <> 0 OR sum(u.rows) <> 0', bytes_of, rows_of);
    END IF;
    FOR changed IN EXECUTE format(
      'SELECT g.* FROM (%s) g WHERE EXISTS (SELECT 1 FROM projects p WHERE p.id = g.project_id) '
      'ORDER BY g.project_id', delta)
    LOOP
      -- a slot row nobody holds: a writer never waits for a lock here, so two transactions that
      -- touch two counted tables in opposite orders cannot deadlock on the counters
      UPDATE project_data_sizes d SET bytes = d.bytes + changed.bytes, rows = d.rows + changed.rows
      WHERE d.project_id = changed.project_id AND d.kind = counted AND d.slot = (
        SELECT s.slot FROM project_data_sizes s
        WHERE s.project_id = changed.project_id AND s.kind = counted
        ORDER BY s.slot FOR UPDATE SKIP LOCKED LIMIT 1);
      IF NOT FOUND THEN
        -- no slot row, or every one is held: take the slot of this transaction (waits only when that
        -- very row is held)
        INSERT INTO project_data_sizes AS d (project_id, kind, slot, bytes, rows)
        VALUES (changed.project_id, counted, the_slot, changed.bytes, changed.rows)
        @UPSERT@;
      END IF;
    END LOOP;
    RETURN NULL;
  END $$
"""
_TRUNCATE_SQL = """
CREATE OR REPLACE FUNCTION @TRUNCATE@() RETURNS trigger
  LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, pg_temp AS $$
  BEGIN
    -- a trigger made before the kinds had names has no argument: its kind is its table's
    DELETE FROM project_data_sizes WHERE kind = CASE
      WHEN coalesce(TG_ARGV[0], 'vector') = 'vector' THEN TG_TABLE_NAME::text ELSE TG_ARGV[0] END;
    RETURN NULL;
  END $$
"""
FUNCTIONS: Final = (
    _APPLY_SQL.replace('@APPLY@', APPLY_FUNCTION)
    .replace('@MASK@', str(SLOTS - 1))
    .replace('@UPSERT@', _UPSERT)
    .replace(
        '@SIZES@',
        ' '.join(f"WHEN '{code}' THEN '{size}'" for code, size in ROW_SIZE_BY_CODE.items()),
    )
    .replace(
        '@KEEPS@',
        ' '.join(
            f"WHEN '{code}' THEN '{_quoted(keep)}'" for code, keep in ROW_KEEP_BY_CODE.items()
        ),
    ),
    _TRUNCATE_SQL.replace('@TRUNCATE@', TRUNCATE_FUNCTION),
)

DROP_FUNCTIONS: Final = (
    f'DROP FUNCTION {APPLY_FUNCTION}()',
    f'DROP FUNCTION {TRUNCATE_FUNCTION}()',
)


def trigger_statements(table: str, code: str) -> tuple[str, ...]:
    """The four triggers of one counted table; ``table`` is a validated, possibly qualified name and
    ``code`` names its row size and, but for a vector table, the kind it counts (a key of :data:`ROW_SIZE_BY_CODE`: the function holds the
    expressions, so a trigger argument never reaches SQL). ``CREATE OR REPLACE`` makes the statements
    safe to run again on a table that has them."""
    if code not in ROW_SIZE_BY_CODE:
        raise ValueError(f'no row size named {code!r}')
    arg = f"'{code}'"
    apply = f'EXECUTE FUNCTION public.{APPLY_FUNCTION}({arg})'
    return (
        (
            f'CREATE OR REPLACE TRIGGER size_counter_insert AFTER INSERT ON {table} '  # nosec B608  validated name
            f'REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT {apply}'
        ),
        (
            f'CREATE OR REPLACE TRIGGER size_counter_update AFTER UPDATE ON {table} '  # nosec B608  validated name
            f'REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT {apply}'
        ),
        (
            f'CREATE OR REPLACE TRIGGER size_counter_delete AFTER DELETE ON {table} '  # nosec B608  validated name
            f'REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT {apply}'
        ),
        (
            f'CREATE OR REPLACE TRIGGER size_counter_truncate AFTER TRUNCATE ON {table} '  # nosec B608  validated name
            f'FOR EACH STATEMENT EXECUTE FUNCTION public.{TRUNCATE_FUNCTION}({arg})'
        ),
    )
