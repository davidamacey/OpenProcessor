"""The statements of revision 0058, frozen as they were written.

Three closed lists grow (the plate reading plan, ``docs/design/``, sections 2.1, 2.2 and 2.6: the reading of a library):
``analysers.kind`` gains the two analysers of the library job (``identity_text_boxes``, ``identity_text_read``),
``box_texts.reader`` the plate line reader (``line_reader``) and ``region_text_runs.trigger`` the library pass
(``library_pass``). The lists only grow, so every existing row passes. Each is replaced the way PostgreSQL 18
ALTER TABLE documents for a big table (https://www.postgresql.org/docs/18/sql-altertable.html): the old check is
dropped, the new one added ``NOT VALID`` (it checks new rows at once, no long scan lock) and validated under a lock
that allows reads and writes. The lists are frozen copies: a released revision never reads a constant that may
change.

``txt.item_box_text.del_keys`` holds the deletion neighbourhood of each fold token (SymSpell: every string left when
up to two characters are removed from a token of at most 12 characters), so a search that allows two wrong
characters is one GIN probe over ``(project_id, del_keys)`` and an exact ``levenshtein_less_equal`` of the few
candidates. ``pg_trgm`` cannot do it (a 7-character plate has about 8 trigrams, two edits destroy up to 6) and
``levenshtein_less_equal`` has no index support. The column is nullable: null means "not filled yet", which the
chunked backfill reads.

An album share, a link and a partner share each gain ``include_plate_text`` (default false): plate text is ordinary
photo data for the library's own people, and a share leaves it out unless its owner turns the switch on.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0011.values import TEXT_OWNER, TEXT_SCHEMA
from src.db.migrations.schema_0051.changes import ANALYSER_KINDS_0051, swap_check


ANALYSER_KINDS_0057: Final = ANALYSER_KINDS_0051
ANALYSER_KINDS_0058: Final = (*ANALYSER_KINDS_0057, 'identity_text_boxes', 'identity_text_read')
READERS_0057: Final = ('ocr', 'vlm', 'vote')
READERS_0058: Final = (*READERS_0057, 'line_reader')
RUN_TRIGGERS_0057: Final = ('region_pass', 'reread', 'vote')
RUN_TRIGGERS_0058: Final = (*RUN_TRIGGERS_0057, 'library_pass')

# (table, constraint name, column, the new list, the previous list)
CLOSED_LISTS: Final[tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...]], ...]] = (
    ('analysers', 'kind', 'kind', ANALYSER_KINDS_0058, ANALYSER_KINDS_0057),
    ('box_texts', 'reader', 'reader', READERS_0058, READERS_0057),
    ('region_text_runs', 'trigger', 'trigger', RUN_TRIGGERS_0058, RUN_TRIGGERS_0057),
)


def widen_statements() -> tuple[str, ...]:
    return tuple(s for t, n, c, new, _ in CLOSED_LISTS for s in swap_check(t, n, c, new))


def narrow_statements() -> tuple[str, ...]:
    """The old lists back, ``NOT VALID``: a row of a new value written since stays (an analyser row is immutable
    and other rows name it; a reading or a run of the library job is derived data the job makes again), and the
    old check holds for every row written after it."""
    return tuple(
        s for t, n, c, _, old in CLOSED_LISTS for s in swap_check(t, n, c, old, validate=False)
    )


SHARE_TABLES: Final = ('album_shares', 'share_links', 'partner_shares')
SHARE_COLUMN: Final = 'include_plate_text'


def share_column_statements() -> tuple[str, ...]:
    return tuple(
        f'ALTER TABLE {t} ADD COLUMN IF NOT EXISTS {SHARE_COLUMN} boolean NOT NULL DEFAULT false'
        for t in SHARE_TABLES
    )


def drop_share_column_statements() -> tuple[str, ...]:
    return tuple(f'ALTER TABLE {t} DROP COLUMN IF EXISTS {SHARE_COLUMN}' for t in SHARE_TABLES)


BOX_TEXT_TABLE: Final = f'{TEXT_SCHEMA}.item_box_text'
KEY_COLUMN: Final = 'del_keys'
KEY_INDEX: Final = f'ix_item_box_text_{KEY_COLUMN}'
LOCK_TIMEOUT: Final = '60s'
BACKFILL_CHUNK: Final = 5000

#: A database that lacks the extension is refused before anything changes, naming the way out (the bootstrap of
#: ``src/db/roles.py`` installs it as the superuser, before the migrations run).
EXTENSION_CHECK_SQL: Final = """
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'fuzzystrmatch') THEN
    RAISE EXCEPTION 'extension fuzzystrmatch is not installed in database %: the two-edit plate search needs it; run the db-migrate step (python -m scripts.db.migrate upgrade), whose bootstrap (src/db/roles.py prepare_database) installs it as the superuser', current_database()
      USING ERRCODE = 'undefined_object';
  END IF;
END $$
"""

ADD_KEY_COLUMN_SQL: Final = (
    f'ALTER TABLE {BOX_TEXT_TABLE} ADD COLUMN IF NOT EXISTS {KEY_COLUMN} text[]'
)
DROP_KEY_COLUMN_SQL: Final = f'ALTER TABLE {BOX_TEXT_TABLE} DROP COLUMN IF EXISTS {KEY_COLUMN}'
DROP_FUNCTIONS_SQL: Final = (
    f'DROP FUNCTION IF EXISTS {TEXT_SCHEMA}.near_folds(text, integer, integer)',
    f'DROP FUNCTION IF EXISTS {TEXT_SCHEMA}.deletion_keys(text, integer)',
)
CHANGED_FUNCTIONS: Final = ('deletion_keys', 'near_folds', 'put_box_text')
AS_OWNER: Final = f'SET ROLE {TEXT_OWNER}'
BACK: Final = 'RESET ROLE'


# The rows by primary-key range, a chunk to a transaction (a DO block in autocommit may COMMIT; PostgreSQL 18
# "Transaction Management" of PL/pgSQL). The chunk is a read of the key in order, never a filter on the column to
# fill: a filter on ``del_keys IS NULL`` is a sequential scan per chunk whenever the planner thinks few rows
# match. The rows of a chunk that have keys are left as they are, so a re-run does only what is missing. The
# rounds are counted first, so the loop is bounded.
def backfill_chunk_sql(*, last: str, into: str, chunk: int) -> str:
    """One chunk: the next ``chunk`` rows after the key ``last`` that have no keys get them; the answer is
    how many rows the chunk read and the greatest key. ``into`` is ``INTO v_seen, v_last `` inside the block and
    empty when a test explains the statement."""
    return f"""WITH c AS (
      SELECT i.item_key FROM {BOX_TEXT_TABLE} AS i WHERE i.item_key > {last} ORDER BY i.item_key LIMIT {chunk}
    ), u AS (
      UPDATE {BOX_TEXT_TABLE} AS t SET {KEY_COLUMN} = {TEXT_SCHEMA}.deletion_keys(t.folds, 2)
        FROM c WHERE t.item_key = c.item_key AND t.{KEY_COLUMN} IS NULL RETURNING t.item_key
    )
    SELECT count(*), coalesce(max(c.item_key), {last}) {into}FROM c"""  # nosec B608  constants and two fixed fragments, no input


def backfill_sql(chunk: int) -> str:
    """The whole backfill, ``chunk`` rows to a transaction (``BACKFILL_CHUNK`` in a run; a test passes a small one
    to see several chunks without storing thousands of rows)."""
    return f"""
DO $$
DECLARE v_rounds integer; v_seen integer; v_last bigint := 0;
BEGIN
  SELECT ceil(count(*) / {chunk}.0)::integer + 1 INTO v_rounds FROM {BOX_TEXT_TABLE};
  FOR v_round IN 1..v_rounds LOOP
    {backfill_chunk_sql(last='v_last', into='INTO v_seen, v_last ', chunk=chunk)};
    EXIT WHEN v_seen = 0;
    COMMIT;
  END LOOP;
END $$
"""  # nosec B608  module constants, no input
