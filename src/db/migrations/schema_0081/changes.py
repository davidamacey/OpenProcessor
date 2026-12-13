"""The frozen literals and statements of revision 0081 (the revision file only calls :mod:`apply`).

What the revision adds (plan 15, ``docs/design/v080_rust/15_plates_vehicles_privacy_plan.md`` section 4.6):

* ``txt.lookalike_key(text)``: the SQL twin of ``region_text.lookalike_key``, ``translate`` over the eight letters of
  ``PLATE_LOOKALIKES``. Its body is written out below (the same text as ``src/db/sql/txt_search.sql``, which holds the head's
  functions); this revision runs that one statement and its revoke as the owner of the copies. The migration role also
  gets ``EXECUTE`` on it and on ``txt.deletion_keys``, because the next revision's generated columns and this one's
  expression index call them with that role's rights;
* ``ix_box_state_text_key``: the expression index of the look-alike key of a stored fold, built without blocking
  writes;
* the refresh of ``txt.item_box_text``: its ``folds`` and ``del_keys`` become keys. The key is a per-character
  replacement that leaves the space between two folds alone, so the key of the joined folds is the join of the keys
  and no row of ``box_state`` is read. The downgrade rebuilds the copies from ``box_state.text_fold``, which this
  revision never changes, so it is exact.

Stored folds, entries and the word search document are not touched: only a search compares keys.
"""

from __future__ import annotations

from typing import Final

from src.db.roles import TEXT_OWNER, TEXT_SCHEMA


FUNCTION: Final = 'lookalike_key'
FUNCTION_SIGNATURE: Final = f'{TEXT_SCHEMA}.{FUNCTION}(text)'
DELETION_SIGNATURE: Final = f'{TEXT_SCHEMA}.deletion_keys(text, integer)'
COPY_TABLE: Final = f'{TEXT_SCHEMA}.item_box_text'
KEY_INDEX: Final = 'ix_box_state_text_key'
KEY_INDEX_SQL: Final = (
    f'CREATE INDEX CONCURRENTLY {KEY_INDEX} ON box_state '
    f'(project_id, {TEXT_SCHEMA}.{FUNCTION}(text_fold)) WHERE text_fold IS NOT NULL'
)
FUNCTION_STATEMENTS: Final = (
    f'SET ROLE {TEXT_OWNER}',
    """CREATE OR REPLACE FUNCTION txt.lookalike_key(q_text text) RETURNS text
  -- The look-alike search key of a folded plate (plan 15 section 4.6): the eight letters that read like a digit become
  -- that digit. The twin of src/domain/region_text.lookalike_key; both act on a string the fold already produced.
  -- Not LEAKPROOF (only a superuser may set it), so row security keeps a qual on it from serving as an index condition.
  LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE SET search_path = pg_catalog, pg_temp
  RETURN pg_catalog.translate(q_text, 'OQDIZSGB', '00012568')""",
    f'REVOKE ALL ON FUNCTION {FUNCTION_SIGNATURE} FROM PUBLIC',
    'RESET ROLE',
)
"""The role switches, the function and its revoke, in the order they run; the grants to the migration role come
before the last one."""
LOCK_TIMEOUT: Final = '60s'
REFRESH_CHUNK: Final = 5000
AS_OWNER: Final = f'SET ROLE {TEXT_OWNER}'
BACK: Final = 'RESET ROLE'

#: Run as the owner of the schema and the function, so the grants are the owner's to give. ``session_user`` is the
#: migration login, whatever ``SET ROLE`` says; the same statement as a revoke runs on the downgrade.
GRANT_TO_MIGRATION_ROLE: Final = f"""
DO $$
BEGIN
  EXECUTE format('GRANT USAGE ON SCHEMA {TEXT_SCHEMA} TO %I', session_user);
  EXECUTE format('GRANT EXECUTE ON FUNCTION {FUNCTION_SIGNATURE}, {DELETION_SIGNATURE} TO %I', session_user);
END $$
"""  # nosec B608  constants and the login name quoted by format
REVOKE_FROM_MIGRATION_ROLE: Final = f"""
DO $$
BEGIN
  EXECUTE format('REVOKE EXECUTE ON FUNCTION {FUNCTION_SIGNATURE}, {DELETION_SIGNATURE} FROM %I', session_user);
END $$
"""  # nosec B608  constants and the login name quoted by format
GRANT_COPY_UPDATE: Final = f"""
DO $$
BEGIN
  EXECUTE format('GRANT UPDATE ON {COPY_TABLE} TO %I', session_user);
  EXECUTE format('GRANT EXECUTE ON FUNCTION {DELETION_SIGNATURE} TO %I', session_user);
END $$
"""  # nosec B608  constants and the login name quoted by format
REVOKE_COPY_UPDATE: Final = f"""
DO $$
BEGIN
  EXECUTE format('REVOKE UPDATE ON {COPY_TABLE} FROM %I', session_user);
END $$
"""  # nosec B608  constants and the login name quoted by format


def refresh_sql(chunk: int) -> str:
    """The copies' folds and deletion keys made keys, ``chunk`` rows to a transaction (a ``DO`` block in autocommit may
    ``COMMIT``; PostgreSQL 18 "Transaction Management" of PL/pgSQL). Run as the owner of the copies. The chunk is a
    read of the primary key in order (never a filter on the work to do, which would be a scan a chunk); a row whose
    folds are already keys is left as it is, so a re-run does only what is missing. The rounds are counted first, so
    the loop is bounded."""
    return f"""
DO $$
DECLARE v_rounds integer; v_seen integer; v_last bigint := 0;
BEGIN
  SELECT ceil(count(*) / {chunk}.0)::integer + 1 INTO v_rounds FROM {COPY_TABLE};
  FOR v_round IN 1..v_rounds LOOP
    WITH c AS (
      SELECT i.item_key FROM {COPY_TABLE} AS i WHERE i.item_key > v_last ORDER BY i.item_key LIMIT {chunk}
    ), u AS (
      UPDATE {COPY_TABLE} AS t
         SET folds = {TEXT_SCHEMA}.{FUNCTION}(t.folds),
             del_keys = {TEXT_SCHEMA}.deletion_keys({TEXT_SCHEMA}.{FUNCTION}(t.folds), 2)
        FROM c WHERE t.item_key = c.item_key AND t.folds IS DISTINCT FROM {TEXT_SCHEMA}.{FUNCTION}(t.folds)
      RETURNING t.item_key
    )
    SELECT count(*), coalesce(max(c.item_key), v_last) INTO v_seen, v_last FROM c;
    EXIT WHEN v_seen = 0;
    COMMIT;
  END LOOP;
END $$
"""  # nosec B608  module constants, no input


def rebuild_sql(chunk: int) -> str:
    """The downgrade: the copies' folds and deletion keys rebuilt from the strict ``box_state.text_fold``, in the key
    order ``put_box_text`` writes them (``string_agg`` over the box ids). Run as the migration role, which has no row
    security on ``box_state`` (``BYPASSRLS``, ``src/db/roles.py``) and is given ``UPDATE`` on the copies for the
    duration."""
    return f"""
DO $$
DECLARE v_rounds integer; v_seen integer; v_last bigint := 0;
BEGIN
  SELECT ceil(count(*) / {chunk}.0)::integer + 1 INTO v_rounds FROM {COPY_TABLE};
  FOR v_round IN 1..v_rounds LOOP
    WITH c AS (
      SELECT i.item_key FROM {COPY_TABLE} AS i WHERE i.item_key > v_last ORDER BY i.item_key LIMIT {chunk}
    ), s AS (
      SELECT b.item_key, string_agg(b.text_fold, ' ' ORDER BY b.box_id) AS folds
        FROM box_state AS b WHERE b.item_key IN (SELECT item_key FROM c) AND b.text_fold IS NOT NULL
       GROUP BY b.item_key
    ), u AS (
      UPDATE {COPY_TABLE} AS t SET folds = s.folds, del_keys = {TEXT_SCHEMA}.deletion_keys(s.folds, 2)
        FROM s WHERE t.item_key = s.item_key AND t.folds IS DISTINCT FROM s.folds
      RETURNING t.item_key
    )
    SELECT count(*), coalesce(max(c.item_key), v_last) INTO v_seen, v_last FROM c;
    EXIT WHEN v_seen = 0;
    COMMIT;
  END LOOP;
END $$
"""  # nosec B608  module constants, no input


DROP_FUNCTION_SQL: Final = f'DROP FUNCTION IF EXISTS {FUNCTION_SIGNATURE}'
