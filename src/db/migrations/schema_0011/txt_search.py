"""The text-search copies of schema ``txt`` (15a section 2.6, X7 and X25; 15b section 8, revision 3.1).

Row security keeps ``LIKE`` off an index on ``box_state`` (the operator functions are not leakproof,
PostgreSQL 18, CREATE FUNCTION, LEAKPROOF), so the text lives in two copies owned by the no-login role
``op_text_owner``, read only through seven ``SECURITY DEFINER`` functions that check the bound project
themselves. The SQL is ``txt_search_v070.sql`` beside this module, the text of ``src/db/sql/txt_search.sql`` as v0.7.0
shipped it (a released revision never reads a file that later releases change; the head's functions are in
that live file and in the revisions after 0070); this module loads its three parts
and holds what the file does not: the check of the bootstrap, the strict scope functions of the
revision, and the grants the migration role may give.

The role, the schema ``txt`` and the extensions are the bootstrap's (``src/db/roles.py``); the
grants to the application role are ``roles.apply_grants``'s, because its name is configurable.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

from src.db.migrations.schema_0001.security import _SCOPE_FUNCTIONS_SQL
from src.db.migrations.schema_0011.values import TEXT_OWNER, TEXT_SCHEMA


# the list v0.7.0 shipped, frozen here: a released revision never reads a list later code widens
TEXT_FUNCTIONS_0011: Final = (
    'fragment_items(text, integer)', 'word_items(text[], integer)', 'fuzzy_items(text, real, integer)',
    'box_text_has(bigint, text)', 'line_text_has(bigint, text[])', 'put_box_text(bigint[], text[])',
    'put_line_text(bigint[], text[])', 'deletion_keys(text, integer)', 'near_folds(text, integer, integer)',
    'box_text_count(bigint[], integer)',
)  # fmt: skip
SQL_FILE: Final = Path(__file__).with_name('txt_search_v070.sql')
PARTS: Final = ('tables', 'indexes', 'functions')
"""The order the migration runs them; the restore runs tables, functions, the refill, then indexes."""

TABLES: Final = ('item_box_text', 'item_line_text')
"""In creation order; the downgrade drops them the other way round."""

_PART_MARKER = re.compile(r'^-- part: (\w+)\s*$', re.MULTILINE)
_STATEMENT_MARKER = re.compile(r'^-- next statement\s*$', re.MULTILINE)


def statements(part: str, source: str | None = None) -> list[str]:
    """The statements of one part of the file, in order, without their closing semicolon.

    Raises:
        ValueError: the part is not in the file.
    """
    text = SQL_FILE.read_text() if source is None else source
    marks = list(_PART_MARKER.finditer(text))
    for i, mark in enumerate(marks):
        if mark.group(1) == part:
            end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
            body = text[mark.end() : end]
            return [s.strip().removesuffix(';') for s in _STATEMENT_MARKER.split(body) if s.strip()]
    raise ValueError(f'{SQL_FILE.name} has no part {part!r}')


_BOOTSTRAP = """
DO $$
DECLARE
  hint constant text := 'run the db-migrate step (python -m scripts.db.migrate upgrade), whose bootstrap (src/db/roles.py ensure_roles and prepare_database) runs as the superuser';
  owner_name text;
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '@ROLE@' AND NOT rolcanlogin AND NOT rolbypassrls AND NOT rolsuper) THEN
    RAISE EXCEPTION 'role @ROLE@ does not exist or has attributes: it owns the text-search copies (15b section 8) and only a superuser can create it; %', hint
      USING ERRCODE = 'undefined_object';
  END IF;
  SELECT nspowner::regrole::text INTO owner_name FROM pg_namespace WHERE nspname = '@SCHEMA@';
  IF owner_name IS NULL THEN
    RAISE EXCEPTION 'schema @SCHEMA@ does not exist in database %: the owner role has no CREATE on the database, so it cannot make it; %', current_database(), hint
      USING ERRCODE = 'undefined_schema';
  ELSIF owner_name <> '@ROLE@' THEN
    RAISE EXCEPTION 'schema @SCHEMA@ is owned by %, not by @ROLE@; %', owner_name, hint
      USING ERRCODE = 'insufficient_privilege';
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'btree_gin') THEN
    RAISE EXCEPTION 'extension btree_gin is not installed in database %: the trigram indexes of the copies lead with the project id (15a section 2.6, X7); %', current_database(), hint
      USING ERRCODE = 'undefined_object';
  END IF;
  IF NOT pg_has_role(current_user, '@ROLE@', 'SET') THEN
    RAISE EXCEPTION 'the migration role % cannot SET ROLE @ROLE@: the bootstrap grants the membership WITH SET; %', current_user, hint
      USING ERRCODE = 'insufficient_privilege';
  END IF;
END $$
"""

BOOTSTRAP_SQL: Final = _BOOTSTRAP.replace('@ROLE@', TEXT_OWNER).replace('@SCHEMA@', TEXT_SCHEMA)

# 02a 1.4 with the 'project' branch tightened (review M7): an empty project id raised nothing and made
# every policy compare ``project_id = NULL``, which silently returns no rows.
STRICT_SCOPE_PROJECT_SQL: Final = """
CREATE OR REPLACE FUNCTION op_scope_project() RETURNS uuid
  LANGUAGE plpgsql STABLE AS $$
  BEGIN
    CASE current_setting('op.scope', true)
      WHEN 'project' THEN
        IF coalesce(current_setting('op.project_id', true), '') = '' THEN
          RAISE EXCEPTION 'project_not_bound' USING ERRCODE = 'insufficient_privilege';
        END IF;
        RETURN current_setting('op.project_id', true)::uuid;
      WHEN 'deployment' THEN RETURN NULL;
      WHEN 'core'       THEN RETURN NULL;
      ELSE RAISE EXCEPTION 'scope_not_set' USING ERRCODE = 'insufficient_privilege';
    END CASE;
  END $$
"""

# The scope check the definer functions call. Not SECURITY DEFINER: it only reads settings. The
# application role gets EXECUTE from roles.apply_grants (all public functions); PUBLIC does not.
BOUND_PROJECT_STRICT_SQL: Final = """
CREATE FUNCTION op_bound_project_strict() RETURNS uuid
  LANGUAGE plpgsql STABLE SET search_path = pg_catalog, pg_temp AS $f$
DECLARE v_pid text := current_setting('op.project_id', true);
BEGIN
  IF coalesce(current_setting('op.scope', true), '') <> 'project' THEN
    RAISE EXCEPTION 'project_scope_required' USING ERRCODE = 'insufficient_privilege';
  END IF;
  IF coalesce(v_pid, '') = '' THEN
    RAISE EXCEPTION 'project_not_bound' USING ERRCODE = 'insufficient_privilege';
  END IF;
  RETURN v_pid::uuid;
END $f$
"""

GRANT_STATEMENTS: Final = (
    'REVOKE ALL ON FUNCTION op_bound_project_strict() FROM PUBLIC',
    f'GRANT EXECUTE ON FUNCTION op_bound_project_strict() TO {TEXT_OWNER}',
    f'GRANT SELECT (item_key, project_id), REFERENCES (item_key) ON items TO {TEXT_OWNER}',
    f'GRANT REFERENCES (id) ON projects TO {TEXT_OWNER}',
)

# The scope function as 0001 made it: the downgrade puts it back.
LEGACY_SCOPE_PROJECT_SQL: Final = _SCOPE_FUNCTIONS_SQL[0].replace(
    'CREATE FUNCTION', 'CREATE OR REPLACE FUNCTION', 1
)

DOWNGRADE_STATEMENTS: Final = (
    f'SET ROLE {TEXT_OWNER}',
    *(
        f'DROP FUNCTION IF EXISTS {TEXT_SCHEMA}.{signature}'
        for signature in reversed(TEXT_FUNCTIONS_0011)
    ),
    'DROP TABLE IF EXISTS ' + ', '.join(f'{TEXT_SCHEMA}.{table}' for table in reversed(TABLES)),
    'RESET ROLE',
    f'REVOKE REFERENCES (id) ON projects FROM {TEXT_OWNER}',
    f'REVOKE SELECT (item_key, project_id), REFERENCES (item_key) ON items FROM {TEXT_OWNER}',  # nosec B608  two module constants, no input
    'DROP FUNCTION op_bound_project_strict()',
    LEGACY_SCOPE_PROJECT_SQL,
)
"""The schema belongs to the bootstrap, not to this revision: a downgrade leaves it and the role."""
