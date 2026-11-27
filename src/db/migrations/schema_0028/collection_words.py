"""The keys behind the word index of the collections (``ix_entity_state_words``), read past row-level security.

``tsvector @@ tsquery`` is not ``LEAKPROOF``, so under the row policy of ``entity_state`` the planner may not use
it as an index condition: for the application role the statement of the collections found by typed words
(``src/db/repos/entity_words.py``) walked ``ix_entity_state_list`` and filtered every row of the project
(PostgreSQL 18, "Row Security Policies", https://www.postgresql.org/docs/18/ddl-rowsecurity.html; ``LEAKPROOF``
in https://www.postgresql.org/docs/18/sql-createfunction.html). Marking a built-in function ``LEAKPROOF`` is a
superuser-only, deployment-wide decision, so this revision does what revision 0024_definer_reads did for the
photo word search (``src/db/migrations/schema_0024/definer_reads.py``, whose reasoning applies unchanged):
a ``SECURITY DEFINER`` function owned by the migration role reads the index without the policy and does itself
what the policy does.

``entity_state`` carries the one direct policy ``(SELECT op_scope_is_deployment()) OR project_id = (SELECT
op_scope_project())`` (``schema_0010.security.PROJECT_EXPRESSION``); the function answers only in project scope,
so the policy reduces to ``project_id = <the bound project>``, read from the transaction's own binding
(``op_bound_project_strict``), never from an argument; a call with no project bound raises. It returns entity keys
and nothing else; the caller joins them by key, an equality of ``bigint`` columns, which is leakproof. The body
holds the expression and the predicate of the index exactly (``COLLECTION_WORDS``, ``COLLECTION_WORDS_WHERE``,
copied as text because a migration does not follow a later change of the model); the visibility rules (hidden,
merged, a dismissed memory) stay in the caller's statement. ``search_path`` is ``pg_catalog`` then ``pg_temp``,
``EXECUTE`` is revoked from ``PUBLIC`` (``roles.apply_grants`` grants every function of schema ``public`` to the
application role), and ``plan_cache_mode = force_custom_plan`` because the rarity of the words decides the plan
("Writing SECURITY DEFINER Functions Safely", CREATE FUNCTION).
"""

from __future__ import annotations

from typing import Final


NAME: Final = 'op_collections_matching'
SIGNATURE: Final = f'{NAME}(tsquery)'
"""``name(argument type)`` as ``REVOKE``/``DROP`` and ``regprocedure`` name it."""

# the expression and predicate of ix_entity_state_words (revision 0024_memories_calendar); the configuration is
# schema qualified because the pinned search_path holds no schema of ours, and names the same configuration object
_WORDS = (
    "to_tsvector('public.op_simple', (((coalesce(s.name, '') || ' ') || coalesce(s.description, '')) "
    "|| ' ') || coalesce(s.note, ''))"
)
_KINDS = "s.kind IN ('event', 'trip', 'album', 'memory')"

_TEMPLATE = """
CREATE OR REPLACE FUNCTION public.{name}(q_query tsquery) RETURNS SETOF bigint
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE
  SET search_path = pg_catalog, pg_temp SET plan_cache_mode = force_custom_plan AS $f$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT s.entity_key FROM public.entity_state AS s
    WHERE s.project_id = v_project AND {kinds} AND {words} @@ q_query;
END $f$
"""

CREATE_STATEMENT: Final = _TEMPLATE.format(name=NAME, kinds=_KINDS, words=_WORDS)

REVOKE_STATEMENT: Final = f'REVOKE ALL ON FUNCTION public.{SIGNATURE} FROM PUBLIC'

DROP_STATEMENT: Final = f'DROP FUNCTION public.{SIGNATURE}'
