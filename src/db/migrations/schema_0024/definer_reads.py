"""The keys behind seven index conditions that row-level security keeps off their index.

Under a row-level security policy the planner may run a user qual below the policy qual, or use it as an
index condition, only when its functions are ``LEAKPROOF`` (PostgreSQL 18, "Row Security Policies",
https://www.postgresql.org/docs/18/ddl-rowsecurity.html; ``LEAKPROOF`` in
https://www.postgresql.org/docs/18/sql-createfunction.html). ``tsvector @@ tsquery``,
``point <@ box``, ``point <@ polygon``, ``tstzrange @> timestamptz``, ``smallint[] && smallint[]`` and ``jsonb ->> text`` are not, so
for the application role each read below scanned every row of the project. Marking built-in functions
``LEAKPROOF`` is a superuser-only, deployment-wide security decision and the docs require such a
function to reveal nothing about its arguments through its errors, so this revision does not.

Each condition is served instead by a ``SECURITY DEFINER`` function owned by the migration role (the
owner role, ``BYPASSRLS``), the shape of the text-search functions of schema ``txt``
(``src/db/sql/txt_search.sql``): the body reads its index without the policy, and does itself what the
policy does. Every table read here carries the direct policy ``(SELECT op_scope_is_deployment()) OR
project_id = (SELECT op_scope_project())`` (``schema_0010.security.PROJECT_EXPRESSION``) and nothing
else; the functions answer only in project scope, so the policy reduces to ``project_id = <the bound
project>``. The project is read from the transaction's own binding (``op_bound_project_strict``, the
settings ``project_tx`` makes), never from an argument, and a call with no project bound raises. Run by
a role without ``BYPASSRLS`` the body is still under the policy too: wrong plans, never wrong rows.

Each function returns keys (or keys and the claim ids of a decision) and nothing else; the caller joins
them by key, an equality of ``bigint`` columns, which is leakproof, so the joins stay on their indexes.
The bodies follow "Writing SECURITY DEFINER Functions Safely" (CREATE FUNCTION): ``search_path`` is
``pg_catalog`` then ``pg_temp``, every other name is schema qualified, ``EXECUTE`` is revoked from
``PUBLIC`` (the application role gets it from ``roles.apply_grants``, which grants every function of
schema ``public``). ``plan_cache_mode = force_custom_plan``: the selectivity of a box or a word decides
the plan.

The claims of a rule (``ix_claims_exclusion_rule``) are served the same way rather than by a typed column:
a stored generated column rewrites the whole claim log under an ``ACCESS EXCLUSIVE`` lock (ALTER TABLE,
https://www.postgresql.org/docs/18/sql-altertable.html, notes), and a plain column needs a second writer
and a backfill of a value the payload already holds; the function needs neither and keeps the index.
"""

from __future__ import annotations

from typing import Final


FUNCTION_HEAD = """
CREATE OR REPLACE FUNCTION public.{name}({args}) RETURNS {returns}
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE
  SET search_path = pg_catalog, pg_temp SET plan_cache_mode = force_custom_plan AS $f$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY {body};
END $f$
"""

# (name, arguments, returns, body); the comment names the index the body reads
_FUNCTIONS: Final = (
    # read through ix_photo_search_doc, the GIN index led by the project
    (
        'op_photos_matching',
        'q_query tsquery',
        'SETOF bigint',
        (
            'SELECT ps.photo_key FROM public.photo_search AS ps '
            'WHERE ps.project_id = v_project AND ps.doc @@ q_query'
        ),
    ),
    # ix_photo_signals_colours, the GIN index led by the project: ``&&`` is not leakproof either (the colour
    # filter, ``library_filter/colour.py``). ``photo_signals.colours`` comes with revision 0031; PL/pgSQL
    # resolves the names of a body when it first runs, so the function is made here with the others.
    (
        'op_photos_with_colours',
        'q_wanted smallint[]',
        'SETOF bigint',
        (
            'SELECT g.photo_key FROM public.photo_signals AS g '
            'WHERE g.project_id = v_project AND g.colours && q_wanted'
        ),
    ),
    # ix_photo_state_location, gist (point(lon, lat)) WHERE lat IS NOT NULL
    (
        'op_state_photos_in_box',
        'q_box box',
        'SETOF bigint',
        (
            'SELECT s.photo_key FROM public.photo_state AS s '
            'WHERE s.project_id = v_project AND s.lat IS NOT NULL AND point(s.lon, s.lat) <@ q_box'
        ),
    ),
    # ix_photo_capture_location, gist (point(lon, lat)) WHERE lat IS NOT NULL
    (
        'op_capture_photos_in_box',
        'q_box box',
        'SETOF bigint',
        (
            'SELECT c.photo_key FROM public.photo_capture AS c '
            'WHERE c.project_id = v_project AND c.lat IS NOT NULL AND point(c.lon, c.lat) <@ q_box'
        ),
    ),
    # ix_photo_capture_location
    (
        'op_capture_photos_in_polygon',
        'q_ring polygon',
        'SETOF bigint',
        (
            'SELECT c.photo_key FROM public.photo_capture AS c '
            'WHERE c.project_id = v_project AND c.lat IS NOT NULL AND point(c.lon, c.lat) <@ q_ring'
        ),
    ),
    # read through ix_media_tracks_span, the GiST index of the time range
    (
        'op_tracks_spanning',
        'q_at timestamptz',
        'SETOF bigint',
        (
            'SELECT t.track_key FROM public.media_tracks AS t '
            "WHERE t.project_id = v_project AND tstzrange(t.start_utc, t.end_utc, '[]') @> q_at"
        ),
    ),
    # ix_claims_exclusion_rule, ((payload ->> 'rule_id')) WHERE kind IN (the two decisions)
    (
        'op_rule_decision_claims',
        'q_rule_id text',
        'TABLE (claim_id bigint, photo_key bigint)',
        (
            'SELECT c.claim_id, c.photo_key FROM public.claims AS c '
            "WHERE c.project_id = v_project AND c.kind IN ('exclusion_forced', 'exclusion_released') "
            "AND (c.payload ->> 'rule_id') = q_rule_id AND c.photo_key IS NOT NULL"
        ),
    ),
)

SIGNATURES: Final = tuple(f'{name}({args.split(" ", 1)[1]})' for name, args, _, _ in _FUNCTIONS)
"""``name(argument type)`` of every function, as ``REVOKE``/``DROP`` and ``regprocedure`` name them."""

CREATE_STATEMENTS: Final = tuple(
    FUNCTION_HEAD.format(name=name, args=args, returns=returns, body=body)
    for name, args, returns, body in _FUNCTIONS
)

REVOKE_STATEMENT: Final = (
    f'REVOKE ALL ON FUNCTION {", ".join(f"public.{s}" for s in SIGNATURES)} FROM PUBLIC'
)

DROP_STATEMENT: Final = f'DROP FUNCTION {", ".join(f"public.{s}" for s in SIGNATURES)}'
