"""Four key readers for the plate searches and the tracks of a place that row-level security keeps off their index.

The reason and the shape are those of revision 0024 (``src/db/migrations/schema_0024/definer_reads.py``): under the
policies a user qual below the policy qual, or as an index condition, may hold only ``LEAKPROOF`` functions and
operators (PostgreSQL 18, "Row Security Policies", https://www.postgresql.org/docs/18/ddl-rowsecurity.html; ``LEAKPROOF``
in https://www.postgresql.org/docs/18/sql-createfunction.html), and a function in a qual that is passed a column is
leaky unless a superuser marked it. ``txt.lookalike_key`` is not marked, ``@>`` of arrays, ``LIKE`` and
``point <@ box`` are not leakproof either, so for the application role each read below would scan every row of the
project. Each is served by a ``SECURITY DEFINER`` function owned by the migration role (``BYPASSRLS``) that reads the
index itself and does what the policy does: it answers the bound project only (``op_bound_project_strict``, never an
argument) and raises with no project bound. ``search_path`` is ``pg_catalog``, ``pg_temp``, every other name is schema
qualified (CREATE FUNCTION, "Writing SECURITY DEFINER Functions Safely"), ``EXECUTE`` is revoked from ``PUBLIC`` (the
application role gets it from ``roles.apply_grants``, which grants every function of schema ``public``).

* ``op_plate_folds_by_key(keys, cap)``: the stored folds (the entries) of the live plate boxes whose look-alike key is
  one of ``keys`` (``ix_box_state_text_key``). A search by look-alike key becomes an equality on the stored fold, which
  the policy keeps on ``ix_box_state_text``. The function never merges two folds: it names them both.
* ``op_video_plate_near_keys(key, edits, cap)``: the keys of the plate readings of videos within ``edits`` edits of
  ``key``, found by the deletion keys of ``ix_video_still_boxes_del_keys`` (one probe a key, as ``txt.near_folds``).
* ``op_video_plate_fragment_keys(fragment, cap)``: the keys of the readings of videos that hold ``fragment``
  (``ix_video_still_boxes_key_trgm``).
* ``op_tracks_in_box(box)``: the tracks of videos whose best position lies in ``box`` (``ix_video_object_tracks_place``).

Each returns folds, keys or primary keys and nothing else; the caller compares them by equality, which is leakproof.
The check of a text argument mirrors ``txt.fragment_items`` and ``txt.near_folds``. ``plan_cache_mode =
force_custom_plan``: the selectivity of a key decides the plan.
"""

from __future__ import annotations

from typing import Final


HEAD = """
CREATE OR REPLACE FUNCTION public.{name}({args}) RETURNS {returns}
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE
  SET search_path = pg_catalog, pg_temp SET plan_cache_mode = force_custom_plan
  SET gin_fuzzy_search_limit = 0 AS $f$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();{declare}
BEGIN
{body}
END $f$
"""

CAP_CHECK = 'q_max IS NULL OR q_max NOT BETWEEN 1 AND 10001'
"""The check every function makes of its cap; ``@CAP@`` in a body is replaced by it."""

_FUNCTIONS: Final = (
    (
        'op_plate_folds_by_key',
        'q_keys text[], q_max integer',
        'SETOF text',
        '',
        """  IF q_keys IS NULL OR cardinality(q_keys) NOT BETWEEN 1 AND 10001 OR @CAP@ THEN
    RAISE EXCEPTION 'plate_keys_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  RETURN QUERY SELECT DISTINCT b.text_fold FROM public.box_state AS b
                WHERE b.project_id = v_project AND b.text_fold IS NOT NULL AND b.state <> 'rejected'
                  AND txt.lookalike_key(b.text_fold) = ANY(q_keys)
                LIMIT q_max;""",
    ),
    (
        'op_video_plate_near_keys',
        'q_key text, q_edits integer, q_max integer',
        'SETOF text',
        ' v_keys text[];',
        """  IF q_key IS NULL OR length(q_key) NOT BETWEEN 3 AND 12 OR strpos(q_key, ' ') > 0
     OR q_edits IS NULL OR q_edits NOT BETWEEN 1 AND 2 OR @CAP@ THEN
    RAISE EXCEPTION 'plate_near_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  v_keys := txt.deletion_keys(q_key, q_edits);
  -- One GIN probe a deletion key (never one overlap of all of them): see txt.near_folds. OFFSET 0 keeps the probe a
  -- subquery of its own, so it is planned alone.
  RETURN QUERY SELECT d.k FROM
                 (SELECT DISTINCT m.text_key AS k FROM unnest(v_keys) AS u(del_key)
                    CROSS JOIN LATERAL (SELECT r.text_key FROM public.video_still_boxes AS r
                                         WHERE r.project_id = v_project AND r.text_key IS NOT NULL
                                           AND r.text_del_keys @> ARRAY[u.del_key] OFFSET 0) AS m
                   WHERE public.levenshtein_less_equal(m.text_key, q_key, q_edits) <= q_edits) AS d
               LIMIT q_max;""",
    ),
    (
        'op_video_plate_fragment_keys',
        'q_frag text, q_max integer',
        'SETOF text',
        '',
        """  IF q_frag IS NULL OR length(q_frag) NOT BETWEEN 3 AND 64 OR @CAP@
     OR strpos(q_frag, '%') > 0 OR strpos(q_frag, '_') > 0 OR strpos(q_frag, '\\') > 0 OR strpos(q_frag, ' ') > 0 THEN
    RAISE EXCEPTION 'plate_fragment_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  RETURN QUERY SELECT DISTINCT r.text_key FROM public.video_still_boxes AS r
                WHERE r.project_id = v_project AND r.text_key IS NOT NULL AND r.text_key LIKE '%' || q_frag || '%'
                LIMIT q_max;""",
    ),
    (
        'op_tracks_in_box',
        'q_box box',
        'TABLE (photo_key bigint, track_no integer)',
        '',
        """  RETURN QUERY SELECT t.photo_key, t.track_no FROM public.video_object_tracks AS t
                WHERE t.project_id = v_project AND t.best_lat IS NOT NULL
                  AND point(t.best_lon, t.best_lat) <@ q_box;""",
    ),
)

TYPE_SIGNATURES: Final = tuple(
    f'{name}({", ".join(part.strip().split(" ", 1)[1] for part in args.split(","))})'
    for name, args, _, _, _ in _FUNCTIONS
)

"""``name(argument types)`` of every function, as ``REVOKE`` and ``DROP`` name them."""

CREATE_STATEMENTS: Final = tuple(
    HEAD.format(
        name=name,
        args=args,
        returns=returns,
        declare=declare,
        body=body.replace('@CAP@', CAP_CHECK),
    )
    for name, args, returns, declare, body in _FUNCTIONS
)
REVOKE_STATEMENT: Final = (
    f'REVOKE ALL ON FUNCTION {", ".join(f"public.{s}" for s in TYPE_SIGNATURES)} FROM PUBLIC'
)
DROP_STATEMENT: Final = f'DROP FUNCTION {", ".join(f"public.{s}" for s in TYPE_SIGNATURES)}'
