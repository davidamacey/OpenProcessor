"""The ``txt.near_folds`` of revision 0058, as it was: the downgrade of 0065 puts it back.

The up direction runs ``schema_0011/txt_search_v070.sql`` (the one code copy). The older body is frozen here because that
file no longer holds it.
"""

from __future__ import annotations

from typing import Final


NEAR_FOLDS_0058: Final = """
CREATE OR REPLACE FUNCTION txt.near_folds(q_key text, q_max_edits integer, q_max integer) RETURNS SETOF text
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE
  SET search_path = pg_catalog, pg_temp SET plan_cache_mode = force_custom_plan
  SET gin_fuzzy_search_limit = 0 AS $f$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict(); v_keys text[];
BEGIN
  IF q_key IS NULL OR length(q_key) NOT BETWEEN 3 AND 12 OR strpos(q_key, ' ') > 0
     OR q_max_edits IS NULL OR q_max_edits NOT BETWEEN 1 AND 2
     OR q_max IS NULL OR q_max NOT BETWEEN 1 AND 10001 THEN
    RAISE EXCEPTION 'text_near_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  v_keys := txt.deletion_keys(q_key, q_max_edits);
  RETURN QUERY SELECT d.tok FROM
                 (SELECT DISTINCT u.tok FROM txt.item_box_text AS t
                    CROSS JOIN LATERAL unnest(string_to_array(t.folds, ' ')) AS u(tok)
                   WHERE t.project_id = v_project AND t.del_keys && v_keys AND length(u.tok) <= 12
                     AND public.levenshtein_less_equal(u.tok, q_key, q_max_edits) <= q_max_edits) AS d
               LIMIT q_max;
END $f$
"""
