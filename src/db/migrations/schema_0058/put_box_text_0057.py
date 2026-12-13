"""The put_box_text of revision 0011, as it was: the downgrade of 0058 puts it back.

The up direction runs ``schema_0011/txt_search_v070.sql`` (the one code copy). The older body is frozen here because that
file no longer holds it, and a function that writes ``del_keys`` cannot stay once the column is dropped.
"""

from __future__ import annotations

from typing import Final


PUT_BOX_TEXT_0057: Final = """
CREATE OR REPLACE FUNCTION txt.put_box_text(q_item_keys bigint[], q_folds text[]) RETURNS integer
  LANGUAGE plpgsql VOLATILE SECURITY DEFINER PARALLEL UNSAFE SET search_path = pg_catalog, pg_temp AS $f$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict(); v_n integer;
BEGIN
  IF q_item_keys IS NULL OR q_folds IS NULL OR cardinality(q_item_keys) <> cardinality(q_folds)
     OR cardinality(q_item_keys) > 10000 THEN
    RAISE EXCEPTION 'text_put_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  DELETE FROM txt.item_box_text AS t USING
    (SELECT u.k FROM unnest(q_item_keys, q_folds) AS u(k, f)
       JOIN public.items AS i ON i.item_key = u.k AND i.project_id = v_project WHERE u.f IS NULL) AS d
  WHERE t.item_key = d.k AND t.project_id = v_project;
  INSERT INTO txt.item_box_text AS t (item_key, project_id, folds)
    SELECT u.k, v_project, u.f FROM unnest(q_item_keys, q_folds) AS u(k, f)
      JOIN public.items AS i ON i.item_key = u.k AND i.project_id = v_project
     WHERE u.f IS NOT NULL ORDER BY u.k
  ON CONFLICT (item_key) DO UPDATE SET folds = EXCLUDED.folds
    WHERE t.project_id = v_project AND t.folds IS DISTINCT FROM EXCLUDED.folds;
  GET DIAGNOSTICS v_n = ROW_COUNT;
  RETURN v_n;
END $f$
"""
